from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray
from camera_parameter import (
    CameraModel,
    EquirectangularCameraModel,
    SingleExtrinsic,
)
from rotation import RotationVectors, SingleRotation

from ..observations import Observations
from ..reconstruction import Reconstruction
from ..robust_loss import RobustLoss
from .batched import apply
from .observation_evaluation import ObservationEvaluation
from .parameter_layout import ParameterLayout
from .problem_structure import ProblemStructure


@dataclass(frozen=True)
class BundleState:
    """
    Parameters of a reconstruction as arrays, as the solver updates them.

    Camera centers and points are relative to a world origin, such as the median of
    the measured positions, so that the solver's relative tolerances and the
    gauge analysis behave the same for projected coordinates with offsets of
    millions of metres as for local ones. Rotations, intrinsics, and the lever arms
    do not depend on the origin.

    Parameters
    ----------
    rotations : FloatArray
        World-to-camera rotation matrices with shape (N, 3, 3).
    centers : FloatArray
        Camera centers relative to ``origin``, with shape (N, 3).
    camera_models : tuple[CameraModel, ...]
        Camera model of each of the K intrinsics.
    intrinsic_indices : IntegerArray
        Intrinsic of each image, with shape (N,).
    points : FloatArray
        World points relative to ``origin``, with shape (M, 3).
    lever_arms : FloatArray
        Lever arms of the camera center priors in the camera frame, with shape
        (L, 3).
    biases : FloatArray
        Biases of the camera center priors in the world, with shape (B, 3).
    origin : FloatArray
        World position that centers and points are relative to, with shape (3,).
    """

    rotations: FloatArray
    centers: FloatArray
    camera_models: tuple[CameraModel, ...]
    intrinsic_indices: IntegerArray
    points: FloatArray
    lever_arms: FloatArray
    biases: FloatArray
    origin: FloatArray

    @classmethod
    def from_reconstruction[S: SingleRotation](
        cls,
        reconstruction: Reconstruction[S],
        lever_arms: FloatArray | None = None,
        biases: FloatArray | None = None,
        origin: FloatArray | None = None,
    ) -> BundleState:
        """
        Collect the parameters of ``reconstruction``.

        Parameters
        ----------
        reconstruction : Reconstruction
            Scene to collect.
        lever_arms : FloatArray or None, default None
            Lever arms of the camera center priors, with shape (L, 3); ``None``
            for none, as without priors.
        biases : FloatArray or None, default None
            Biases of the camera center priors, with shape (B, 3); ``None`` for
            none.
        origin : FloatArray or None, default None
            World position to make centers and points relative to, with shape
            (3,); ``None`` for the world origin.
        """
        offset = (
            np.zeros(3, dtype=np.float64)
            if origin is None
            else np.array(origin, dtype=np.float64)
        )
        return cls(
            rotations=np.stack(
                [extrinsic.rotation_matrix for extrinsic in reconstruction.extrinsics]
            ),
            centers=np.stack(
                [extrinsic.camera_center for extrinsic in reconstruction.extrinsics]
            )
            - offset,
            camera_models=tuple(
                intrinsic.camera_model for intrinsic in reconstruction.intrinsics
            ),
            intrinsic_indices=np.array(reconstruction.intrinsic_indices),
            points=np.array(reconstruction.points) - offset,
            lever_arms=(
                np.zeros((0, 3), dtype=np.float64)
                if lever_arms is None
                else np.array(lever_arms, dtype=np.float64)
            ),
            biases=(
                np.zeros((0, 3), dtype=np.float64)
                if biases is None
                else np.array(biases, dtype=np.float64)
            ),
            origin=offset,
        )

    def camera_points(self, observations: Observations) -> FloatArray:
        """Return the observed points in the frames of their images, with shape (O, 3)."""
        images = observations.image_indices
        return apply(
            self.rotations[images],
            self.points[observations.point_indices] - self.centers[images],
        )

    def project(self, observations: Observations) -> tuple[FloatArray, BoolArray]:
        """Return the projected pixels (O, 2) of the observations and their validity (O,)."""
        camera_points = self.camera_points(observations)
        models = self.intrinsic_indices[observations.image_indices]
        pixels = np.zeros((observations.count, 2), dtype=np.float64)
        is_valid = np.zeros(observations.count, dtype=np.bool_)
        for index, model in enumerate(self.camera_models):
            selected = np.equal(models, index)
            if not np.any(selected):
                continue
            projected = model.project(camera_points[selected])
            pixels[selected] = projected.pixels
            is_valid[selected] = projected.is_valid
        return pixels, is_valid

    def evaluate(
        self,
        observations: Observations,
        rows: IntegerArray,
        intrinsic_rows: tuple[IntegerArray, ...],
        whitening: FloatArray,
        loss: RobustLoss,
    ) -> ObservationEvaluation:
        """
        Project some observations and return their whitened errors and robust costs.

        A panorama continues at its opposite side, so its horizontal errors are
        taken the short way around: pixels on either side of the seam are close.

        Parameters
        ----------
        observations : Observations
            All observations.
        rows : IntegerArray
            Observations to evaluate, with shape (R,).
        intrinsic_rows : tuple[IntegerArray, ...]
            Positions in ``rows`` of each intrinsic's observations.
        whitening : FloatArray
            Whitening matrices of all observations, with shape (O, 2, 2).
        loss : RobustLoss
            Robust loss ρ.
        """
        images = observations.image_indices[rows]
        camera_points = apply(
            self.rotations[images],
            self.points[observations.point_indices[rows]] - self.centers[images],
        )
        pixels = np.zeros((len(rows), 2), dtype=np.float64)
        is_valid = np.zeros(len(rows), dtype=np.bool_)
        for model, positions in zip(self.camera_models, intrinsic_rows, strict=True):
            if len(positions) == 0:
                continue
            projected = model.project(camera_points[positions])
            pixels[positions] = projected.pixels
            is_valid[positions] = projected.is_valid
        differences = np.where(
            is_valid[:, np.newaxis], pixels - observations.pixels[rows], 0.0
        )
        turns = np.zeros(len(rows), dtype=np.float64)
        for model, positions in zip(self.camera_models, intrinsic_rows, strict=True):
            if isinstance(model, EquirectangularCameraModel):
                width = 2.0 * np.pi * float(model.fx)
                turns[positions] = np.round(differences[positions, 0] / width)
                differences[positions, 0] -= width * turns[positions]
        errors = apply(whitening[rows], differences)
        squared_norms: FloatArray = np.sum(errors * errors, axis=1)
        costs = np.where(is_valid, loss.costs(squared_norms), 0.0)
        return ObservationEvaluation(
            camera_points=camera_points,
            differences=differences,
            turns=turns,
            errors=errors,
            is_valid=is_valid,
            costs=costs,
        )

    def cost(
        self,
        observations: Observations,
        whitening: FloatArray,
        loss: RobustLoss,
        active: BoolArray,
    ) -> tuple[float, BoolArray]:
        """
        Return the robust cost of the active observations and the validity of all.

        The cost is ``0.5 * Σ ρ(s)`` over active observations that project validly.
        """
        rows = np.arange(observations.count)
        evaluation = self.evaluate(
            observations,
            rows,
            ProblemStructure.partition(
                self.intrinsic_indices[observations.image_indices],
                len(self.camera_models),
            ),
            whitening,
            loss,
        )
        return evaluation.cost(active), evaluation.is_valid

    def stepped(
        self, layout: ParameterLayout, camera_step: FloatArray, point_step: FloatArray
    ) -> BundleState | None:
        """
        Return the state after a step, or None if a camera model rejects its parameters.

        Parameters
        ----------
        layout : ParameterLayout
            Blocks of the camera parameters.
        camera_step : FloatArray
            Step of the reduced camera system, with shape (layout.system_size,).
        point_step : FloatArray
            Step of the eliminated points, with shape (M, 3); the others must
            have zeros. System points take their steps from ``camera_step``.
        """
        pose_step = layout.pose_steps(camera_step)
        increments = RotationVectors(value=pose_step[:, :3]).rotation_matrix
        models: list[CameraModel] = []
        for index, model in enumerate(self.camera_models):
            if layout.intrinsic_widths[index] == 0:
                models.append(model)
                continue
            parameters = model.parameters + layout.intrinsic_step(camera_step, index)
            if not np.all(model.parameter_validity(parameters)):
                return None
            models.append(model.with_parameters(parameters))
        points = self.points + point_step
        points[layout.system_points] += layout.auxiliary_steps(
            camera_step, layout.system_point_blocks
        )
        return BundleState(
            rotations=increments @ self.rotations,
            centers=self.centers + pose_step[:, 3:],
            camera_models=tuple(models),
            intrinsic_indices=self.intrinsic_indices,
            points=points,
            lever_arms=self.lever_arms
            + layout.auxiliary_steps(camera_step, layout.lever_arm_blocks),
            biases=self.biases
            + layout.auxiliary_steps(camera_step, layout.bias_blocks),
            origin=self.origin,
        )

    def parameter_norm(self) -> float:
        """Return the norm of camera centers, camera model parameters, points, lever arms, and biases together."""
        norms = [
            np.linalg.norm(self.centers),
            np.linalg.norm(self.points),
            np.linalg.norm(self.lever_arms),
            np.linalg.norm(self.biases),
        ]
        norms.extend(np.linalg.norm(model.parameters) for model in self.camera_models)
        return float(np.linalg.norm(np.array(norms, dtype=np.float64)))

    def to_reconstruction[S: SingleRotation](
        self, original: Reconstruction[S], is_point_free: BoolArray
    ) -> Reconstruction[S]:
        """
        Return ``original`` with these parameters, in the world frame.

        Rotations keep the representation of each original extrinsic. Fixed
        points keep their original values exactly, which a round trip through the
        origin could round.

        Parameters
        ----------
        original : Reconstruction
            Scene the state was collected from.
        is_point_free : BoolArray
            Whether each point is free, with shape (M,).
        """
        translations = -apply(self.rotations, self.centers + self.origin)
        matrices = np.concatenate(
            [self.rotations, translations[:, :, np.newaxis]], axis=2
        )
        extrinsics = [
            SingleExtrinsic.from_matrix(
                cast(FloatArray, matrices[index]),
                type(extrinsic.rotation.rotation),
                extrinsic.coordinate_handedness,
            )
            for index, extrinsic in enumerate(original.extrinsics)
        ]
        intrinsics = [
            intrinsic.with_camera_model(model)
            for intrinsic, model in zip(
                original.intrinsics, self.camera_models, strict=True
            )
        ]
        return Reconstruction(
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            intrinsic_indices=original.intrinsic_indices,
            points=np.where(
                is_point_free[:, np.newaxis], self.points + self.origin, original.points
            ),
        )
