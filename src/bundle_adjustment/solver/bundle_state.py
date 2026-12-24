from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray
from camera_parameter import CameraModel, SingleExtrinsic
from rotation import RotationVectors, SingleRotation

from ..observations import Observations
from ..reconstruction import Reconstruction
from ..robust_loss import RobustLoss
from .batched import apply
from .parameter_layout import ParameterLayout


@dataclass(frozen=True)
class BundleState:
    """
    Parameters of a reconstruction as arrays, as the solver updates them.

    Parameters
    ----------
    rotations : FloatArray
        World-to-camera rotation matrices with shape (N, 3, 3).
    centers : FloatArray
        Camera centers in the world with shape (N, 3).
    camera_models : tuple[CameraModel, ...]
        Camera model of each of the K intrinsics.
    intrinsic_indices : IntegerArray
        Intrinsic of each image, with shape (N,).
    points : FloatArray
        World points with shape (M, 3).
    """

    rotations: FloatArray
    centers: FloatArray
    camera_models: tuple[CameraModel, ...]
    intrinsic_indices: IntegerArray
    points: FloatArray

    @classmethod
    def from_reconstruction[S: SingleRotation](
        cls, reconstruction: Reconstruction[S]
    ) -> BundleState:
        """Collect the parameters of ``reconstruction``."""
        return cls(
            rotations=np.stack(
                [extrinsic.rotation_matrix for extrinsic in reconstruction.extrinsics]
            ),
            centers=np.stack(
                [extrinsic.camera_center for extrinsic in reconstruction.extrinsics]
            ),
            camera_models=tuple(
                intrinsic.camera_model for intrinsic in reconstruction.intrinsics
            ),
            intrinsic_indices=np.array(reconstruction.intrinsic_indices),
            points=np.array(reconstruction.points),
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
        pixels, is_valid = self.project(observations)
        errors = apply(whitening, pixels - observations.pixels)
        squared_norms: FloatArray = np.sum(errors * errors, axis=1)
        counted = active & is_valid
        cost = 0.5 * float(np.sum(loss.costs(squared_norms[counted])))
        return cost, is_valid

    def stepped(
        self, layout: ParameterLayout, camera_step: FloatArray, point_step: FloatArray
    ) -> BundleState | None:
        """
        Return the state after a step, or None if a camera model rejects its parameters.

        Parameters
        ----------
        layout : ParameterLayout
            Columns of the camera parameters.
        camera_step : FloatArray
            Step of the free camera parameters, with shape (C,).
        point_step : FloatArray
            Step of the points, with shape (M, 3); fixed points must have zeros.
        """
        padded = layout.padded(camera_step)
        pose_step = padded[layout.pose_columns]
        increments = RotationVectors(value=pose_step[:, :3]).rotation_matrix
        models: list[CameraModel] = []
        for index, model in enumerate(self.camera_models):
            count = len(model.parameter_names())
            step = padded[layout.intrinsic_columns[index, :count]]
            try:
                models.append(model.with_parameters(model.parameters + step))
            except ValueError:
                return None
        return BundleState(
            rotations=increments @ self.rotations,
            centers=self.centers + pose_step[:, 3:],
            camera_models=tuple(models),
            intrinsic_indices=self.intrinsic_indices,
            points=self.points + point_step,
        )

    def parameter_norm(self) -> float:
        """Return the norm of camera centers, camera model parameters, and points together."""
        norms = [np.linalg.norm(self.centers), np.linalg.norm(self.points)]
        norms.extend(np.linalg.norm(model.parameters) for model in self.camera_models)
        return float(np.linalg.norm(np.array(norms, dtype=np.float64)))

    def to_reconstruction[S: SingleRotation](
        self, original: Reconstruction[S]
    ) -> Reconstruction[S]:
        """
        Return ``original`` with these parameters.

        Rotations keep the representation of each original extrinsic.
        """
        translations = -apply(self.rotations, self.centers)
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
            points=self.points,
        )
