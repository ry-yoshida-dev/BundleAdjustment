from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..observations import Observations
from ..robust_loss import RobustLoss
from .batched import apply, last_axis_length
from .bundle_state import BundleState
from .parameter_layout import POSE_PARAMETER_COUNT, ParameterLayout


@dataclass(frozen=True)
class Linearization:
    """
    Whitened and robustly weighted Jacobians and residuals of the used observations.

    Each row v is one observation with weight w = ρ'(s): ``camera_jacobians`` A_v
    = √w L J_camera, ``point_jacobians`` B_v = √w L J_point, and ``residuals`` b_v =
    √w L r for the whitening matrix L and the reprojection error r. Gauss-Newton
    steps solve ``Σ [A B]ᵀ [A B] Δ = −Σ [A B]ᵀ b``.

    Parameters
    ----------
    camera_jacobians : FloatArray
        A with shape (V, 2, n).
    point_jacobians : FloatArray
        B with shape (V, 2, 3), zero for fixed points.
    residuals : FloatArray
        b with shape (V, 2).
    columns : IntegerArray
        Camera columns of each row, with shape (V, n).
    point_indices : IntegerArray
        Point of each row, with shape (V,).
    """

    camera_jacobians: FloatArray
    point_jacobians: FloatArray
    residuals: FloatArray
    columns: IntegerArray
    point_indices: IntegerArray

    @classmethod
    def compute(
        cls,
        state: BundleState,
        observations: Observations,
        whitening: FloatArray,
        layout: ParameterLayout,
        loss: RobustLoss,
        active: BoolArray,
        relative_step: float,
    ) -> Linearization:
        """
        Linearize the active observations at ``state``.

        Observations whose projection cannot be differentiated are left out.
        """
        camera_points = state.camera_points(observations)
        models = state.intrinsic_indices[observations.image_indices]
        width = layout.observation_width
        count = observations.count
        pixels = np.zeros((count, 2), dtype=np.float64)
        camera_derivatives = np.zeros((count, 2, 3), dtype=np.float64)
        parameter_derivatives = np.zeros(
            (count, 2, width - POSE_PARAMETER_COUNT), dtype=np.float64
        )
        is_used = np.zeros(count, dtype=np.bool_)
        for index, model in enumerate(state.camera_models):
            selected = active & np.equal(models, index)
            if not np.any(selected):
                continue
            jacobians = model.jacobians(camera_points[selected], relative_step)
            projected = model.project(camera_points[selected])
            pixels[selected] = projected.pixels
            camera_derivatives[selected] = jacobians.points
            parameter_count = last_axis_length(jacobians.parameters)
            parameter_derivatives[selected, :, :parameter_count] = jacobians.parameters
            is_used[selected] = jacobians.is_valid & projected.is_valid
        rows = np.flatnonzero(is_used)
        images = observations.image_indices[rows]
        points = observations.point_indices[rows]
        derivatives = camera_derivatives[rows]
        point_jacobians = derivatives @ state.rotations[images]
        camera_jacobians = np.concatenate(
            [
                -derivatives @ cls._cross_matrices(camera_points[rows]),
                -point_jacobians,
                parameter_derivatives[rows],
            ],
            axis=2,
        )
        point_jacobians = np.where(
            layout.free_points[points][:, np.newaxis, np.newaxis], point_jacobians, 0.0
        )
        row_whitening = whitening[rows]
        errors = apply(row_whitening, pixels[rows] - observations.pixels[rows])
        squared_norms: FloatArray = np.sum(errors * errors, axis=1)
        roots = np.sqrt(loss.weights(squared_norms))
        scale = roots[:, np.newaxis, np.newaxis] * row_whitening
        return cls(
            camera_jacobians=scale @ camera_jacobians,
            point_jacobians=scale @ point_jacobians,
            residuals=roots[:, np.newaxis] * errors,
            columns=layout.observation_columns(images, state.intrinsic_indices),
            point_indices=points,
        )

    @property
    def row_count(self) -> int:
        """Return the number of used observations V."""
        return len(self.residuals)

    @staticmethod
    def _cross_matrices(vectors: FloatArray) -> FloatArray:
        """Return the matrices [v]× with ``[v]× u = v × u``, with shape (V, 3, 3)."""
        matrices = np.zeros((len(vectors), 3, 3), dtype=np.float64)
        matrices[:, 0, 1] = -vectors[:, 2]
        matrices[:, 0, 2] = vectors[:, 1]
        matrices[:, 1, 0] = vectors[:, 2]
        matrices[:, 1, 2] = -vectors[:, 0]
        matrices[:, 2, 0] = -vectors[:, 1]
        matrices[:, 2, 1] = vectors[:, 0]
        return matrices
