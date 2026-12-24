from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from camera_parameter import DerivativeMethod

from ..robust_loss import RobustLoss
from .bundle_state import BundleState
from .observation_evaluation import ObservationEvaluation
from .parameter_layout import ParameterLayout
from .problem_structure import ProblemStructure


@dataclass(frozen=True)
class Linearization:
    """
    Whitened, robustly corrected Jacobians and residuals of the structure rows.

    For the whitening matrix L, the whitened error e = L r, and s = |e|², the
    corrector of Ceres (Triggs et al.) gives residuals ``ẽ = √ρ' / (1 − α) · e``
    and Jacobians ``J̃ = √ρ' (I − α / s · e eᵀ) L J``, where α is the smaller root
    of ``α²/2 − α − s ρ''/ρ' = 0`` when ρ'' > 0 and zero otherwise. Then
    ``J̃ᵀ ẽ = ρ' Jᵀ Lᵀ e`` is the exact gradient and ``J̃ᵀ J̃`` the Gauss-Newton
    model of the robust cost, positive semidefinite in both cases.

    Parameters
    ----------
    camera_jacobians : tuple[FloatArray, ...]
        J̃ of each block group's slots, with shape (S_g, 2, w_g); pinned columns
        are zero, and the column of tied intrinsic parameters is the sum of theirs.
    point_jacobians : FloatArray
        J̃ with respect to the point of the first E rows, with shape (E, 2, 3).
    residuals : FloatArray
        ẽ of each row, with shape (V, 2).
    is_valid : BoolArray
        Whether the derivatives of each row are valid, with shape (V,).
    """

    camera_jacobians: tuple[FloatArray, ...]
    point_jacobians: FloatArray
    residuals: FloatArray
    is_valid: BoolArray

    @classmethod
    def compute(
        cls,
        state: BundleState,
        evaluation: ObservationEvaluation,
        structure: ProblemStructure,
        layout: ParameterLayout,
        whitening: FloatArray,
        loss: RobustLoss,
        method: DerivativeMethod,
        relative_step: float,
    ) -> Linearization:
        """
        Linearize the structure rows at ``state``.

        Parameters
        ----------
        state : BundleState
            Parameters to linearize at.
        evaluation : ObservationEvaluation
            Evaluation of the structure rows at ``state``, reused here.
        structure : ProblemStructure
            Rows and blocks.
        layout : ParameterLayout
            Blocks of the camera parameters.
        whitening : FloatArray
            Whitening matrices of all observations, with shape (O, 2, 2).
        loss : RobustLoss
            Robust loss ρ.
        method : DerivativeMethod
            How camera models differentiate their projections.
        relative_step : float
            Relative step of central differences.
        """
        row_count = structure.row_count
        camera_points = evaluation.camera_points
        point_derivatives = np.zeros((row_count, 2, 3), dtype=np.float64)
        is_valid = np.array(evaluation.is_valid)
        parameter_derivatives: list[FloatArray] = []
        for index, (model, rows) in enumerate(
            zip(state.camera_models, structure.intrinsic_rows, strict=True)
        ):
            parameterization = layout.intrinsic_parameterizations[index]
            if len(rows) == 0:
                parameter_derivatives.append(
                    np.zeros((0, 2, parameterization.width), dtype=np.float64)
                )
                continue
            jacobians = model.jacobians(
                camera_points[rows], method=method, relative_step=relative_step
            )
            point_derivatives[rows] = jacobians.points
            is_valid[rows] &= jacobians.is_valid
            parameter_derivatives.append(parameterization.reduce(jacobians.parameters))
        is_valid &= np.all(np.isfinite(point_derivatives), axis=(1, 2))
        errors = evaluation.errors
        corrector, residuals = cls._corrector(errors, loss)
        row_whitening = corrector @ whitening[structure.rows]
        corrected = row_whitening @ point_derivatives
        rotated = corrected @ state.rotations[structure.row_images]
        pose_group = structure.groups[0]
        pose_rows = pose_group.slot_rows
        pose_jacobians = np.concatenate(
            [
                np.cross(camera_points[pose_rows, np.newaxis, :], corrected[pose_rows]),
                -rotated[pose_rows],
            ],
            axis=2,
        )
        pose_jacobians *= layout.pose_free[structure.row_images[pose_rows]][
            :, np.newaxis, :
        ]
        camera_jacobians = [pose_jacobians]
        for group, members in zip(
            structure.groups[1:], layout.width_groups, strict=True
        ):
            camera_jacobians.append(
                row_whitening[group.slot_rows]
                @ np.concatenate([parameter_derivatives[index] for index in members])
            )
        for group_jacobians, group in zip(
            camera_jacobians, structure.groups, strict=True
        ):
            is_valid[group.slot_rows] &= np.all(
                np.isfinite(group_jacobians), axis=(1, 2)
            )
        return cls(
            camera_jacobians=tuple(camera_jacobians),
            point_jacobians=rotated[: structure.eliminated_count],
            residuals=residuals,
            is_valid=is_valid,
        )

    @staticmethod
    def _corrector(
        errors: FloatArray, loss: RobustLoss
    ) -> tuple[FloatArray, FloatArray]:
        """
        Return the corrector matrices (V, 2, 2) and the corrected residuals (V, 2).

        The matrices map whitened Jacobians to corrected ones.
        """
        squared_norms: FloatArray = np.sum(errors * errors, axis=1)
        first = loss.weights(squared_norms)
        second = loss.second_derivatives(squared_norms)
        root = np.sqrt(np.maximum(first, 0.0))
        is_corrected = (squared_norms > 0.0) & (second > 0.0) & (first > 0.0)
        ratio = np.divide(second, first, out=np.zeros_like(second), where=is_corrected)
        alpha = np.where(
            is_corrected, 1.0 - np.sqrt(1.0 + 2.0 * squared_norms * ratio), 0.0
        )
        alpha_over_norm = np.divide(
            alpha, squared_norms, out=np.zeros_like(alpha), where=is_corrected
        )
        corrector = -alpha_over_norm[:, np.newaxis, np.newaxis] * (
            errors[:, :, np.newaxis] * errors[:, np.newaxis, :]
        )
        corrector[:, 0, 0] += 1.0
        corrector[:, 1, 1] += 1.0
        corrector *= root[:, np.newaxis, np.newaxis]
        residuals = (root / (1.0 - alpha))[:, np.newaxis] * errors
        return corrector, residuals
