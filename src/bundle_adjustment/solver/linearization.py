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
from .robust_correction import RobustCorrection


@dataclass(frozen=True)
class Linearization:
    """
    Whitened, robustly corrected Jacobians and residuals of the structure rows.

    For the whitening matrix L and the whitened error e = L r, the corrector of
    Ceres (``RobustCorrection``) gives residuals ẽ and Jacobians ``J̃ = M L J``,
    so that ``J̃ᵀ ẽ`` is the exact gradient and ``J̃ᵀ J̃`` the Gauss-Newton model of
    the robust cost.

    Parameters
    ----------
    camera_jacobians : tuple[FloatArray, ...]
        J̃ of each block group's slots, with shape (S_g, 2, w_g); pinned columns
        are zero, the column of tied intrinsic parameters is the sum of theirs,
        and the auxiliary group's slots are the rows of system points.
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
            derivatives = jacobians.parameters
            turns = evaluation.turns[rows]
            if np.any(turns):
                # A turn of a panorama is 2π focal lengths wide.
                derivatives = np.array(derivatives)
                fx = model.parameter_names().index("fx")
                derivatives[:, 0, fx] -= 2.0 * np.pi * turns
            parameter_derivatives.append(parameterization.reduce(derivatives))
        is_valid &= np.all(np.isfinite(point_derivatives), axis=(1, 2))
        errors = evaluation.errors
        correction = RobustCorrection.compute(errors, loss)
        row_whitening = correction.matrices @ whitening[structure.rows]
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
            structure.groups[1 : 1 + len(layout.width_groups)],
            layout.width_groups,
            strict=True,
        ):
            camera_jacobians.append(
                row_whitening[group.slot_rows]
                @ np.concatenate([parameter_derivatives[index] for index in members])
            )
        if layout.auxiliary_count > 0:
            camera_jacobians.append(rotated[structure.groups[-1].slot_rows])
        for group_jacobians, group in zip(
            camera_jacobians, structure.groups, strict=True
        ):
            is_valid[group.slot_rows] &= np.all(
                np.isfinite(group_jacobians), axis=(1, 2)
            )
        return cls(
            camera_jacobians=tuple(camera_jacobians),
            point_jacobians=rotated[: structure.eliminated_count],
            residuals=correction.residuals,
            is_valid=is_valid,
        )
