from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .active_problem import ActiveProblem
from .bundle_state import BundleState
from .camera_prior_terms import CameraPriorTerms
from .covariance_estimation import CovarianceEstimation
from .orientation_prior_terms import OrientationPriorTerms
from .point_elimination import PointElimination
from .point_prior_terms import PointPriorTerms
from .problem_context import ProblemContext
from .scale_bar_terms import ScaleBarTerms


@dataclass(frozen=True)
class CheckPointCovariance:
    """
    Predicted covariances of check points triangulated from cameras of known covariance.

    A check point is triangulated from its own observations with the cameras
    fixed, so its error has two independent sources: its pixels, and the error
    of the cameras, whose estimate does not use them. To first order, with V the
    point block and W the couplings of its observations at the triangulated
    position, and Σ_c the covariance of the camera parameters, it is
    ``V⁻¹ + V⁻¹ Wᵀ Σ_c W V⁻¹``. Directions that V leaves undetermined, such as
    the ray of a point seen once, make the covariance NaN.

    Parameters
    ----------
    points : IntegerArray
        Check points with valid observations, with shape (P_c,).
    covariances : FloatArray
        Predicted covariance of each of them, NaN where undetermined, with
        shape (P_c, 3, 3).
    """

    points: IntegerArray
    covariances: FloatArray

    @classmethod
    def compute(
        cls,
        context: ProblemContext,
        state: BundleState,
        is_check_observation: BoolArray,
        is_check_point: BoolArray,
        camera: FloatArray,
        rank_tolerance: float,
    ) -> CheckPointCovariance:
        """
        Predict the covariances of the check points at ``state``.

        Parameters
        ----------
        context : ProblemContext
            Observations, blocks, and settings of the adjustment.
        state : BundleState
            Refined cameras with the triangulated check points.
        is_check_observation : BoolArray
            Whether each observation sees a check point, with shape (O,).
        is_check_point : BoolArray
            Whether each point is a check point, with shape (M,).
        camera : FloatArray
            Covariance Σ_c of the reduced camera system, with shape
            (system size, system size).
        rank_tolerance : float
            Eigenvalue of a point block, relative to its largest, below which a
            direction is undetermined.
        """
        check_context = replace(
            context,
            layout=replace(context.layout, free_points=is_check_point),
            is_reduced_system_formed=True,
            camera_priors=CameraPriorTerms.create(None),
            point_priors=PointPriorTerms.create(None),
            orientation_priors=OrientationPriorTerms.create(None),
            scale_bars=ScaleBarTerms.create(None),
        )
        rows = np.flatnonzero(is_check_observation)
        evaluation = check_context.evaluate(state, rows)
        is_active = np.zeros(len(is_check_observation), dtype=np.bool_)
        is_active[rows[evaluation.is_valid]] = True
        problem = ActiveProblem.create(
            check_context, state, is_active, evaluation, rows
        )
        equations = problem.equations
        inverse_points, is_null = CovarianceEstimation.inverse_point_blocks(
            equations.point_matrices, rank_tolerance
        )
        elimination = PointElimination.with_inverse(
            equations,
            inverse_points,
            check_context.layout.is_pinned.astype(np.float64),
        )
        covariances = (
            inverse_points
            + inverse_points
            @ CovarianceEstimation.coupled(elimination, camera)
            @ inverse_points
        )
        covariances[np.any(is_null, axis=1)] = np.nan
        return cls(points=problem.structure.points, covariances=covariances)
