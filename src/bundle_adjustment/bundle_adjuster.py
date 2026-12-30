from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray
from camera_parameter import DerivativeMethod
from rotation import SingleRotation

from .adjustment_result import AdjustmentResult
from .check_point_parameters import CheckPointParameters
from .control_points import ControlPoints
from .invalid_observation_policy import InvalidObservationPolicy
from .linear_solver import LinearSolver
from .observations import Observations
from .parameter_mask import ParameterMask
from .preconditioner import Preconditioner
from .prior_residuals import PriorResiduals
from .priors import Priors
from .reconstruction import Reconstruction
from .reconstruction_covariance import ReconstructionCovariance
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss
from .scale_bars import ScaleBars
from .solver import (
    ActiveProblem,
    BundleState,
    CameraPriorTerms,
    CheckPointCovariance,
    ConstrainedScene,
    CovarianceBlocks,
    GaugeFreedom,
    ObservationWorldRays,
    OrientationPriorTerms,
    ParameterLayout,
    PointPriorTerms,
    ProblemContext,
    ReducedCameraSystem,
    ScaleBarTerms,
    SchurSolver,
)
from .solver.batched import apply
from .solver.schur_solvers import DenseSchurSolver, IterativeSchurSolver
from .termination_reason import TerminationReason

_DEFAULT_LOSS = TrivialLoss()
_DEFAULT_CHECK_POINT_PARAMETERS = CheckPointParameters()
_MIN_DAMPING = 1e-12
_MAX_DAMPING = 1e16
_PLACED_WHITENED_DISTANCE = 1e-6
# Smallest relative decrease of the cost that counts as progress, whatever the tolerances.
_MIN_PROGRESS = 1e-6


@dataclass(frozen=True)
class BundleAdjuster:
    """
    Levenberg-Marquardt refinement of cameras and points by reprojection errors.

    It minimizes ``0.5 * Σ ρ(rᵀ Σ⁻¹ r)`` over the free parameters, where r is the
    reprojection error of an observation and Σ its pixel covariance. Every step
    eliminates the points (Schur complement) and solves the reduced camera system
    by ``linear_solver``; the sparsity of the system is analysed once per
    adjustment. Derivatives come from ``CameraModel.jacobians``, so every camera
    model works, and robust losses enter through the corrector of Ceres.

    The damping D is ``μ · diag(JᵀJ)`` with the diagonal clamped to
    [1e-6, 1e32], as in Ceres: μ starts at ``initial_damping``, shrinks by
    ``max(1/3, 1 − (2ρ − 1)³)`` after a step of gain ratio ρ, and doubles
    with each consecutive rejection. A step is accepted when ρ exceeds
    ``min_gain_ratio``, where ρ is the actual cost decrease over the decrease of
    the undamped linear model.

    Termination follows Ceres: the function tolerance stops when a step changes
    the cost by at most ``function_tolerance · cost``, unless it is rejected and
    makes observations invalid; the parameter tolerance
    when ``|Δx| ≤ parameter_tolerance · (|x| + parameter_tolerance)``, with x the
    camera centers, camera model parameters, and points; the gradient tolerance
    when the largest gradient component falls to ``gradient_tolerance`` times its
    value at the start, the relative test of Ceres 1 (Ceres 2 uses the same
    default as an absolute bound, which depends on the scale of the cost). The start
    may be far steeper than the scene elsewhere, such as with a point beside a camera
    plane, so while ``function_tolerance`` is positive the gradient test also needs a
    linear model that promises no larger decrease than that tolerance.

    Rejected steps raise the damping, and a heavily damped step is short and
    changes little wherever it starts, so a test that such a step meets is only
    believed if it is met again after the damping has returned to
    ``initial_damping`` without the cost falling in between. If steps failed there
    because they made observations invalid while the linear model promised
    progress, the adjustment reports ``TerminationReason.NO_PROGRESS``.

    Parameters
    ----------
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ applied to each squared whitened error.
    max_iterations : int, default 100
        Most iterations, counting rejected steps.
    function_tolerance : float, default 1e-6
        Relative cost change at which to stop.
    parameter_tolerance : float, default 1e-8
        Relative step size at which to stop.
    gradient_tolerance : float, default 1e-10
        Largest gradient component, relative to its initial value, at which to stop
        once the linear model promises no decrease beyond ``function_tolerance``
        either; zero for ``function_tolerance`` leaves the gradient alone to decide.
    initial_damping : float, default 1e-4
        Starting damping μ, relative to the diagonal of the normal matrix.
    relative_step : float, default 1e-6
        Relative step of central differences, used only by
        ``DerivativeMethod.CENTRAL_DIFFERENCE``.
    chunk_entries : int, default 4_000_000
        Most matrix entries computed at once, which bounds the memory of the
        products of observations besides the reduced camera system itself.
    linear_solver : LinearSolver, default LinearSolver.DENSE_SCHUR
        How each step solves the reduced camera system.
    preconditioner : Preconditioner, default Preconditioner.SCHUR_JACOBI
        Preconditioner of ``LinearSolver.ITERATIVE_SCHUR``.
    forcing_tolerance : float, default 0.1
        Forcing tolerance η of the inexact steps of ``LinearSolver.ITERATIVE_SCHUR``.
    max_linear_iterations : int, default 500
        Most conjugate gradient iterations per step of
        ``LinearSolver.ITERATIVE_SCHUR``.
    invalid_observation_policy : InvalidObservationPolicy, default DEACTIVATE
        What a step does to observations that it makes project invalidly.
    derivative_method : DerivativeMethod, default DerivativeMethod.ANALYTIC
        How camera models differentiate their projections.
    min_gain_ratio : float, default 1e-3
        Smallest gain ratio of an accepted step.
    check_point_parameters : CheckPointParameters, default CheckPointParameters()
        When a check point triangulated after the adjustment counts as determined.
    max_deactivated_fraction : float, default 0.5
        Largest share of the observations used at the start that accepted steps
        may deactivate; beyond it the adjustment stops with
        ``TerminationReason.OBSERVATIONS_DEACTIVATED`` instead of converging
        on what is left.
    gauge_rank_tolerance : float, default 1e-6
        Singular value of the unit-scaled gauge constraints, relative to the
        largest, below which a similarity direction counts as free; it sets
        ``gauge_dimension``. Not smaller than the accuracy of the adjustment, at
        which a converged scene meets a degeneracy such as optical axes that
        meet.
    gauge_determined_tolerance : float, default 1e-6
        Largest entry of a unit free direction at a lever arm or bias below
        which it counts as determined (``is_lever_arm_determined``,
        ``is_bias_determined``).
    covariance_rank_tolerance : float, default 1e-12
        Relative eigenvalue of a point block, and reciprocal condition number
        of the scaled reduced camera system, below which ``covariances`` treats
        them as singular: undetermined points become NaN, and an undetermined
        camera system raises.

    Raises
    ------
    ValueError
        If a count is not positive, a tolerance or step is negative or not finite,
        the forcing tolerance is not in (0, 1), the gain ratio not in [0, 1), or
        the deactivated fraction not in (0, 1].
    """

    loss: RobustLoss = _DEFAULT_LOSS
    max_iterations: int = 100
    function_tolerance: float = 1e-6
    parameter_tolerance: float = 1e-8
    gradient_tolerance: float = 1e-10
    initial_damping: float = 1e-4
    relative_step: float = 1e-6
    chunk_entries: int = 4_000_000
    linear_solver: LinearSolver = LinearSolver.DENSE_SCHUR
    preconditioner: Preconditioner = Preconditioner.SCHUR_JACOBI
    forcing_tolerance: float = 0.1
    max_linear_iterations: int = 500
    invalid_observation_policy: InvalidObservationPolicy = (
        InvalidObservationPolicy.DEACTIVATE
    )
    derivative_method: DerivativeMethod = DerivativeMethod.ANALYTIC
    min_gain_ratio: float = 1e-3
    check_point_parameters: CheckPointParameters = _DEFAULT_CHECK_POINT_PARAMETERS
    max_deactivated_fraction: float = 0.5
    gauge_rank_tolerance: float = 1e-6
    gauge_determined_tolerance: float = 1e-6
    covariance_rank_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, count in (
            ("max iterations", self.max_iterations),
            ("chunk entries", self.chunk_entries),
            ("max linear iterations", self.max_linear_iterations),
        ):
            if count <= 0:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")
        for name, value in (
            ("function tolerance", self.function_tolerance),
            ("parameter tolerance", self.parameter_tolerance),
            ("gradient tolerance", self.gradient_tolerance),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"Invalid {name}: must be non-negative and finite, got {value}."
                )
        for name, value in (
            ("initial damping", self.initial_damping),
            ("relative step", self.relative_step),
            ("gauge rank tolerance", self.gauge_rank_tolerance),
            ("gauge determined tolerance", self.gauge_determined_tolerance),
            ("covariance rank tolerance", self.covariance_rank_tolerance),
        ):
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if not 0.0 < self.forcing_tolerance < 1.0:
            raise ValueError(
                f"Invalid forcing tolerance: must lie in (0, 1), got {self.forcing_tolerance}."
            )
        if not 0.0 < self.max_deactivated_fraction <= 1.0:
            raise ValueError(
                f"Invalid max deactivated fraction: must lie in (0, 1], got {self.max_deactivated_fraction}."
            )
        if not 0.0 <= self.min_gain_ratio < 1.0:
            raise ValueError(
                f"Invalid min gain ratio: must lie in [0, 1), got {self.min_gain_ratio}."
            )

    def adjust[S: SingleRotation](
        self,
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None = None,
        priors: Priors | None = None,
    ) -> AdjustmentResult[S]:
        """
        Refine ``reconstruction`` to fit ``observations`` and ``priors``.

        The start must lie near the solution in the frame of the priors: a
        scene in an arbitrary SfM frame must first be moved there by a
        similarity (``Reconstruction.transformed``), such as the one that
        Georeferencing estimates from camera centers or markers. Otherwise the
        first steps pull the cameras onto the priors away from their points,
        which end up behind them, and the adjustment stops with
        ``TerminationReason.OBSERVATIONS_DEACTIVATED``.

        Observations that do not project validly at the start are left out; when
        none does and no prior moves the scene either, it is returned as it was
        with ``TerminationReason.NO_VALID_OBSERVATIONS``.
        Observations that a step makes invalid, such as by moving a point behind
        a camera, are handled by ``invalid_observation_policy``. Priors are always
        used; once they determine the similarity of the scene, the mask should not
        fix the gauge. Fixed control points are moved to their measured positions
        and fixed, and weighted control points on free points without an
        observation that projects validly at the start take their measured
        positions, from which valid observations then refine them. Check points and their observations are left out; afterwards
        each check point is triangulated linearly from its rays through the
        refined cameras and refined by its reprojection errors with the cameras
        fixed, its observations keeping ``is_used`` false, and screened by
        ``check_point_parameters``.

        Parameters
        ----------
        reconstruction : Reconstruction
            Initial scene.
        observations : Observations
            Observed pixels of points in images.
        mask : ParameterMask or None, default None
            Free parameters; ``None`` frees every parameter.
        priors : Priors or None, default None
            Measurements of camera centers, camera orientations, control points,
            and distances between points; ``None`` for none.

        Raises
        ------
        ValueError
            If the observations, the mask, or the priors do not match the
            reconstruction.
        """
        mask = self._mask(reconstruction, observations, mask, priors)
        scene = ConstrainedScene[S].create(
            reconstruction, observations, mask, self._control_points(priors)
        )
        origin = self._world_origin(scene.reconstruction, priors)
        context = self._context(observations, scene.mask, priors, origin)
        layout = context.layout
        state = self._state(scene.reconstruction, priors, origin)
        every_row = np.arange(observations.count)
        start = context.evaluate(state, every_row)
        problem = ActiveProblem.create(
            context, state, start.is_valid & ~scene.is_excluded, start, every_row
        )
        is_initially_used = problem.is_active
        solver = self._schur_solver(layout.system_size)
        initial_cost = problem.cost
        gradient_threshold = (
            self.gradient_tolerance * problem.equations.gradient_max_norm()
        )
        damping = self.initial_damping
        growth = 2.0
        reason = TerminationReason.MAX_ITERATIONS
        iteration = 0
        # The cost when the damping last returned to its start, the decrease that the
        # linear model promised there, and whether the steps since
        # the last accepted one lost observations.
        restart_cost = math.inf
        promised = math.inf
        is_blocked = False
        progress = max(self.function_tolerance, _MIN_PROGRESS)
        while iteration < self.max_iterations:
            equations = problem.equations
            gradient = equations.gradient_max_norm()
            if gradient <= gradient_threshold and (iteration == 0 or gradient <= 0.0):
                reason = (
                    TerminationReason.NO_VALID_OBSERVATIONS
                    if iteration == 0
                    and not np.any(is_initially_used)
                    and not np.all(scene.is_excluded)
                    else TerminationReason.GRADIENT_TOLERANCE
                )
                break
            iteration += 1
            met: TerminationReason | None = None
            tested_damping = damping
            is_accepted = False
            system = ReducedCameraSystem.damped(equations, damping)
            camera_step = solver.solve(system)
            candidate = None
            decreases: FloatArray = np.zeros(0, dtype=np.float64)
            prior_decrease = 0.0
            if camera_step is not None:
                point_steps = system.point_steps(camera_step)
                step_norm = math.hypot(
                    float(np.linalg.norm(camera_step)),
                    float(np.linalg.norm(point_steps)),
                )
                decreases = equations.model_decreases(camera_step, point_steps)
                prior_decrease = equations.prior_model_decrease(
                    camera_step, point_steps
                )
                decrease_bound = float(np.sum(decreases)) + prior_decrease
                if tested_damping <= self.initial_damping:
                    promised = decrease_bound
                is_step_small = step_norm <= self.parameter_tolerance * (
                    state.parameter_norm() + self.parameter_tolerance
                )
                if gradient <= gradient_threshold and (
                    self.function_tolerance <= 0.0
                    or is_step_small
                    or decrease_bound <= progress * problem.cost
                ):
                    met = TerminationReason.GRADIENT_TOLERANCE
                elif is_step_small:
                    met = TerminationReason.PARAMETER_TOLERANCE
                else:
                    full_point_steps = np.zeros_like(state.points)
                    full_point_steps[problem.structure.points] = point_steps
                    candidate = state.stepped(layout, camera_step, full_point_steps)
            if candidate is not None:
                structure = problem.structure
                evaluation = context.evaluate(
                    candidate, structure.rows, structure.intrinsic_rows
                )
                prior_evaluation = context.evaluate_priors(candidate)
                is_kept = evaluation.is_valid
                is_keeping_all = bool(np.all(is_kept))
                if self.invalid_observation_policy.is_deactivating or is_keeping_all:
                    current_cost = (
                        problem.evaluation.cost(is_kept)
                        + problem.prior_evaluation.cost()
                    )
                    decrease = current_cost - (
                        evaluation.cost() + prior_evaluation.cost()
                    )
                    predicted = float(np.sum(decreases[is_kept])) + prior_decrease
                    is_accepted = (
                        predicted > 0.0 and decrease > self.min_gain_ratio * predicted
                    )
                    if is_accepted:
                        gain = decrease / predicted
                        state = candidate
                        problem = problem.advanced(
                            context, state, evaluation, prior_evaluation
                        )
                        damping = max(
                            damping * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3),
                            _MIN_DAMPING,
                        )
                        growth = 2.0
                        deactivated_count = int(
                            np.count_nonzero(is_initially_used & ~problem.is_active)
                        )
                        if deactivated_count > self.max_deactivated_fraction * int(
                            np.count_nonzero(is_initially_used)
                        ):
                            reason = TerminationReason.OBSERVATIONS_DEACTIVATED
                            break
                    # A rejected step that loses observations tells nothing about
                    # the cost of all of them.
                    if (is_accepted or is_keeping_all) and abs(
                        decrease
                    ) <= self.function_tolerance * current_cost:
                        met = TerminationReason.FUNCTION_TOLERANCE
                if not (is_accepted or is_keeping_all):
                    is_blocked = True
            if met is not None:
                if tested_damping > self.initial_damping and (
                    problem.cost < (1.0 - progress) * restart_cost
                ):
                    restart_cost = problem.cost
                    promised = math.inf
                    is_blocked = False
                    damping = self.initial_damping
                    growth = 2.0
                    continue
                reason = (
                    TerminationReason.NO_PROGRESS
                    if is_blocked and promised > progress * problem.cost
                    else met
                )
                break
            if is_accepted:
                is_blocked = False
                continue
            damping *= growth
            growth *= 2.0
            if damping > _MAX_DAMPING:
                reason = TerminationReason.NO_PROGRESS
                break
        refined = state.to_reconstruction(scene.reconstruction, scene.mask.points)
        residuals = self._residuals(context, state, problem)
        control_points = self._control_points(priors)
        is_check_point_determined = np.zeros(0, dtype=np.bool_)
        if control_points is not None and np.any(control_points.is_excluded):
            refined, is_check_point_determined = self._triangulated(
                refined, observations, scene.is_excluded, residuals, control_points
            )
        camera_center_priors = None if priors is None else priors.camera_centers
        gauge = GaugeFreedom.create(
            state,
            layout,
            problem.structure,
            context,
            self.gauge_rank_tolerance,
            self.gauge_determined_tolerance,
        )
        return AdjustmentResult(
            reconstruction=refined,
            initial_cost=initial_cost,
            final_cost=problem.cost,
            iteration_count=iteration,
            termination_reason=reason,
            is_used=problem.is_active,
            is_deactivated=is_initially_used & ~problem.is_active,
            residuals=residuals,
            priors=self._refined_priors(priors, state),
            is_lever_arm_determined=self._is_auxiliary_determined(
                gauge, layout.lever_arm_blocks
            ),
            is_bias_determined=self._is_auxiliary_determined(gauge, layout.bias_blocks),
            camera_center_residuals=(
                None
                if camera_center_priors is None
                else PriorResiduals(
                    differences=problem.prior_evaluation.camera_centers.differences,
                    whitened=problem.prior_evaluation.camera_centers.errors,
                )
            ),
            camera_orientation_residuals=(
                None
                if priors is None or priors.camera_orientations is None
                else PriorResiduals(
                    differences=problem.prior_evaluation.orientations.differences,
                    whitened=problem.prior_evaluation.orientations.errors,
                )
            ),
            scale_bar_residuals=(
                None
                if priors is None or priors.scale_bars is None
                else PriorResiduals(
                    differences=problem.prior_evaluation.scale_bars.differences,
                    whitened=problem.prior_evaluation.scale_bars.errors,
                )
            ),
            control_point_residuals=(
                None
                if control_points is None
                else self._control_point_residuals(
                    refined, control_points, is_check_point_determined
                )
            ),
            gauge_dimension=gauge.dimension,
        )

    def covariances[S: SingleRotation](
        self,
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None = None,
        use_variance_factor: bool = False,
        *,
        priors: Priors | None = None,
    ) -> ReconstructionCovariance:
        """
        Propagate the pixel and prior covariances into the parameters of ``reconstruction``.

        The covariance of the free parameters is the inverse of the normal matrix
        ``J̃ᵀ J̃`` of the whitened, robustly corrected observations and priors,
        linearized at ``reconstruction``, which is usually the result of
        ``adjust``. When neither ``mask`` nor ``priors`` remove some similarity
        transformations of the scene (see ``ParameterMask.fixing_gauge``), exactly
        those directions are removed and the result is the Moore-Penrose inverse:
        the covariances of the minimum-norm solution. Priors that determine the
        similarity give the covariances in their world frame without any gauge.

        Parameters
        ----------
        reconstruction : Reconstruction
            Scene to linearize at.
        observations : Observations
            Observed pixels and their covariances.
        mask : ParameterMask or None, default None
            Free parameters; ``None`` frees every parameter.
        use_variance_factor : bool, default False
            Scale the covariances by the a posteriori variance factor
            ``Σ ρ'(s) s / (2 · O + R − rank)`` for O used observations and R
            prior residuals, three per position or orientation prior and one per
            scale bar, weighted control points on fixed, observed, or system
            points counting among them, where the rank of the normal matrix is the number of unknowns,
            tied parameters counting once, less the gauge freedom and the
            undetermined point directions. ``Σ ρ'(s) s``, over observations and
            priors with their own losses, is the weighted sum of squares of the
            reweighted least-squares problem whose normal matrix is inverted,
            ``2 · cost`` for ``TrivialLoss``; under a robust loss it discounts
            outliers as their weights do.
        priors : Priors or None, default None
            Measurements of camera centers, camera orientations, control points,
            and distances between points; ``None`` for none.
            Fixed control points are fixed at their measured positions, and check
            points and their observations are left out, as in ``adjust``; the
            covariance of each check point is then predicted at its position in
            ``reconstruction`` from its own observations and the covariance of
            the cameras, ``V⁻¹ + V⁻¹ Wᵀ Σ_c W V⁻¹``, NaN where its observations
            do not determine it. Check points that ``check_point_parameters``
            rejects in ``adjust`` still get their prediction, which shows why,
            such as the large covariance along a narrow triangulation angle. A scale bar that ends at a free point without
            a valid observation or a weighted control point is left out, and
            that point is NaN like any undetermined point. After
            estimating lever arms, pass ``AdjustmentResult.priors``, which
            hold the refined lever arms.

        Raises
        ------
        ValueError
            If the observations or the mask do not match the reconstruction, or the
            variance factor is requested without redundant observations.
        numpy.linalg.LinAlgError
            If the free parameters are not determined beyond the gauge.
        """
        mask = self._mask(reconstruction, observations, mask, priors)
        scene = ConstrainedScene[S].create(
            reconstruction,
            observations,
            mask,
            self._control_points(priors),
            is_placing_unobserved=False,
        )
        origin = self._world_origin(scene.reconstruction, priors)
        priors = self._determinable_scale_bars(priors, scene, observations, origin)
        context = self._context(
            observations, scene.mask, priors, origin, is_reduced_system_formed=True
        )
        layout = context.layout
        state = self._state(scene.reconstruction, priors, origin)
        every_row = np.arange(observations.count)
        start = context.evaluate(state, every_row)
        problem = ActiveProblem.create(
            context, state, start.is_valid & ~scene.is_excluded, start, every_row
        )
        structure = problem.structure
        covariance_blocks = CovarianceBlocks.compute(
            problem.equations,
            GaugeFreedom.create(
                state,
                layout,
                structure,
                context,
                self.gauge_rank_tolerance,
                self.gauge_determined_tolerance,
            ),
            self.covariance_rank_tolerance,
        )
        factor = 1.0
        if use_variance_factor:
            rank = (
                layout.camera_unknown_count
                + 3 * structure.point_count
                - covariance_blocks.rank_deficiency
            )
            camera_prior_norms = problem.prior_evaluation.camera_centers.squared_norms
            orientation_norms = problem.prior_evaluation.orientations.squared_norms
            scale_bar_norms = problem.prior_evaluation.scale_bars.squared_norms
            # A control point on a free point without observations adds as many
            # unknowns as equations, and its residual is not refined.
            point_priors = context.point_priors
            is_eliminated, _ = point_priors.eliminated(structure)
            prior_points = point_priors.point_indices
            is_counted = (
                is_eliminated
                | np.greater_equal(layout.point_blocks[prior_points], 0)
                | ~scene.mask.points[prior_points]
            )
            point_prior_norms = problem.prior_evaluation.points.squared_norms[
                is_counted
            ]
            redundancy = (
                2 * structure.row_count
                + 3
                * (
                    len(camera_prior_norms)
                    + len(point_prior_norms)
                    + len(orientation_norms)
                )
                + len(scale_bar_norms)
                - rank
            )
            if redundancy <= 0:
                raise ValueError(
                    "Invalid variance factor: the observations have no redundancy."
                )
            squared_norms = problem.evaluation.squared_norms
            weighted_sum = sum(
                float(np.sum(loss.weights(norms) * norms))
                for loss, norms in (
                    (self.loss, squared_norms),
                    (context.camera_priors.loss, camera_prior_norms),
                    (point_priors.loss, point_prior_norms),
                    (context.orientation_priors.loss, orientation_norms),
                    (context.scale_bars.loss, scale_bar_norms),
                )
            )
            factor = weighted_sum / redundancy
        point_covariances = np.zeros((reconstruction.point_count, 3, 3))
        point_covariances[layout.free_points] = np.nan
        point_covariances[structure.points] = covariance_blocks.points * factor
        camera = covariance_blocks.camera * factor
        system_positions = layout.auxiliary_positions[layout.system_point_blocks]
        point_covariances[layout.system_points] = camera[
            system_positions[:, :, np.newaxis], system_positions[:, np.newaxis, :]
        ]
        # Weighted control points on free points without active observations are
        # known only by their measurements, where ``adjust`` places them; one
        # elsewhere did not reach its measurement and stays undetermined.
        control_points = self._control_points(priors)
        if control_points is not None:
            indices = control_points.point_indices
            measurements = control_points.measurements
            offsets = apply(
                measurements.whitening_matrices,
                reconstruction.points[indices] - measurements.positions,
            )
            is_measured_only = (
                control_points.is_weighted
                & layout.eliminated_points[indices]
                & ~np.isin(indices, structure.points)
                & np.less_equal(
                    np.linalg.norm(offsets, axis=1), _PLACED_WHITENED_DISTANCE
                )
            )
            point_covariances[indices[is_measured_only]] = (
                control_points.measurements.covariances[is_measured_only] * factor
            )
            if np.any(control_points.is_excluded):
                is_check_point = np.zeros(reconstruction.point_count, dtype=np.bool_)
                is_check_point[indices[control_points.is_excluded]] = True
                check_points = CheckPointCovariance.compute(
                    context,
                    state,
                    scene.is_excluded,
                    is_check_point,
                    covariance_blocks.camera,
                    self.covariance_rank_tolerance,
                )
                point_covariances[check_points.points] = (
                    check_points.covariances * factor
                )
        poses = np.zeros((reconstruction.image_count, 6, 6), dtype=np.float64)
        blocks = 6 * np.arange(len(layout.posed_images))[:, np.newaxis] + np.arange(6)
        poses[layout.posed_images] = camera[
            blocks[:, :, np.newaxis], blocks[:, np.newaxis, :]
        ]
        intrinsics: list[FloatArray] = []
        for index, free in enumerate(layout.intrinsic_free):
            # Tied parameters share a position, so their rows and columns repeat: T Σ Tᵀ.
            positions = layout.intrinsic_parameter_positions(index)
            covariance = np.zeros((len(free), len(free)), dtype=np.float64)
            covariance[np.ix_(free, free)] = camera[np.ix_(positions, positions)]
            intrinsics.append(covariance)
        free_positions = layout.free_positions
        return ReconstructionCovariance(
            poses=poses,
            camera_centers=np.array(poses[:, 3:, 3:]),
            intrinsics=intrinsics,
            points=point_covariances,
            camera_parameters=camera[np.ix_(free_positions, free_positions)],
            lever_arms=(
                None
                if priors is None or priors.camera_centers is None
                else self._auxiliary_covariances(
                    camera, layout, layout.lever_arm_blocks
                )
            ),
            biases=(
                None
                if priors is None or priors.camera_centers is None
                else self._auxiliary_covariances(camera, layout, layout.bias_blocks)
            ),
            lever_arm_poses=(
                None
                if priors is None or priors.camera_centers is None
                else self._auxiliary_pose_covariances(
                    camera, layout, layout.lever_arm_blocks, reconstruction.image_count
                )
            ),
            bias_poses=(
                None
                if priors is None or priors.camera_centers is None
                else self._auxiliary_pose_covariances(
                    camera, layout, layout.bias_blocks, reconstruction.image_count
                )
            ),
            variance_factor=factor,
            gauge_dimension=covariance_blocks.gauge_dimension,
        )

    def _context(
        self,
        observations: Observations,
        mask: ParameterMask,
        priors: Priors | None,
        origin: FloatArray,
        is_reduced_system_formed: bool | None = None,
    ) -> ProblemContext:
        camera_center_priors = None if priors is None else priors.camera_centers
        scale_bars = None if priors is None else priors.scale_bars
        is_lever_arm_free = (
            None
            if camera_center_priors is None
            else camera_center_priors.is_each_lever_arm_estimated
        )
        return ProblemContext(
            observations=observations,
            whitening=observations.whitening_matrices,
            layout=ParameterLayout.from_mask(
                mask,
                is_lever_arm_free,
                0 if camera_center_priors is None else camera_center_priors.bias_count,
                None if scale_bars is None else scale_bars.endpoint_indices,
            ),
            loss=self.loss,
            derivative_method=self.derivative_method,
            relative_step=self.relative_step,
            chunk_entries=self.chunk_entries,
            is_reduced_system_formed=(
                self.linear_solver.is_reduced_system_formed
                if is_reduced_system_formed is None
                else is_reduced_system_formed
            ),
            camera_priors=CameraPriorTerms.create(camera_center_priors, origin),
            point_priors=PointPriorTerms.create(self._control_points(priors), origin),
            orientation_priors=OrientationPriorTerms.create(
                None if priors is None else priors.camera_orientations
            ),
            scale_bars=ScaleBarTerms.create(scale_bars),
        )

    @staticmethod
    def _state[S: SingleRotation](
        reconstruction: Reconstruction[S], priors: Priors | None, origin: FloatArray
    ) -> BundleState:
        camera_center_priors = None if priors is None else priors.camera_centers
        return BundleState.from_reconstruction(
            reconstruction,
            None if camera_center_priors is None else camera_center_priors.lever_arms,
            None if camera_center_priors is None else camera_center_priors.biases,
            origin,
        )

    @staticmethod
    def _refined_priors(priors: Priors | None, state: BundleState) -> Priors | None:
        """Return ``priors`` with the lever arms and biases where the adjustment ended."""
        if priors is None or priors.camera_centers is None:
            return priors
        return replace(
            priors,
            camera_centers=replace(
                priors.camera_centers,
                lever_arms=state.lever_arms,
                biases=state.biases,
            ),
        )

    @staticmethod
    def _is_auxiliary_determined(
        gauge: GaugeFreedom, blocks: IntegerArray
    ) -> BoolArray:
        """Return whether each of some auxiliary blocks, −1 for fixed ones, is fixed or determined."""
        is_determined = np.ones(len(blocks), dtype=np.bool_)
        is_free = np.greater_equal(blocks, 0)
        is_determined[is_free] = gauge.is_auxiliary_determined[blocks[is_free]]
        return is_determined

    @staticmethod
    def _auxiliary_covariances(
        camera: FloatArray, layout: ParameterLayout, blocks: IntegerArray
    ) -> FloatArray:
        """Return the covariance of each of some auxiliary blocks, zero for −1, (n, 3, 3)."""
        covariances = np.zeros((len(blocks), 3, 3), dtype=np.float64)
        is_free = np.greater_equal(blocks, 0)
        positions = layout.auxiliary_positions[blocks[is_free]]
        covariances[is_free] = camera[
            positions[:, :, np.newaxis], positions[:, np.newaxis, :]
        ]
        return covariances

    @staticmethod
    def _auxiliary_pose_covariances(
        camera: FloatArray, layout: ParameterLayout, blocks: IntegerArray, count: int
    ) -> FloatArray:
        """Return the cross-covariance of some auxiliary blocks, −1 for fixed, with each pose, (n, N, 3, 6)."""
        covariances = np.zeros((len(blocks), count, 3, 6), dtype=np.float64)
        is_free = np.greater_equal(blocks, 0)
        rows = layout.auxiliary_positions[blocks[is_free]]
        columns = 6 * np.arange(len(layout.posed_images))[:, np.newaxis] + np.arange(6)
        values = camera[
            rows[:, np.newaxis, :, np.newaxis], columns[np.newaxis, :, np.newaxis, :]
        ]
        free_rows = np.flatnonzero(is_free)
        covariances[free_rows[:, np.newaxis], layout.posed_images[np.newaxis, :]] = (
            values
        )
        return covariances

    @staticmethod
    def _world_origin[S: SingleRotation](
        reconstruction: Reconstruction[S], priors: Priors | None
    ) -> FloatArray:
        """
        Return the origin the solver measures positions from.

        It is the median of the measured positions, where the adjusted scene ends
        up, or without priors the median of the camera centers, so that projected
        coordinates with large offsets converge like local ones. A mean would be
        dragged away from the scene by one wrong measurement, such as a null fix.
        """
        measured: list[FloatArray] = [np.zeros((0, 3), dtype=np.float64)]
        if priors is not None and priors.camera_centers is not None:
            measured.append(priors.camera_centers.measurements.positions)
        if priors is not None and priors.control_points is not None:
            measured.append(priors.control_points.measurements.positions)
        positions = np.concatenate(measured)
        if len(positions) == 0:
            positions = np.stack(
                [extrinsic.camera_center for extrinsic in reconstruction.extrinsics]
            )
        median: FloatArray = np.median(positions, axis=0)
        return median

    @staticmethod
    def _determinable_scale_bars[S: SingleRotation](
        priors: Priors | None,
        scene: ConstrainedScene[S],
        observations: Observations,
        origin: FloatArray,
    ) -> Priors | None:
        """
        Return ``priors`` without the scale bars that end at an undetermined point.

        A free endpoint without a valid observation or a weighted control point
        is undetermined, as an eliminated point would be: it takes up the
        length of its bars, which then tell nothing about the rest, so they are
        left out and the endpoint gets NaN like any undetermined point.
        """
        if priors is None or priors.scale_bars is None:
            return priors
        bars = priors.scale_bars
        _, is_valid = BundleState.from_reconstruction(
            scene.reconstruction, origin=origin
        ).project(observations)
        is_determinable = ~scene.mask.points | np.greater(
            np.bincount(
                observations.point_indices[is_valid & ~scene.is_excluded],
                minlength=scene.reconstruction.point_count,
            ),
            0,
        )
        control_points = priors.control_points
        if control_points is not None:
            is_determinable[
                control_points.point_indices[control_points.is_weighted]
            ] = True
        is_kept = np.all(is_determinable[bars.point_indices], axis=1)
        return replace(
            priors,
            scale_bars=ScaleBars(
                point_indices=bars.point_indices[is_kept],
                distances=bars.distances[is_kept],
                standard_deviations=bars.standard_deviations[is_kept],
                loss=bars.loss,
            )
            if np.any(is_kept)
            else None,
        )

    @staticmethod
    def _control_points(priors: Priors | None) -> ControlPoints | None:
        return None if priors is None else priors.control_points

    def _triangulated[S: SingleRotation](
        self,
        reconstruction: Reconstruction[S],
        observations: Observations,
        is_excluded: BoolArray,
        residuals: FloatArray,
        control_points: ControlPoints,
    ) -> tuple[Reconstruction[S], BoolArray]:
        """
        Triangulate the check points from the refined cameras, which stay fixed.

        Each check point starts from the linear triangulation of its rays, since
        its input position may lie far from them once the priors have moved the
        scene, and is then refined by its reprojection errors. The reprojection
        errors of the check points' observations in ``residuals`` are replaced by
        those after the triangulation.

        Returns
        -------
        tuple[Reconstruction, BoolArray]
            The scene with the triangulated check points, and whether each check
            point passes ``check_point_parameters``, (G_c,).
        """
        parameters = self.check_point_parameters
        check_points = control_points.point_indices[control_points.is_excluded]
        count = len(check_points)
        rows = np.flatnonzero(is_excluded)
        subset = Observations(
            image_indices=observations.image_indices[rows],
            point_indices=observations.point_indices[rows],
            pixels=observations.pixels[rows],
            covariances=observations.covariances[rows],
        )
        key_of_point = np.full(reconstruction.point_count, -1, dtype=np.int64)
        key_of_point[check_points] = np.arange(count)
        keys = key_of_point[subset.point_indices]
        origin = self._world_origin(reconstruction, None)
        state = BundleState.from_reconstruction(reconstruction, origin=origin)
        rays = ObservationWorldRays.unproject(
            state, subset.image_indices, subset.pixels
        )
        seeds, is_seeded = rays.midpoints(keys, count)
        points = np.array(reconstruction.points)
        points[check_points[is_seeded]] = seeds[is_seeded] + origin
        seeded = Reconstruction(
            intrinsics=reconstruction.intrinsics,
            extrinsics=reconstruction.extrinsics,
            intrinsic_indices=reconstruction.intrinsic_indices,
            points=points,
        )
        free_points = np.zeros(reconstruction.point_count, dtype=np.bool_)
        free_points[check_points] = True
        mask = ParameterMask(
            rotations=np.zeros(reconstruction.image_count, dtype=np.bool_),
            centers=np.zeros((reconstruction.image_count, 3), dtype=np.bool_),
            intrinsics=[
                np.zeros(len(intrinsic.camera_model.parameter_names()), dtype=np.bool_)
                for intrinsic in reconstruction.intrinsics
            ],
            points=free_points,
        )
        result = self.adjust(seeded, subset, mask)
        residuals[rows] = result.residuals
        used = np.flatnonzero(result.is_used)
        view_counts = np.bincount(keys[used], minlength=count)
        errors = np.linalg.norm(
            apply(subset.whitening_matrices[used], result.residuals[used]), axis=1
        )
        largest_errors = np.zeros(count, dtype=np.float64)
        np.maximum.at(largest_errors, keys[used], errors)
        refined = result.reconstruction
        angles = ObservationWorldRays.largest_angles(
            refined.points[check_points] - origin,
            state.centers[subset.image_indices[used]],
            keys[used],
            count,
        )
        is_determined = (
            (view_counts >= parameters.min_view_count)
            & (angles >= parameters.min_triangulation_angle)
            & (largest_errors <= parameters.max_reprojection_error)
        )
        return refined, is_determined

    @staticmethod
    def _control_point_residuals[S: SingleRotation](
        reconstruction: Reconstruction[S],
        control_points: ControlPoints,
        is_check_point_determined: BoolArray,
    ) -> PriorResiduals:
        """Return the residuals of all control points, NaN for undetermined check points."""
        measurements = control_points.measurements
        differences = (
            reconstruction.points[control_points.point_indices] - measurements.positions
        )
        undetermined = np.flatnonzero(control_points.is_excluded)[
            ~is_check_point_determined
        ]
        differences[undetermined] = np.nan
        return PriorResiduals(
            differences=differences,
            whitened=apply(measurements.whitening_matrices, differences),
        )

    def _schur_solver(self, size: int) -> SchurSolver:
        match self.linear_solver:
            case LinearSolver.DENSE_SCHUR:
                return DenseSchurSolver.create(size)
            case LinearSolver.ITERATIVE_SCHUR:
                return IterativeSchurSolver(
                    preconditioner=self.preconditioner,
                    forcing_tolerance=self.forcing_tolerance,
                    max_iterations=self.max_linear_iterations,
                )

    @staticmethod
    def _residuals(
        context: ProblemContext, state: BundleState, problem: ActiveProblem
    ) -> FloatArray:
        """
        Return the reprojection errors of all observations, NaN where invalid.

        The active observations reuse their last evaluation; only the others are
        projected.
        """
        residuals = np.full((context.observations.count, 2), np.nan)
        residuals[problem.structure.rows] = problem.evaluation.differences
        inactive = np.flatnonzero(~problem.is_active)
        evaluation = context.evaluate(state, inactive)
        residuals[inactive[evaluation.is_valid]] = evaluation.differences[
            evaluation.is_valid
        ]
        return residuals

    @staticmethod
    def _mask[S: SingleRotation](
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None,
        priors: Priors | None,
    ) -> ParameterMask:
        observations.validate_for(reconstruction)
        if priors is not None:
            priors.validate_for(reconstruction)
        if mask is None:
            return ParameterMask.create(reconstruction)
        mask.validate_for(reconstruction)
        return mask
