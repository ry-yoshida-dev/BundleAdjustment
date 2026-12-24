from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from rotation import SingleRotation

from .adjustment_result import AdjustmentResult
from .observations import Observations
from .parameter_mask import ParameterMask
from .reconstruction import Reconstruction
from .reconstruction_covariance import ReconstructionCovariance
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss
from .solver import BundleState, Linearization, NormalEquations, ParameterLayout
from .termination_reason import TerminationReason

_DEFAULT_LOSS = TrivialLoss()
_MIN_DAMPING = 1e-12
_MAX_DAMPING = 1e16


@dataclass(frozen=True)
class BundleAdjuster:
    """
    Levenberg-Marquardt refinement of cameras and points by reprojection errors.

    It minimizes ``0.5 * Σ ρ(rᵀ Σ⁻¹ r)`` over the free parameters, where r is the
    reprojection error of an observation and Σ its pixel covariance. Every step
    solves the normal equations with the points eliminated, a dense system in the
    free camera parameters, so the cost grows with the cube of their number.
    Derivatives come from ``CameraModel.jacobians``, so every camera model works.

    Parameters
    ----------
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ applied to each squared whitened error.
    max_iterations : int, default 100
        Most iterations, counting rejected steps.
    function_tolerance : float, default 1e-10
        Stop when an accepted step reduces the cost by at most this fraction.
    parameter_tolerance : float, default 1e-12
        Stop when the step is at most this fraction of the parameter norm.
    gradient_tolerance : float, default 1e-12
        Stop when no gradient component exceeds this.
    initial_damping : float, default 1e-4
        Starting damping, relative to the diagonal of the normal matrix.
    relative_step : float, default 1e-6
        Relative step of the numerical derivatives of camera models.
    chunk_entries : int, default 4_000_000
        Most matrix entries built at once, which bounds the memory.

    Raises
    ------
    ValueError
        If a count is not positive or a tolerance or step is negative or not finite.
    """

    loss: RobustLoss = _DEFAULT_LOSS
    max_iterations: int = 100
    function_tolerance: float = 1e-10
    parameter_tolerance: float = 1e-12
    gradient_tolerance: float = 1e-12
    initial_damping: float = 1e-4
    relative_step: float = 1e-6
    chunk_entries: int = 4_000_000

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, count in (
            ("max iterations", self.max_iterations),
            ("chunk entries", self.chunk_entries),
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
        ):
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )

    def adjust[S: SingleRotation](
        self,
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None = None,
    ) -> AdjustmentResult[S]:
        """
        Refine ``reconstruction`` to fit ``observations``.

        Observations that do not project validly at the start are left out, and a
        step that would make a used observation invalid, such as by moving a point
        behind a camera, is rejected.

        Parameters
        ----------
        reconstruction : Reconstruction
            Initial scene.
        observations : Observations
            Observed pixels of points in images.
        mask : ParameterMask or None, default None
            Free parameters; ``None`` frees every parameter.

        Raises
        ------
        ValueError
            If the observations or the mask do not match the reconstruction.
        """
        mask = self._mask(reconstruction, observations, mask)
        layout = ParameterLayout.from_mask(mask)
        whitening = observations.whitening_matrices
        state = BundleState.from_reconstruction(reconstruction)
        every_observation = np.ones(observations.count, dtype=np.bool_)
        _, active = state.cost(observations, whitening, self.loss, every_observation)
        cost, _ = state.cost(observations, whitening, self.loss, active)
        initial_cost = cost
        damping = self.initial_damping
        growth = 2.0
        reason = TerminationReason.MAX_ITERATIONS
        equations = self._equations(state, observations, whitening, layout, active)
        iteration = 0
        while iteration < self.max_iterations:
            if equations.gradient_norm() <= self.gradient_tolerance:
                reason = TerminationReason.GRADIENT_TOLERANCE
                break
            iteration += 1
            step = equations.solve(damping)
            candidate = None
            predicted = 0.0
            if step is not None:
                camera_step, point_step, predicted = step
                step_norm = math.hypot(
                    float(np.linalg.norm(camera_step)),
                    float(np.linalg.norm(point_step)),
                )
                if step_norm <= self.parameter_tolerance * (
                    state.parameter_norm() + self.parameter_tolerance
                ):
                    reason = TerminationReason.PARAMETER_TOLERANCE
                    break
                candidate = state.stepped(layout, camera_step, point_step)
            if candidate is not None:
                candidate_cost, is_valid = candidate.cost(
                    observations, whitening, self.loss, active
                )
                if not np.any(active & ~is_valid) and candidate_cost < cost:
                    decrease = (cost - candidate_cost) / max(cost, np.finfo(float).tiny)
                    gain = (cost - candidate_cost) / max(
                        predicted, np.finfo(float).tiny
                    )
                    state = candidate
                    cost = candidate_cost
                    damping = max(
                        damping * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3),
                        _MIN_DAMPING,
                    )
                    growth = 2.0
                    if decrease <= self.function_tolerance:
                        reason = TerminationReason.FUNCTION_TOLERANCE
                        break
                    equations = self._equations(
                        state, observations, whitening, layout, active
                    )
                    continue
            damping *= growth
            growth *= 2.0
            if damping > _MAX_DAMPING:
                reason = TerminationReason.NO_PROGRESS
                break
        pixels, is_valid = state.project(observations)
        residuals = np.where(
            is_valid[:, np.newaxis], pixels - observations.pixels, np.nan
        )
        return AdjustmentResult(
            reconstruction=state.to_reconstruction(reconstruction),
            initial_cost=initial_cost,
            final_cost=cost,
            iteration_count=iteration,
            termination_reason=reason,
            is_used=active,
            residuals=residuals,
        )

    def covariances[S: SingleRotation](
        self,
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None = None,
        use_variance_factor: bool = False,
    ) -> ReconstructionCovariance:
        """
        Propagate the pixel covariances into the parameters of ``reconstruction``.

        The covariance of the free parameters is the inverse of the normal matrix
        of the whitened, robustly weighted observations, linearized at
        ``reconstruction``, which is usually the result of ``adjust``. Fix the gauge
        in ``mask`` for unique covariances (see ``ParameterMask.fixing_gauge``);
        otherwise a pseudo-inverse picks one of the equivalent solutions.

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
            ``2 · cost / (2 · O − U)`` for O used observations and U free
            parameters, which corrects pixel covariances known only up to scale.

        Raises
        ------
        ValueError
            If the observations or the mask do not match the reconstruction, or the
            variance factor is requested without redundant observations.
        """
        mask = self._mask(reconstruction, observations, mask)
        layout = ParameterLayout.from_mask(mask)
        whitening = observations.whitening_matrices
        state = BundleState.from_reconstruction(reconstruction)
        every_observation = np.ones(observations.count, dtype=np.bool_)
        _, active = state.cost(observations, whitening, self.loss, every_observation)
        equations = self._equations(state, observations, whitening, layout, active)
        camera_covariance, point_covariances = equations.covariances(layout.free_points)
        factor = 1.0
        if use_variance_factor:
            cost, _ = state.cost(observations, whitening, self.loss, active)
            unknowns = layout.camera_parameter_count + 3 * int(
                np.count_nonzero(layout.free_points)
            )
            redundancy = 2 * int(np.count_nonzero(active)) - unknowns
            if redundancy <= 0:
                raise ValueError(
                    "Invalid variance factor: the observations have no redundancy."
                )
            factor = 2.0 * cost / redundancy
        count = layout.camera_parameter_count
        padded = np.zeros((count + 1, count + 1), dtype=np.float64)
        padded[:count, :count] = camera_covariance * factor
        poses = padded[
            layout.pose_columns[:, :, np.newaxis], layout.pose_columns[:, np.newaxis, :]
        ]
        intrinsics: list[FloatArray] = []
        for index, intrinsic in enumerate(mask.intrinsics):
            columns = layout.intrinsic_columns[index, : len(intrinsic)]
            intrinsics.append(padded[np.ix_(columns, columns)])
        return ReconstructionCovariance(
            poses=poses,
            camera_centers=np.array(poses[:, 3:, 3:]),
            intrinsics=intrinsics,
            points=point_covariances * factor,
            camera_parameters=camera_covariance * factor,
            variance_factor=factor,
        )

    def _equations(
        self,
        state: BundleState,
        observations: Observations,
        whitening: FloatArray,
        layout: ParameterLayout,
        active: BoolArray,
    ) -> NormalEquations:
        linearization = Linearization.compute(
            state,
            observations,
            whitening,
            layout,
            self.loss,
            active,
            self.relative_step,
        )
        return NormalEquations.build(
            linearization,
            layout.camera_parameter_count,
            len(state.points),
            self.chunk_entries,
        )

    @staticmethod
    def _mask[S: SingleRotation](
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask | None,
    ) -> ParameterMask:
        observations.validate_for(reconstruction)
        if mask is None:
            return ParameterMask.create(reconstruction)
        mask.validate_for(reconstruction)
        return mask
