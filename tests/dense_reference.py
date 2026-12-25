"""Dense references of the normal equations, built entry by entry from the rows and priors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from rotation import SingleRotation

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    CameraOrientationPriors,
    ControlPoints,
    Observations,
    ParameterMask,
    Reconstruction,
    ScaleBars,
)
from bundle_adjustment.solver import (
    POSE_PARAMETER_COUNT,
    ActiveProblem,
    BundleState,
    CameraPriorTerms,
    OrientationPriorTerms,
    ParameterLayout,
    PointPriorTerms,
    PriorRowEquations,
    ProblemContext,
    ScaleBarTerms,
)
from bundle_adjustment.solver.batched import integers, last_axis_length


@dataclass(frozen=True)
class DenseProblem:
    """The active problem of a scene and its Jacobian as one dense matrix."""

    context: ProblemContext
    state: BundleState
    problem: ActiveProblem
    jacobian: FloatArray
    residuals: FloatArray
    system_size: int
    is_pinned: BoolArray

    @property
    def normal_matrix(self) -> FloatArray:
        """Return J̃ᵀ J̃."""
        return self.jacobian.T @ self.jacobian

    @property
    def gradient(self) -> FloatArray:
        """Return the negative gradient −J̃ᵀ ẽ."""
        return -self.jacobian.T @ self.residuals

    def cost(self, camera_step: FloatArray, point_steps: FloatArray) -> float:
        """
        Return the robust cost of the active observations and priors after a step.

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        point_steps : FloatArray
            Steps of the eliminated points, with shape (3 · P_e,).
        """
        structure = self.problem.structure
        full_steps = np.zeros_like(self.state.points)
        full_steps[structure.points] = point_steps.reshape(-1, 3)
        stepped = self.state.stepped(self.context.layout, camera_step, full_steps)
        assert stepped is not None
        observation_cost = self.context.evaluate(stepped, structure.rows).cost()
        return observation_cost + self.context.evaluate_priors(stepped).cost()

    def damped_matrix(self, damping: float) -> FloatArray:
        """Return J̃ᵀ J̃ with the damping of the solver and unit pinned diagonals."""
        matrix = self.normal_matrix
        size = self.system_size
        diagonal = np.diagonal(matrix).copy()
        addition = damping * np.clip(diagonal, 1e-6, 1e32)
        addition[:size][self.is_pinned] = 1.0
        matrix[np.diag_indices_from(matrix)] += addition
        return matrix

    def schur_complement(self, damping: float) -> tuple[FloatArray, FloatArray]:
        """Return S and its right side by dense elimination of the points."""
        matrix = self.damped_matrix(damping)
        gradient = self.gradient
        size = self.system_size
        couplings = matrix[:size, size:]
        points = matrix[size:, size:]
        complement = matrix[:size, :size] - couplings @ np.linalg.solve(
            points, couplings.T
        )
        right_side = gradient[:size] - couplings @ np.linalg.solve(
            points, gradient[size:]
        )
        return complement, right_side


def dense_problem[S: SingleRotation](
    adjuster: BundleAdjuster,
    reconstruction: Reconstruction[S],
    observations: Observations,
    mask: ParameterMask,
    camera_center_priors: CameraCenterPriors | None = None,
    control_points: ControlPoints | None = None,
    orientation_priors: CameraOrientationPriors | None = None,
    scale_bars: ScaleBars | None = None,
) -> DenseProblem:
    """
    Return J̃ with columns the reduced camera system, then 3 per eliminated point.

    Each row's blocks are scattered into place, so the matrix is an independent
    reference for every product the solver forms blockwise. The rows of the
    priors on camera parameters and system points follow those of the
    observations, then those of the weighted control points on eliminated
    points.
    """
    is_lever_arm_free = (
        None
        if camera_center_priors is None
        else camera_center_priors.is_each_lever_arm_estimated
    )
    layout = ParameterLayout.from_mask(
        mask,
        is_lever_arm_free,
        0 if camera_center_priors is None else camera_center_priors.bias_count,
        None if scale_bars is None else scale_bars.endpoint_indices,
    )
    context = ProblemContext(
        observations=observations,
        whitening=observations.whitening_matrices,
        layout=layout,
        loss=adjuster.loss,
        derivative_method=adjuster.derivative_method,
        relative_step=adjuster.relative_step,
        chunk_entries=adjuster.chunk_entries,
        is_reduced_system_formed=True,
        camera_priors=CameraPriorTerms.create(camera_center_priors),
        point_priors=PointPriorTerms.create(control_points),
        orientation_priors=OrientationPriorTerms.create(orientation_priors),
        scale_bars=ScaleBarTerms.create(scale_bars),
    )
    state = BundleState.from_reconstruction(
        reconstruction,
        None if camera_center_priors is None else camera_center_priors.lever_arms,
        None if camera_center_priors is None else camera_center_priors.flight_biases,
    )
    rows = np.arange(observations.count)
    start = context.evaluate(state, rows)
    problem = ActiveProblem.create(context, state, start.is_valid, start, rows)
    structure = problem.structure
    linearization = problem.equations.linearization
    size = layout.system_size
    jacobian = np.zeros((2 * structure.row_count, size + 3 * structure.point_count))
    for group, jacobians in zip(
        structure.groups, linearization.camera_jacobians, strict=True
    ):
        positions = group.positions[group.slot_blocks]
        for slot, row in enumerate(integers(group.slot_rows)):
            jacobian[2 * row : 2 * row + 2, positions[slot]] = jacobians[slot]
    for row, point in enumerate(integers(structure.row_points)):
        columns = size + 3 * point + np.arange(3)
        jacobian[2 * row : 2 * row + 2, columns] = linearization.point_jacobians[row]
    prior_jacobians = [
        _prior_jacobian(rows, jacobian.shape[1], layout)
        for rows in problem.equations.prior_rows
    ]
    point_priors = problem.equations.point_priors
    point_jacobian = np.zeros((3 * len(point_priors.points), jacobian.shape[1]))
    for row, point in enumerate(integers(point_priors.points)):
        columns = size + 3 * point + np.arange(3)
        point_jacobian[3 * row : 3 * row + 3, columns] = point_priors.jacobians[row]
    return DenseProblem(
        context=context,
        state=state,
        problem=problem,
        jacobian=np.concatenate([jacobian, *prior_jacobians, point_jacobian]),
        residuals=np.concatenate(
            [
                linearization.residuals.ravel(),
                *(rows.residuals.ravel() for rows in problem.equations.prior_rows),
                point_priors.residuals.ravel(),
            ]
        ),
        system_size=size,
        is_pinned=layout.is_pinned,
    )


def _prior_jacobian(
    rows: PriorRowEquations, column_count: int, layout: ParameterLayout
) -> FloatArray:
    """Return the dense Jacobian of prior rows on camera parameters, (K · d, columns)."""
    count = len(rows.residuals)
    dimension = last_axis_length(rows.residuals)
    jacobian = np.zeros((count, dimension, column_count))
    for index, (row, block) in enumerate(
        zip(integers(rows.pose_rows), integers(rows.pose_blocks), strict=True)
    ):
        columns = POSE_PARAMETER_COUNT * block + np.arange(POSE_PARAMETER_COUNT)
        jacobian[row][:, columns] += rows.pose_jacobians[index]
    for index, (row, block) in enumerate(
        zip(integers(rows.auxiliary_rows), integers(rows.auxiliary_blocks), strict=True)
    ):
        positions = layout.auxiliary_positions[block : block + 1].ravel()
        jacobian[row][:, positions] += rows.auxiliary_jacobians[index]
    return jacobian.reshape(count * dimension, column_count)
