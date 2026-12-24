"""Dense references of the normal equations, built entry by entry from the rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from rotation import SingleRotation

from bundle_adjustment import (
    BundleAdjuster,
    Observations,
    ParameterMask,
    Reconstruction,
)
from bundle_adjustment.solver import (
    ActiveProblem,
    BundleState,
    ParameterLayout,
    ProblemContext,
)
from bundle_adjustment.solver.batched import integers


@dataclass(frozen=True)
class DenseProblem:
    """The active problem of a scene and its Jacobian as one dense matrix."""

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
) -> DenseProblem:
    """
    Return J̃ with columns the reduced camera system, then 3 per eliminated point.

    Each row's blocks are scattered into place, so the matrix is an independent
    reference for every product the solver forms blockwise.
    """
    layout = ParameterLayout.from_mask(mask)
    context = ProblemContext(
        observations=observations,
        whitening=observations.whitening_matrices,
        layout=layout,
        loss=adjuster.loss,
        derivative_method=adjuster.derivative_method,
        relative_step=adjuster.relative_step,
        chunk_entries=adjuster.chunk_entries,
        is_reduced_system_formed=True,
    )
    state = BundleState.from_reconstruction(reconstruction)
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
    return DenseProblem(
        problem=problem,
        jacobian=jacobian,
        residuals=linearization.residuals.ravel(),
        system_size=size,
        is_pinned=layout.is_pinned,
    )
