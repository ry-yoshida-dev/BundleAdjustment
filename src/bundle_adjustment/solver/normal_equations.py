from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from .batched import apply, transposed
from .block_group import BlockGroup
from .linearization import Linearization
from .parameter_layout import ParameterLayout
from .point_prior_equations import PointPriorEquations
from .prior_row_equations import PriorRowEquations
from .problem_structure import ProblemStructure

_MIN_DIAGONAL = 1e-6
_MAX_DIAGONAL = 1e32


@dataclass(frozen=True)
class NormalEquations:
    """
    Gauss-Newton normal equations of a linearization, in block form.

    With the camera matrix U, the point matrices V_j, and the couplings W, the
    normal matrix is ``[[U, W], [Wᵀ, V]]``. U is kept as the nonzero blocks of the
    observations and the blocks of the prior rows, such as camera center priors, V as one 3 × 3 block
    per eliminated point, including its weighted control point, and W as the couplings F of the items, one per point and
    camera parameter block, so that every product later costs work proportional
    to the observations and priors. The gradient and the diagonal of U include
    the priors.

    Parameters
    ----------
    structure : ProblemStructure
        Rows and blocks.
    layout : ParameterLayout
        Blocks of the camera parameters.
    linearization : Linearization
        Jacobians and residuals of the rows.
    normal_blocks : tuple[FloatArray, ...]
        Nonzero blocks of U of each block pair, with shape (B_U, w_g, w_h).
    camera_gradient : FloatArray
        Negative gradient ``−Σ J̃ᵀ ẽ`` of the camera parameters, (system size,).
    camera_diagonal : FloatArray
        Diagonal of U, with shape (system size,).
    point_matrices : FloatArray
        V_j of the eliminated points, with shape (P_e, 3, 3).
    point_gradients : FloatArray
        Negative gradients of the eliminated points, with shape (P_e, 3).
    couplings : tuple[FloatArray, ...]
        Coupling F of each item of each block group, with shape (I_g, w_g, 3).
    prior_rows : tuple[PriorRowEquations, ...]
        Blocks of U, gradient, and linear model of the priors on camera
        parameters, one per kind of prior.
    point_priors : PointPriorEquations
        Linear model of the weighted control points, whose blocks and gradients
        are part of V and the point gradients.
    """

    structure: ProblemStructure
    layout: ParameterLayout
    linearization: Linearization
    normal_blocks: tuple[FloatArray, ...]
    camera_gradient: FloatArray
    camera_diagonal: FloatArray
    point_matrices: FloatArray
    point_gradients: FloatArray
    couplings: tuple[FloatArray, ...]
    prior_rows: tuple[PriorRowEquations, ...]
    point_priors: PointPriorEquations

    @classmethod
    def build(
        cls,
        linearization: Linearization,
        structure: ProblemStructure,
        layout: ParameterLayout,
        prior_rows: tuple[PriorRowEquations, ...],
        point_priors: PointPriorEquations,
    ) -> NormalEquations:
        """Accumulate the normal equations of ``linearization`` and the priors."""
        residuals = linearization.residuals
        point_jacobians = linearization.point_jacobians
        eliminated = structure.eliminated_count
        camera_gradient = np.zeros(layout.system_size, dtype=np.float64)
        couplings: list[FloatArray] = []
        for group, jacobians in zip(
            structure.groups, linearization.camera_jacobians, strict=True
        ):
            rows = group.slot_rows
            transposed_jacobians = transposed(jacobians)
            gradients = group.slot_block_sum.apply(
                -apply(transposed_jacobians, residuals[rows])
            )
            camera_gradient[group.positions] = gradients
            slots = group.eliminated_slots
            slot_couplings = transposed_jacobians[slots] @ point_jacobians[rows[slots]]
            couplings.append(
                slot_couplings
                if group.is_item_per_slot
                else group.slot_item_sum.apply(slot_couplings)
            )
        normal_blocks: list[FloatArray] = []
        camera_diagonal = np.zeros(layout.system_size, dtype=np.float64)
        for pair in structure.pairs:
            first = structure.groups[pair.first_group]
            second = structure.groups[pair.second_group]
            blocks = np.zeros(
                (pair.normal.key_count, first.width, second.width), dtype=np.float64
            )
            pair.normal.accumulate(
                blocks,
                transposed(linearization.camera_jacobians[pair.first_group]),
                transposed(linearization.camera_jacobians[pair.second_group]),
                1.0,
            )
            if pair.is_diagonal:
                camera_diagonal[first.positions[pair.normal_first_blocks]] = (
                    np.diagonal(blocks, axis1=1, axis2=2)
                )
            normal_blocks.append(blocks)
        for prior in prior_rows:
            prior.accumulate_gradient(camera_gradient)
            prior.accumulate_diagonal(camera_diagonal)
        transposed_points = transposed(point_jacobians)
        point_matrices = structure.point_sum.apply(transposed_points @ point_jacobians)
        point_gradients = structure.point_sum.apply(
            -apply(transposed_points, residuals[:eliminated])
        )
        point_priors.accumulate(point_matrices, point_gradients)
        return cls(
            structure=structure,
            layout=layout,
            linearization=linearization,
            normal_blocks=tuple(normal_blocks),
            camera_gradient=camera_gradient,
            camera_diagonal=camera_diagonal,
            point_matrices=point_matrices,
            point_gradients=point_gradients,
            couplings=tuple(couplings),
            prior_rows=prior_rows,
            point_priors=point_priors,
        )

    def gradient_max_norm(self) -> float:
        """Return the largest magnitude of the gradient of the free parameters."""
        values = np.concatenate(
            [self.camera_gradient, self.point_gradients.ravel(), np.zeros(1)]
        )
        return float(np.linalg.norm(values, ord=np.inf))

    def diagonal_addition(self, damping: float) -> FloatArray:
        """
        Return what the damping adds to the diagonal of U, with shape (system size,).

        Each diagonal entry d grows by ``damping · d``, with d clamped to
        [1e-6, 1e32] as in Ceres so that unobserved parameters stay solvable.
        Pinned entries get one, which makes their step exactly zero.
        """
        return np.where(
            self.layout.is_pinned,
            1.0,
            damping * np.clip(self.camera_diagonal, _MIN_DIAGONAL, _MAX_DIAGONAL),
        )

    def point_diagonal_addition(self, damping: float) -> FloatArray:
        """Return what the damping adds to the diagonals of V, with shape (P_e, 3)."""
        return damping * np.clip(
            np.diagonal(self.point_matrices, axis1=1, axis2=2),
            _MIN_DIAGONAL,
            _MAX_DIAGONAL,
        )

    def prior_model_decrease(
        self, camera_step: FloatArray, point_steps: FloatArray
    ) -> float:
        """
        Return the priors' decrease of the undamped linear model.

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        point_steps : FloatArray
            Steps of the eliminated points, with shape (P_e, 3).
        """
        return sum(
            (prior.model_decrease(camera_step) for prior in self.prior_rows),
            self.point_priors.model_decrease(point_steps),
        )

    def model_decreases(
        self, camera_step: FloatArray, point_steps: FloatArray
    ) -> FloatArray:
        """
        Return each row's decrease of the undamped linear model, with shape (V,).

        The decrease ``−ẽᵀ J̃h − |J̃h|² / 2`` of each row is exact for inexact steps,
        and summing it over any rows gives the decrease predicted for them.

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        point_steps : FloatArray
            Steps of the eliminated points, with shape (P_e, 3).
        """
        structure = self.structure
        products = np.zeros((structure.row_count, 2), dtype=np.float64)
        for group, jacobians in zip(
            structure.groups, self.linearization.camera_jacobians, strict=True
        ):
            products[group.slot_rows] += apply(
                jacobians, self.block_values(camera_step, group)[group.slot_blocks]
            )
        products[: structure.eliminated_count] += apply(
            self.linearization.point_jacobians, point_steps[structure.row_points]
        )
        residuals = self.linearization.residuals
        return -np.sum(residuals * products, axis=1) - 0.5 * np.sum(
            products * products, axis=1
        )

    @staticmethod
    def block_values(vector: FloatArray, group: BlockGroup) -> FloatArray:
        """Return the entries of a system vector per block of a group, (n, w)."""
        return vector[group.positions]
