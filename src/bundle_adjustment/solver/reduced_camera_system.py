from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from .batched import apply, transposed
from .normal_equations import NormalEquations
from .parameter_layout import POSE_PARAMETER_COUNT


@dataclass(frozen=True)
class ReducedCameraSystem:
    """
    The reduced camera system after eliminating the points from damped normal equations.

    With the damped camera matrix ``U + D``, the damped point blocks ``V + D_p``,
    and the couplings W, the Schur complement is
    ``S = U + D − W (V + D_p)⁻¹ Wᵀ``, its right side
    ``r = g_c − W (V + D_p)⁻¹ g_p``, and each point's step follows from the camera
    step by back-substitution. S is applied implicitly, formed blockwise as a
    dense matrix, or reduced to its diagonal blocks, each at a cost proportional
    to the observations, and to the covisible block pairs when formed.

    Parameters
    ----------
    equations : NormalEquations
        Undamped normal equations.
    inverse_points : FloatArray
        ``(V + D_p)⁻¹`` of the eliminated points, with shape (P_e, 3, 3).
    scaled_couplings : tuple[FloatArray, ...]
        ``F (V + D_p)⁻¹`` of each item of each block group, (I_g, w_g, 3).
    diagonal_addition : FloatArray
        Diagonal of D, with shape (system size,).
    """

    equations: NormalEquations
    inverse_points: FloatArray
    scaled_couplings: tuple[FloatArray, ...]
    diagonal_addition: FloatArray

    @classmethod
    def damped(cls, equations: NormalEquations, damping: float) -> ReducedCameraSystem:
        """Eliminate the points from the equations damped by ``damping``."""
        matrices = np.array(equations.point_matrices)
        diagonal = np.arange(3)
        matrices[:, diagonal, diagonal] += equations.point_diagonal_addition(damping)
        return cls.with_inverse(
            equations,
            np.linalg.inv(matrices),
            equations.diagonal_addition(damping),
        )

    @classmethod
    def with_inverse(
        cls,
        equations: NormalEquations,
        inverse_points: FloatArray,
        diagonal_addition: FloatArray,
    ) -> ReducedCameraSystem:
        """
        Eliminate the points with given inverses of their blocks.

        Parameters
        ----------
        equations : NormalEquations
            Normal equations.
        inverse_points : FloatArray
            Inverse, or pseudo-inverse, of each point block, (P_e, 3, 3).
        diagonal_addition : FloatArray
            Diagonal added to U, with shape (system size,).
        """
        scaled = tuple(
            couplings @ inverse_points[group.item_points]
            for group, couplings in zip(
                equations.structure.groups, equations.couplings, strict=True
            )
        )
        return cls(
            equations=equations,
            inverse_points=inverse_points,
            scaled_couplings=scaled,
            diagonal_addition=diagonal_addition,
        )

    @property
    def size(self) -> int:
        """Return the size of the reduced camera system."""
        return len(self.diagonal_addition)

    def reduced_gradient(self) -> FloatArray:
        """Return the right side ``r = g_c − W (V + D_p)⁻¹ g_p``, (system size,)."""
        equations = self.equations
        return equations.camera_gradient - self.camera_transfer(
            equations.point_gradients
        )

    def camera_transfer(self, point_values: FloatArray) -> FloatArray:
        """
        Return ``W (V + D_p)⁻¹ y`` for a vector y of the points, (system size,).

        Parameters
        ----------
        point_values : FloatArray
            y with shape (P_e, 3).
        """
        equations = self.equations
        result = np.zeros(self.size, dtype=np.float64)
        for group, scaled in zip(
            equations.structure.groups, self.scaled_couplings, strict=True
        ):
            transfer = apply(scaled, point_values[group.item_points])
            result[group.positions] = group.item_block_sum.apply(transfer)
        return result

    def point_steps(self, camera_step: FloatArray) -> FloatArray:
        """
        Back-substitute ``Δp_j = (V_j + D_j)⁻¹ (g_j − W_jᵀ Δc)``, with shape (P_e, 3).

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        """
        equations = self.equations
        return apply(
            self.inverse_points,
            equations.point_gradients - self.point_transfer(camera_step),
        )

    def multiply(self, vector: FloatArray) -> FloatArray:
        """
        Return ``S x`` without forming S, with shape (system size,).

        Parameters
        ----------
        vector : FloatArray
            x with shape (system size,).
        """
        equations = self.equations
        structure = equations.structure
        groups = structure.groups
        product = self.diagonal_addition * vector
        for pair, blocks in zip(structure.pairs, equations.normal_blocks, strict=True):
            first = groups[pair.first_group]
            second = groups[pair.second_group]
            first_values = equations.block_values(vector, first)
            second_values = equations.block_values(vector, second)
            product[first.positions] += pair.normal_first_sum.apply(
                apply(blocks, second_values[pair.normal_second_blocks])
            )
            if not pair.is_diagonal:
                product[second.positions] += pair.normal_second_sum.apply(
                    apply(transposed(blocks), first_values[pair.normal_first_blocks])
                )
        for prior in equations.prior_rows:
            prior.accumulate_product(vector, product)
        transfers = apply(self.inverse_points, self.point_transfer(vector))
        for group, couplings in zip(groups, equations.couplings, strict=True):
            product[group.positions] -= group.item_block_sum.apply(
                apply(couplings, transfers[group.item_points])
            )
        return product

    def diagonal_blocks(self, is_schur_complement: bool) -> tuple[FloatArray, ...]:
        """
        Return the diagonal blocks of each block group, with shape (n_g, w_g, w_g).

        Parameters
        ----------
        is_schur_complement : bool
            Whether to return the blocks of S rather than of ``U + D``.
        """
        equations = self.equations
        structure = equations.structure
        diagonal_pairs = {
            pair.first_group: (pair, blocks)
            for pair, blocks in zip(
                structure.pairs, equations.normal_blocks, strict=True
            )
            if pair.is_diagonal
        }
        result: list[FloatArray] = []
        for index, group in enumerate(structure.groups):
            pair, normal = diagonal_pairs[index]
            blocks = np.zeros(
                (group.block_count, group.width, group.width), dtype=np.float64
            )
            blocks[pair.normal_first_blocks] = normal
            diagonal = np.arange(group.width)
            blocks[:, diagonal, diagonal] += self.diagonal_addition[group.positions]
            if is_schur_complement:
                blocks -= group.item_block_sum.apply(
                    self.scaled_couplings[index]
                    @ transposed(equations.couplings[index])
                )
            result.append(blocks)
        for prior in equations.prior_rows:
            prior.accumulate_diagonal_blocks(result)
        return tuple(result)

    def write_upper(self, matrix: FloatArray) -> None:
        """
        Write S into the upper triangle of a C-ordered square matrix.

        Entries below the diagonal blocks are left as zero or as they were, so
        the matrix is ready for a Cholesky factorization that reads the upper
        triangle of a C-ordered array, the lower one of its Fortran transpose.

        Parameters
        ----------
        matrix : FloatArray
            Matrix with shape (system size, system size), overwritten.
        """
        equations = self.equations
        structure = equations.structure
        groups = structure.groups
        matrix.fill(0.0)
        pose_count = len(groups[0].offsets)
        pose_size = POSE_PARAMETER_COUNT * pose_count
        for pair, normal in zip(structure.pairs, equations.normal_blocks, strict=True):
            first = groups[pair.first_group]
            second = groups[pair.second_group]
            blocks = np.zeros(
                (len(pair.first_blocks), first.width, second.width), dtype=np.float64
            )
            blocks[pair.normal_in_reduced] = normal
            pair.reduction.accumulate(
                blocks,
                self.scaled_couplings[pair.first_group],
                equations.couplings[pair.second_group],
                -1.0,
            )
            if pair.first_group == 0 and pair.second_group == 0:
                poses = matrix[:pose_size, :pose_size].reshape(
                    pose_count, POSE_PARAMETER_COUNT, pose_count, POSE_PARAMETER_COUNT
                )
                poses[pair.first_blocks, :, pair.second_blocks, :] = blocks
                continue
            rows = first.positions[pair.first_blocks][:, :, np.newaxis]
            columns = second.positions[pair.second_blocks][:, np.newaxis, :]
            matrix[rows, columns] = blocks
        for prior in equations.prior_rows:
            prior.accumulate_upper(matrix)
        matrix.reshape(-1)[:: self.size + 1] += self.diagonal_addition

    def point_transfer(self, vector: FloatArray) -> FloatArray:
        """
        Return ``W_jᵀ x`` of each eliminated point, with shape (P_e, 3).

        Parameters
        ----------
        vector : FloatArray
            x with shape (system size,).
        """
        equations = self.equations
        structure = equations.structure
        result = np.zeros((structure.point_count, 3), dtype=np.float64)
        for group, couplings in zip(structure.groups, equations.couplings, strict=True):
            values = equations.block_values(vector, group)[group.item_blocks]
            result += group.item_point_sum.apply(apply(transposed(couplings), values))
        return result
