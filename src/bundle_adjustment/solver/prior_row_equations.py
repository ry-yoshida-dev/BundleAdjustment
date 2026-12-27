from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray

from .batched import apply, transposed
from .keyed_sum import KeyedSum
from .parameter_layout import AUXILIARY_BLOCK_WIDTH, POSE_PARAMETER_COUNT


@dataclass(frozen=True)
class PriorRowEquations:
    """
    What prior rows of one residual dimension add to the reduced camera system.

    Each row of d residuals depends on at most one pose block and on any
    auxiliary blocks, such as lever arms, but on no eliminated point. It adds to
    the diagonal pose blocks, the couplings between its pose block and its
    auxiliary blocks, and the blocks between its auxiliary blocks, but nothing
    to the point blocks or the couplings W: the points are eliminated as without
    priors, and the priors enter the Schur complement unchanged. Sums are formed
    once per linearization, so every product costs work proportional to the
    rows.

    Parameters
    ----------
    residuals : FloatArray
        Corrected residuals ẽ of every row, with shape (K, d).
    pose_rows : IntegerArray
        Rows that depend on a pose block, with shape (K_p,).
    pose_blocks : IntegerArray
        Pose block of each of these rows, with shape (K_p,).
    pose_jacobians : FloatArray
        J̃ of these rows with respect to their pose block, (K_p, d, 6); pinned
        columns are zero.
    auxiliary_rows : IntegerArray
        Row of each auxiliary entry, with shape (E,).
    auxiliary_blocks : IntegerArray
        Auxiliary block of each entry, with shape (E,).
    auxiliary_jacobians : FloatArray
        J̃ of each entry's row with respect to its block, with shape (E, d, 3).
    auxiliary_offset : int
        System position of the first auxiliary block.
    normal_blocks : IntegerArray
        Pose blocks with a row, ascending, with shape (B,).
    pose_normals : FloatArray
        ``Σ J̃_pᵀ J̃_p`` of each of these blocks, with shape (B, 6, 6).
    pose_gradients : FloatArray
        ``−Σ J̃_pᵀ ẽ`` of each of these blocks, with shape (B, 6).
    coupling_pose_blocks : IntegerArray
        Pose block of each coupling, with shape (C,).
    coupling_auxiliary_blocks : IntegerArray
        Auxiliary block of each coupling, with shape (C,).
    couplings : FloatArray
        ``Σ J̃_pᵀ J̃_a`` of each pair of a pose and an auxiliary block, (C, 6, 3).
    first_auxiliary_blocks : IntegerArray
        Lower auxiliary block of each auxiliary pair, with shape (D,).
    second_auxiliary_blocks : IntegerArray
        Higher or equal auxiliary block of each pair, with shape (D,).
    auxiliary_normals : FloatArray
        ``Σ J̃_aᵀ J̃_b`` of each pair, with shape (D, 3, 3).
    gradient_auxiliary_blocks : IntegerArray
        Auxiliary blocks with an entry, ascending, with shape (G,).
    auxiliary_gradients : FloatArray
        ``−Σ J̃_aᵀ ẽ`` of each of these blocks, with shape (G, 3).
    """

    residuals: FloatArray
    pose_rows: IntegerArray
    pose_blocks: IntegerArray
    pose_jacobians: FloatArray
    auxiliary_rows: IntegerArray
    auxiliary_blocks: IntegerArray
    auxiliary_jacobians: FloatArray
    auxiliary_offset: int
    normal_blocks: IntegerArray
    pose_normals: FloatArray
    pose_gradients: FloatArray
    coupling_pose_blocks: IntegerArray
    coupling_auxiliary_blocks: IntegerArray
    couplings: FloatArray
    first_auxiliary_blocks: IntegerArray
    second_auxiliary_blocks: IntegerArray
    auxiliary_normals: FloatArray
    gradient_auxiliary_blocks: IntegerArray
    auxiliary_gradients: FloatArray

    @classmethod
    def create(
        cls,
        residuals: FloatArray,
        pose_rows: IntegerArray,
        pose_blocks: IntegerArray,
        pose_jacobians: FloatArray,
        auxiliary_rows: IntegerArray,
        auxiliary_blocks: IntegerArray,
        auxiliary_jacobians: FloatArray,
        auxiliary_offset: int,
    ) -> PriorRowEquations:
        """
        Sum the products of the rows by block and pair of blocks.

        Parameters
        ----------
        residuals, pose_rows, pose_blocks, pose_jacobians, auxiliary_rows, auxiliary_blocks, auxiliary_jacobians, auxiliary_offset
            As for the class; a row has at most one pose entry.
        """
        normal_blocks, block_ids = np.unique(pose_blocks, return_inverse=True)
        block_sum = KeyedSum.from_keys(block_ids, len(normal_blocks))
        transposed_pose = transposed(pose_jacobians)
        pose_entry_of_row = np.full(len(residuals), -1, dtype=np.int64)
        pose_entry_of_row[pose_rows] = np.arange(len(pose_rows))
        coupled = np.flatnonzero(np.greater_equal(pose_entry_of_row[auxiliary_rows], 0))
        coupled_poses = pose_entry_of_row[auxiliary_rows[coupled]]
        (
            coupling_pose_blocks,
            coupling_auxiliary_blocks,
            couplings,
        ) = cls._pair_sums(
            pose_blocks[coupled_poses],
            auxiliary_blocks[coupled],
            transposed_pose[coupled_poses] @ auxiliary_jacobians[coupled],
        )
        first, second = cls._row_pairs(auxiliary_rows)
        is_swapped = np.greater(auxiliary_blocks[first], auxiliary_blocks[second])
        lower = np.where(is_swapped, second, first)
        upper = np.where(is_swapped, first, second)
        products = transposed(auxiliary_jacobians[lower]) @ auxiliary_jacobians[upper]
        # Two entries of one block in a row add both of their cross products.
        is_mirrored = np.not_equal(lower, upper) & np.equal(
            auxiliary_blocks[lower], auxiliary_blocks[upper]
        )
        products[is_mirrored] += transposed(products[is_mirrored])
        first_blocks, second_blocks, auxiliary_normals = cls._pair_sums(
            auxiliary_blocks[lower], auxiliary_blocks[upper], products
        )
        gradient_blocks, gradient_ids = np.unique(auxiliary_blocks, return_inverse=True)
        auxiliary_gradients = KeyedSum.from_keys(
            gradient_ids, len(gradient_blocks)
        ).apply(-apply(transposed(auxiliary_jacobians), residuals[auxiliary_rows]))
        return cls(
            residuals=residuals,
            pose_rows=pose_rows,
            pose_blocks=pose_blocks,
            pose_jacobians=pose_jacobians,
            auxiliary_rows=auxiliary_rows,
            auxiliary_blocks=auxiliary_blocks,
            auxiliary_jacobians=auxiliary_jacobians,
            auxiliary_offset=auxiliary_offset,
            normal_blocks=normal_blocks,
            pose_normals=block_sum.apply(transposed_pose @ pose_jacobians),
            pose_gradients=block_sum.apply(
                -apply(transposed_pose, residuals[pose_rows])
            ),
            coupling_pose_blocks=coupling_pose_blocks,
            coupling_auxiliary_blocks=coupling_auxiliary_blocks,
            couplings=couplings,
            first_auxiliary_blocks=first_blocks,
            second_auxiliary_blocks=second_blocks,
            auxiliary_normals=auxiliary_normals,
            gradient_auxiliary_blocks=gradient_blocks,
            auxiliary_gradients=auxiliary_gradients,
        )

    @staticmethod
    def _row_pairs(rows: IntegerArray) -> tuple[IntegerArray, IntegerArray]:
        """Return every pair of entries i ≤ j of one row, including each entry with itself."""
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        firsts: list[IntegerArray] = []
        seconds: list[IntegerArray] = []
        distance = 0
        while distance < len(order):
            starts = np.arange(len(order) - distance)
            same = np.flatnonzero(
                np.equal(sorted_rows[starts], sorted_rows[starts + distance])
            )
            if len(same) == 0:
                break
            firsts.append(order[same])
            seconds.append(order[same + distance])
            distance += 1
        if not firsts:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        return np.concatenate(firsts), np.concatenate(seconds)

    @staticmethod
    def _pair_sums(
        first_blocks: IntegerArray, second_blocks: IntegerArray, values: FloatArray
    ) -> tuple[IntegerArray, IntegerArray, FloatArray]:
        """Return the distinct block pairs, ordered by first then second block, and their summed values."""
        pairs = np.stack([first_blocks, second_blocks], axis=1)
        unique, ids = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        unique = unique.reshape(-1, 2)
        sums = KeyedSum.from_keys(ids.reshape(-1), len(unique)).apply(values)
        return (
            np.ascontiguousarray(unique[:, 0]),
            np.ascontiguousarray(unique[:, 1]),
            sums,
        )

    def _pose_positions(self, blocks: IntegerArray) -> IntegerArray:
        """Return the system positions of pose blocks, with shape (n, 6)."""
        return POSE_PARAMETER_COUNT * blocks[:, np.newaxis] + np.arange(
            POSE_PARAMETER_COUNT
        )

    def _auxiliary_positions(self, blocks: IntegerArray) -> IntegerArray:
        """Return the system positions of auxiliary blocks, with shape (n, 3)."""
        return (
            self.auxiliary_offset
            + AUXILIARY_BLOCK_WIDTH * blocks[:, np.newaxis]
            + np.arange(AUXILIARY_BLOCK_WIDTH)
        )

    @property
    def _is_diagonal_pair(self) -> IntegerArray:
        """Return the auxiliary pairs of a block with itself."""
        return np.flatnonzero(
            np.equal(self.first_auxiliary_blocks, self.second_auxiliary_blocks)
        )

    def accumulate_gradient(self, gradient: FloatArray) -> None:
        """
        Add the rows' negative gradient to a system vector in place.

        Parameters
        ----------
        gradient : FloatArray
            Negative gradient with shape (system size,), modified.
        """
        gradient[self._pose_positions(self.normal_blocks)] += self.pose_gradients
        gradient[self._auxiliary_positions(self.gradient_auxiliary_blocks)] += (
            self.auxiliary_gradients
        )

    def accumulate_diagonal(self, diagonal: FloatArray) -> None:
        """
        Add the diagonal of the rows' normal matrix in place.

        Parameters
        ----------
        diagonal : FloatArray
            Diagonal with shape (system size,), modified.
        """
        diagonal[self._pose_positions(self.normal_blocks)] += np.diagonal(
            self.pose_normals, axis1=1, axis2=2
        )
        pairs = self._is_diagonal_pair
        diagonal[self._auxiliary_positions(self.first_auxiliary_blocks[pairs])] += (
            np.diagonal(self.auxiliary_normals[pairs], axis1=1, axis2=2)
        )

    def accumulate_product(self, vector: FloatArray, product: FloatArray) -> None:
        """
        Add the rows' normal matrix times a vector in place.

        Parameters
        ----------
        vector : FloatArray
            x with shape (system size,).
        product : FloatArray
            Product with shape (system size,), modified.
        """
        positions = self._pose_positions(self.normal_blocks)
        product[positions] += apply(self.pose_normals, vector[positions])
        pose_positions = self._pose_positions(self.coupling_pose_blocks)
        auxiliary_positions = self._auxiliary_positions(self.coupling_auxiliary_blocks)
        np.add.at(
            product,
            pose_positions,
            apply(self.couplings, vector[auxiliary_positions]),
        )
        np.add.at(
            product,
            auxiliary_positions,
            apply(transposed(self.couplings), vector[pose_positions]),
        )
        first = self._auxiliary_positions(self.first_auxiliary_blocks)
        second = self._auxiliary_positions(self.second_auxiliary_blocks)
        np.add.at(product, first, apply(self.auxiliary_normals, vector[second]))
        off_diagonal = np.flatnonzero(
            np.not_equal(self.first_auxiliary_blocks, self.second_auxiliary_blocks)
        )
        np.add.at(
            product,
            second[off_diagonal],
            apply(
                transposed(self.auxiliary_normals[off_diagonal]),
                vector[first[off_diagonal]],
            ),
        )

    def accumulate_upper(self, matrix: FloatArray) -> None:
        """
        Add the rows' normal matrix to the upper blocks of a dense system in place.

        Diagonal blocks are added whole and the other blocks above the diagonal,
        as ``ReducedCameraSystem.write_upper`` writes the system: pose blocks come
        before the auxiliary blocks.

        Parameters
        ----------
        matrix : FloatArray
            Matrix with shape (system size, system size), modified.
        """
        positions = self._pose_positions(self.normal_blocks)
        matrix[positions[:, :, np.newaxis], positions[:, np.newaxis, :]] += (
            self.pose_normals
        )
        pose_positions = self._pose_positions(self.coupling_pose_blocks)
        auxiliary_positions = self._auxiliary_positions(self.coupling_auxiliary_blocks)
        matrix[
            pose_positions[:, :, np.newaxis], auxiliary_positions[:, np.newaxis, :]
        ] += self.couplings
        first = self._auxiliary_positions(self.first_auxiliary_blocks)
        second = self._auxiliary_positions(self.second_auxiliary_blocks)
        matrix[first[:, :, np.newaxis], second[:, np.newaxis, :]] += (
            self.auxiliary_normals
        )

    def accumulate_diagonal_blocks(self, blocks: list[FloatArray]) -> None:
        """
        Add the rows to the diagonal blocks of the block groups in place.

        Parameters
        ----------
        blocks : list[FloatArray]
            Diagonal blocks of each group, (n_g, w_g, w_g): the pose group first
            and the auxiliary group last when there are auxiliary blocks,
            modified.
        """
        blocks[0][self.normal_blocks] += self.pose_normals
        pairs = self._is_diagonal_pair
        if len(pairs) > 0:
            blocks[-1][self.first_auxiliary_blocks[pairs]] += self.auxiliary_normals[
                pairs
            ]

    def products(self, camera_step: FloatArray) -> FloatArray:
        """
        Return ``J̃ h`` of every row for a step of the reduced camera system, (K, d).

        Parameters
        ----------
        camera_step : FloatArray
            Step with shape (system size,).
        """
        products = np.zeros_like(self.residuals)
        products[self.pose_rows] += apply(
            self.pose_jacobians,
            camera_step[self._pose_positions(self.pose_blocks)],
        )
        np.add.at(
            products,
            self.auxiliary_rows,
            apply(
                self.auxiliary_jacobians,
                camera_step[self._auxiliary_positions(self.auxiliary_blocks)],
            ),
        )
        return products

    def model_decrease(self, camera_step: FloatArray) -> float:
        """
        Return the rows' decrease of the undamped linear model, ``−ẽᵀ J̃h − |J̃h|² / 2``.

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        """
        products = self.products(camera_step)
        return float(
            -np.sum(self.residuals * products) - 0.5 * np.sum(products * products)
        )
