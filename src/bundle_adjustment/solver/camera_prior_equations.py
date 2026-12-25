from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray

from .batched import apply, transposed
from .keyed_sum import KeyedSum
from .parameter_layout import POSE_PARAMETER_COUNT


@dataclass(frozen=True)
class CameraPriorEquations:
    """
    What the camera center priors add to the reduced camera system.

    A prior depends only on its image's pose block and on the lever arm block, so
    it adds to the diagonal pose block ``Σ J̃_pᵀ J̃_p``, the lever arm block
    ``Σ J̃_lᵀ J̃_l``, and the coupling ``Σ J̃_pᵀ J̃_l`` between them, but nothing to
    the point blocks or the couplings W: the points are eliminated as without
    priors, and the priors enter the Schur complement unchanged. Sums are
    formed once per linearization, so every product costs work proportional to
    the priors.

    Parameters
    ----------
    pose_rows : IntegerArray
        Priors whose image has a pose block, with shape (K_p,).
    pose_blocks : IntegerArray
        Pose block of each of these priors, with shape (K_p,).
    pose_jacobians : FloatArray
        J̃ of these priors with respect to their pose block, (K_p, 3, 6); pinned
        columns are zero.
    lever_arm_positions : IntegerArray
        System positions of the lever arm, (3,), or (0,) when it is fixed.
    lever_arm_jacobians : FloatArray
        J̃ of every prior with respect to the lever arm, with shape (K, 3, w_l).
    residuals : FloatArray
        Corrected residuals ẽ of every prior, with shape (K, 3).
    normal_blocks : IntegerArray
        Pose blocks with a prior, ascending, with shape (B,).
    pose_normals : FloatArray
        ``Σ J̃_pᵀ J̃_p`` of each of these blocks, with shape (B, 6, 6).
    couplings : FloatArray
        ``Σ J̃_pᵀ J̃_l`` of each of these blocks, with shape (B, 6, w_l).
    lever_arm_normal : FloatArray
        ``Σ J̃_lᵀ J̃_l``, with shape (w_l, w_l).
    pose_gradients : FloatArray
        ``−Σ J̃_pᵀ ẽ`` of each of these blocks, with shape (B, 6).
    lever_arm_gradient : FloatArray
        ``−Σ J̃_lᵀ ẽ``, with shape (w_l,).
    """

    pose_rows: IntegerArray
    pose_blocks: IntegerArray
    pose_jacobians: FloatArray
    lever_arm_positions: IntegerArray
    lever_arm_jacobians: FloatArray
    residuals: FloatArray
    normal_blocks: IntegerArray
    pose_normals: FloatArray
    couplings: FloatArray
    lever_arm_normal: FloatArray
    pose_gradients: FloatArray
    lever_arm_gradient: FloatArray

    @classmethod
    def create(
        cls,
        pose_rows: IntegerArray,
        pose_blocks: IntegerArray,
        pose_jacobians: FloatArray,
        lever_arm_positions: IntegerArray,
        lever_arm_jacobians: FloatArray,
        residuals: FloatArray,
    ) -> CameraPriorEquations:
        """
        Sum the products of the priors by pose block.

        Parameters
        ----------
        pose_rows, pose_blocks, pose_jacobians, lever_arm_positions, lever_arm_jacobians, residuals
            As for the class.
        """
        normal_blocks, block_ids = np.unique(pose_blocks, return_inverse=True)
        block_sum = KeyedSum.from_keys(block_ids, len(normal_blocks))
        transposed_pose = transposed(pose_jacobians)
        transposed_lever = transposed(lever_arm_jacobians)
        return cls(
            pose_rows=pose_rows,
            pose_blocks=pose_blocks,
            pose_jacobians=pose_jacobians,
            lever_arm_positions=lever_arm_positions,
            lever_arm_jacobians=lever_arm_jacobians,
            residuals=residuals,
            normal_blocks=normal_blocks,
            pose_normals=block_sum.apply(transposed_pose @ pose_jacobians),
            couplings=block_sum.apply(transposed_pose @ lever_arm_jacobians[pose_rows]),
            lever_arm_normal=np.sum(transposed_lever @ lever_arm_jacobians, axis=0),
            pose_gradients=block_sum.apply(
                -apply(transposed_pose, residuals[pose_rows])
            ),
            lever_arm_gradient=-np.sum(apply(transposed_lever, residuals), axis=0),
        )

    @property
    def pose_positions(self) -> IntegerArray:
        """Return the system positions of the blocks with a prior, (B, 6)."""
        return POSE_PARAMETER_COUNT * self.normal_blocks[:, np.newaxis] + np.arange(
            POSE_PARAMETER_COUNT
        )

    def accumulate_gradient(self, gradient: FloatArray) -> None:
        """
        Add the priors' negative gradient to a system vector in place.

        Parameters
        ----------
        gradient : FloatArray
            Negative gradient with shape (system size,), modified.
        """
        gradient[self.pose_positions] += self.pose_gradients
        gradient[self.lever_arm_positions] += self.lever_arm_gradient

    def accumulate_diagonal(self, diagonal: FloatArray) -> None:
        """
        Add the diagonal of the priors' normal matrix in place.

        Parameters
        ----------
        diagonal : FloatArray
            Diagonal with shape (system size,), modified.
        """
        diagonal[self.pose_positions] += np.diagonal(
            self.pose_normals, axis1=1, axis2=2
        )
        diagonal[self.lever_arm_positions] += np.diagonal(self.lever_arm_normal)

    def accumulate_product(self, vector: FloatArray, product: FloatArray) -> None:
        """
        Add the priors' normal matrix times a vector in place.

        Parameters
        ----------
        vector : FloatArray
            x with shape (system size,).
        product : FloatArray
            Product with shape (system size,), modified.
        """
        positions = self.pose_positions
        pose_values = vector[positions]
        lever_values = vector[self.lever_arm_positions]
        product[positions] += apply(self.pose_normals, pose_values) + apply(
            self.couplings,
            np.broadcast_to(lever_values, (len(positions), len(lever_values))),
        )
        product[self.lever_arm_positions] += self.lever_arm_normal @ lever_values + (
            np.sum(apply(transposed(self.couplings), pose_values), axis=0)
        )

    def accumulate_upper(self, matrix: FloatArray) -> None:
        """
        Add the priors' normal matrix to the upper blocks of a dense system in place.

        Diagonal blocks are added whole and the couplings above them, as
        ``PointElimination.write_upper`` writes the system: pose blocks come
        before the lever arm block.

        Parameters
        ----------
        matrix : FloatArray
            Matrix with shape (system size, system size), modified.
        """
        positions = self.pose_positions
        lever = self.lever_arm_positions
        matrix[positions[:, :, np.newaxis], positions[:, np.newaxis, :]] += (
            self.pose_normals
        )
        matrix[positions[:, :, np.newaxis], lever[np.newaxis, np.newaxis, :]] += (
            self.couplings
        )
        matrix[lever[:, np.newaxis], lever[np.newaxis, :]] += self.lever_arm_normal

    def accumulate_diagonal_blocks(self, blocks: list[FloatArray]) -> None:
        """
        Add the priors to the diagonal blocks of the block groups in place.

        Parameters
        ----------
        blocks : list[FloatArray]
            Diagonal blocks of each group, (n_g, w_g, w_g): the pose group first
            and the lever arm group last when the lever arm is estimated, modified.
        """
        blocks[0][self.normal_blocks] += self.pose_normals
        if len(self.lever_arm_positions) > 0:
            blocks[-1][0] += self.lever_arm_normal

    def model_decrease(self, camera_step: FloatArray) -> float:
        """
        Return the priors' decrease of the undamped linear model, ``−ẽᵀ J̃h − |J̃h|² / 2``.

        Parameters
        ----------
        camera_step : FloatArray
            Step of the reduced camera system, with shape (system size,).
        """
        products = apply(
            self.lever_arm_jacobians,
            np.broadcast_to(
                camera_step[self.lever_arm_positions],
                (len(self.residuals), len(self.lever_arm_positions)),
            ),
        )
        pose_positions = POSE_PARAMETER_COUNT * self.pose_blocks[
            :, np.newaxis
        ] + np.arange(POSE_PARAMETER_COUNT)
        products[self.pose_rows] += apply(
            self.pose_jacobians, camera_step[pose_positions]
        )
        return float(
            -np.sum(self.residuals * products) - 0.5 * np.sum(products * products)
        )
