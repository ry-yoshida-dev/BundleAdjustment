from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import FloatArray, IntegerArray

from ..camera_center_priors import CameraCenterPriors
from ..robust_loss import RobustLoss
from ..robust_losses import TrivialLoss
from .batched import apply, transposed
from .bundle_state import BundleState
from .parameter_layout import AUXILIARY_BLOCK_WIDTH, ParameterLayout
from .prior_row_equations import PriorRowEquations
from .residual_evaluation import ResidualEvaluation
from .robust_correction import RobustCorrection


@dataclass(frozen=True)
class CameraPriorTerms:
    """
    Camera center priors as the solver evaluates and linearizes them.

    The residual of a prior is ``r = C + Rᵀ l − C̄`` with the lever arm l of its
    sensor. Under the pose update ``R ← exp([δ]×) R``, ``Rᵀ l`` moves by
    ``Rᵀ [l]× δ`` to first order, so its Jacobians are ``Rᵀ [l]×`` for the
    rotation increment δ, the identity for the camera center C, and ``Rᵀ`` for
    the lever arm l.

    Parameters
    ----------
    image_indices : IntegerArray
        Image of each prior, with shape (K,).
    lever_arm_indices : IntegerArray
        Lever arm of each prior, with shape (K,).
    positions : FloatArray
        Measured positions C̄ relative to the state's origin, with shape (K, 3).
    whitening : FloatArray
        Whitening matrices L of the measurements, with shape (K, 3, 3).
    loss : RobustLoss
        Robust loss ρ of the priors.
    """

    image_indices: IntegerArray
    lever_arm_indices: IntegerArray
    positions: FloatArray
    whitening: FloatArray
    loss: RobustLoss = field(default_factory=TrivialLoss)

    @classmethod
    def create(
        cls, priors: CameraCenterPriors | None, origin: FloatArray | None = None
    ) -> CameraPriorTerms:
        """
        Collect the terms of ``priors``; ``None`` gives no terms.

        Parameters
        ----------
        priors : CameraCenterPriors or None
            Camera center priors.
        origin : FloatArray or None, default None
            World origin of the solver's state, with shape (3,); ``None`` for the
            world origin.
        """
        if priors is None:
            empty = np.zeros(0, dtype=np.int64)
            return cls(
                image_indices=empty,
                lever_arm_indices=empty,
                positions=np.zeros((0, 3), dtype=np.float64),
                whitening=np.zeros((0, 3, 3), dtype=np.float64),
            )
        return cls(
            image_indices=priors.image_indices,
            lever_arm_indices=np.zeros(priors.count, dtype=np.int64),
            positions=priors.measurements.positions
            - (np.zeros(3) if origin is None else origin),
            whitening=priors.measurements.whitening_matrices,
            loss=priors.loss,
        )

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    def _lever_arms(self, state: BundleState) -> FloatArray:
        """Return the lever arm of each prior, with shape (K, 3)."""
        if self.count == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return state.lever_arms[self.lever_arm_indices]

    def evaluate(self, state: BundleState) -> ResidualEvaluation:
        """Return the whitened residuals and robust costs of the priors at ``state``."""
        images = self.image_indices
        measured = state.centers[images] + apply(
            transposed(state.rotations[images]), self._lever_arms(state)
        )
        return ResidualEvaluation.create(
            measured - self.positions, self.whitening, self.loss
        )

    def pose_jacobians(self, state: BundleState) -> FloatArray:
        """
        Return the unwhitened Jacobians of the residuals with respect to the poses.

        The columns are the rotation increment δ, then the camera center C, so the
        shape is (K, 3, 6).
        """
        # Column j of [l]× is l × e_j, so [l]× = −[e_j × l]_j.
        lever_arms = self._lever_arms(state)
        cross = -np.cross(np.eye(3)[np.newaxis, :, :], lever_arms[:, np.newaxis, :])
        rotated = transposed(state.rotations[self.image_indices]) @ transposed(cross)
        identities = np.broadcast_to(np.eye(3), (self.count, 3, 3))
        return np.concatenate([rotated, identities], axis=2)

    def lever_arm_jacobians(self, state: BundleState) -> FloatArray:
        """Return the unwhitened Jacobians with respect to the lever arms, Rᵀ, (K, 3, 3)."""
        return transposed(state.rotations[self.image_indices])

    def gauge_rows(
        self,
        state: BundleState,
        pose_generators: FloatArray,
        layout: ParameterLayout,
    ) -> FloatArray:
        """
        Return how the generators and the auxiliary parameters move the residuals.

        Parameters
        ----------
        state : BundleState
            Parameters the motions are tangent at.
        pose_generators : FloatArray
            Motion of each pose under the seven similarity generators, (N, 6, 7).
        layout : ParameterLayout
            Auxiliary blocks, whose parameters follow the generators as columns.

        Returns
        -------
        FloatArray
            Rows with shape (3 · K, 7 + 3 · A).
        """
        rows = np.zeros(
            (self.count, 3, 7 + AUXILIARY_BLOCK_WIDTH * layout.auxiliary_count),
            dtype=np.float64,
        )
        rows[:, :, :7] = (
            self.pose_jacobians(state) @ pose_generators[self.image_indices]
        )
        blocks = layout.lever_arm_blocks[self.lever_arm_indices]
        estimated = np.flatnonzero(np.greater_equal(blocks, 0))
        columns = (
            7
            + AUXILIARY_BLOCK_WIDTH * blocks[estimated][:, np.newaxis]
            + np.arange(AUXILIARY_BLOCK_WIDTH)
        )
        rows[
            estimated[:, np.newaxis, np.newaxis],
            np.arange(3)[:, np.newaxis],
            columns[:, np.newaxis, :],
        ] = self.lever_arm_jacobians(state)[estimated]
        return rows.reshape(-1, rows.shape[2])

    def linearize(
        self,
        state: BundleState,
        evaluation: ResidualEvaluation,
        layout: ParameterLayout,
    ) -> PriorRowEquations:
        """
        Return the whitened, robustly corrected linearization of the priors.

        Parameters
        ----------
        state : BundleState
            Parameters to linearize at.
        evaluation : ResidualEvaluation
            Evaluation of the priors at ``state``.
        layout : ParameterLayout
            Blocks of the camera parameters.
        """
        correction = RobustCorrection.compute(evaluation.errors, self.loss)
        corrected = correction.matrices @ self.whitening
        blocks = layout.pose_blocks[self.image_indices]
        pose_rows = np.flatnonzero(np.greater_equal(blocks, 0))
        pose_images = self.image_indices[pose_rows]
        pose_jacobians = (
            corrected[pose_rows] @ self.pose_jacobians(state)[pose_rows]
        ) * layout.pose_free[pose_images][:, np.newaxis, :]
        lever_blocks = layout.lever_arm_blocks[self.lever_arm_indices]
        lever_rows = np.flatnonzero(np.greater_equal(lever_blocks, 0))
        return PriorRowEquations.create(
            residuals=correction.residuals,
            pose_rows=pose_rows,
            pose_blocks=blocks[pose_rows],
            pose_jacobians=pose_jacobians,
            auxiliary_rows=lever_rows,
            auxiliary_blocks=lever_blocks[lever_rows],
            auxiliary_jacobians=corrected[lever_rows]
            @ self.lever_arm_jacobians(state)[lever_rows],
            auxiliary_offset=layout.auxiliary_offset,
        )
