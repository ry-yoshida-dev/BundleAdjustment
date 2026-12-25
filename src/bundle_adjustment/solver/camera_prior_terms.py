from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import FloatArray, IntegerArray

from ..camera_center_priors import CameraCenterPriors
from ..robust_loss import RobustLoss
from ..robust_losses import TrivialLoss
from .batched import apply, transposed
from .bundle_state import BundleState
from .camera_prior_equations import CameraPriorEquations
from .parameter_layout import LEVER_ARM_PARAMETER_COUNT, ParameterLayout
from .residual_evaluation import ResidualEvaluation
from .robust_correction import RobustCorrection


@dataclass(frozen=True)
class CameraPriorTerms:
    """
    Camera center priors as the solver evaluates and linearizes them.

    The residual of a prior is ``r = C + Rᵀ l − C̄``. Under the pose update
    ``R ← exp([δ]×) R``, ``Rᵀ l`` moves by ``Rᵀ [l]× δ`` to first order, so its
    Jacobians are ``Rᵀ [l]×`` for the rotation increment δ, the identity for the
    camera center C, and ``Rᵀ`` for the lever arm l.

    Parameters
    ----------
    image_indices : IntegerArray
        Image of each prior, with shape (K,).
    positions : FloatArray
        Measured positions C̄ relative to the state's origin, with shape (K, 3).
    whitening : FloatArray
        Whitening matrices L of the measurements, with shape (K, 3, 3).
    loss : RobustLoss
        Robust loss ρ of the priors.
    """

    image_indices: IntegerArray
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
            return cls(
                image_indices=np.zeros(0, dtype=np.int64),
                positions=np.zeros((0, 3), dtype=np.float64),
                whitening=np.zeros((0, 3, 3), dtype=np.float64),
            )
        return cls(
            image_indices=priors.image_indices,
            positions=priors.measurements.positions
            - (np.zeros(3) if origin is None else origin),
            whitening=priors.measurements.whitening_matrices,
            loss=priors.loss,
        )

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    def evaluate(self, state: BundleState) -> ResidualEvaluation:
        """Return the whitened residuals and robust costs of the priors at ``state``."""
        images = self.image_indices
        measured = state.centers[images] + apply(
            transposed(state.rotations[images]),
            np.broadcast_to(state.lever_arm, (len(images), 3)),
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
        # Column j of [l]× is l × e_j.
        cross = np.cross(state.lever_arm, np.eye(3)).T
        rotated = transposed(state.rotations[self.image_indices]) @ cross
        identities = np.broadcast_to(np.eye(3), (self.count, 3, 3))
        return np.concatenate([rotated, identities], axis=2)

    def linearize(
        self,
        state: BundleState,
        evaluation: ResidualEvaluation,
        layout: ParameterLayout,
    ) -> CameraPriorEquations:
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
        pose_rows = np.flatnonzero(blocks >= 0)
        pose_images = self.image_indices[pose_rows]
        pose_jacobians = (
            corrected[pose_rows] @ self.pose_jacobians(state)[pose_rows]
        ) * layout.pose_free[pose_images][:, np.newaxis, :]
        lever_arm_positions = layout.lever_arm_positions
        lever_arm_jacobians = np.zeros(
            (self.count, 3, len(lever_arm_positions)), dtype=np.float64
        )
        if len(lever_arm_positions) == LEVER_ARM_PARAMETER_COUNT:
            lever_arm_jacobians = corrected @ transposed(
                state.rotations[self.image_indices]
            )
        return CameraPriorEquations.create(
            pose_rows=pose_rows,
            pose_blocks=blocks[pose_rows],
            pose_jacobians=pose_jacobians,
            lever_arm_positions=lever_arm_positions,
            lever_arm_jacobians=lever_arm_jacobians,
            residuals=correction.residuals,
        )
