from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import FloatArray, IntegerArray
from rotation import ExponentialMap

from ..camera_orientation_priors import CameraOrientationPriors
from ..robust_loss import RobustLoss
from ..robust_losses import TrivialLoss
from .batched import apply, transposed
from .bundle_state import BundleState
from .parameter_layout import (
    AUXILIARY_BLOCK_WIDTH,
    POSE_PARAMETER_COUNT,
    ParameterLayout,
)
from .prior_row_equations import PriorRowEquations
from .residual_evaluation import ResidualEvaluation
from .robust_correction import RobustCorrection


@dataclass(frozen=True)
class OrientationPriorTerms:
    """
    Camera orientation priors as the solver evaluates and linearizes them.

    The residual of a prior is ``r = F log(R R̄ᵀ)`` with F the rotation into the
    prior's frame (``OrientationFrame.frame_rotations``). Under the pose update
    ``R ← exp([δ]×) R``, ``log(exp(δ) exp(e))`` moves by ``J_l(e)⁻¹ δ`` to first
    order, so its Jacobian is ``F J_l(e)⁻¹`` for the rotation increment δ and
    zero for the camera center.

    Parameters
    ----------
    image_indices : IntegerArray
        Image of each prior, with shape (K,).
    measured : FloatArray
        Measured world-to-camera rotations R̄, with shape (K, 3, 3).
    frames : FloatArray
        Rotations F into each prior's frame, with shape (K, 3, 3).
    whitening : FloatArray
        Whitening matrices L of the priors, with shape (K, 3, 3).
    loss : RobustLoss
        Robust loss ρ of the priors.
    """

    image_indices: IntegerArray
    measured: FloatArray
    frames: FloatArray
    whitening: FloatArray
    loss: RobustLoss = field(default_factory=TrivialLoss)

    @classmethod
    def create(cls, priors: CameraOrientationPriors | None) -> OrientationPriorTerms:
        """Collect the terms of ``priors``; ``None`` gives no terms."""
        if priors is None:
            empty = np.zeros((0, 3, 3), dtype=np.float64)
            return cls(
                image_indices=np.zeros(0, dtype=np.int64),
                measured=empty,
                frames=empty,
                whitening=empty,
            )
        return cls(
            image_indices=priors.image_indices,
            measured=priors.rotations,
            frames=priors.frame.frame_rotations(priors.rotations),
            whitening=priors.whitening_matrices,
            loss=priors.loss,
        )

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    def _errors(self, state: BundleState) -> FloatArray:
        """Return the camera-frame rotation errors ``log(R R̄ᵀ)``, with shape (K, 3)."""
        relative = state.rotations[self.image_indices] @ transposed(self.measured)
        return ExponentialMap.from_matrices(relative)

    def evaluate(self, state: BundleState) -> ResidualEvaluation:
        """Return the whitened residuals and robust costs of the priors at ``state``."""
        return ResidualEvaluation.create(
            apply(self.frames, self._errors(state)), self.whitening, self.loss
        )

    def pose_jacobians(self, state: BundleState) -> FloatArray:
        """Return the unwhitened Jacobians with respect to the poses, (K, 3, 6)."""
        jacobians = np.zeros((self.count, 3, POSE_PARAMETER_COUNT), dtype=np.float64)
        jacobians[:, :, :3] = self.frames @ ExponentialMap.inverse_left_jacobians(
            self._errors(state)
        )
        return jacobians

    def gauge_rows(
        self,
        state: BundleState,
        pose_generators: FloatArray,
        layout: ParameterLayout,
    ) -> FloatArray:
        """
        Return how the similarity generators move the residuals, (3 · K, 7 + 3 · A_p).

        Parameters
        ----------
        state : BundleState
            Parameters the motions are tangent at.
        pose_generators : FloatArray
            Motion of each pose under the seven similarity generators, (N, 6, 7).
        layout : ParameterLayout
            Auxiliary blocks, which these priors do not depend on.
        """
        motions = self.pose_jacobians(state) @ pose_generators[self.image_indices]
        padding = AUXILIARY_BLOCK_WIDTH * layout.parameter_auxiliary_count
        return np.pad(motions, ((0, 0), (0, 0), (0, padding))).reshape(-1, 7 + padding)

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
        empty = np.zeros(0, dtype=np.int64)
        return PriorRowEquations.create(
            residuals=correction.residuals,
            pose_rows=pose_rows,
            pose_blocks=blocks[pose_rows],
            pose_jacobians=pose_jacobians,
            auxiliary_rows=empty,
            auxiliary_blocks=empty,
            auxiliary_jacobians=np.zeros((0, 3, AUXILIARY_BLOCK_WIDTH)),
            auxiliary_offset=layout.auxiliary_offset,
        )
