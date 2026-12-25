from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import FloatArray, IntegerArray

from ..robust_loss import RobustLoss
from ..robust_losses import TrivialLoss
from ..scale_bars import ScaleBars
from .bundle_state import BundleState
from .parameter_layout import (
    AUXILIARY_BLOCK_WIDTH,
    POSE_PARAMETER_COUNT,
    ParameterLayout,
)
from .prior_row_equations import PriorRowEquations
from .residual_evaluation import ResidualEvaluation
from .robust_correction import RobustCorrection

_SIMILARITY_DIMENSION = 7


@dataclass(frozen=True)
class ScaleBarTerms:
    """
    Scale bars as the solver evaluates and linearizes them.

    The residual of a bar is ``r = |X_a − X_b| − D``, whose Jacobian is ``uᵀ``
    with respect to X_a and ``−uᵀ`` with respect to X_b, for the unit direction
    ``u = (X_a − X_b) / |X_a − X_b|``. Free endpoints are system points, so the
    rows enter the reduced camera system through their auxiliary blocks; fixed
    endpoints contribute nothing to the Jacobian.

    Parameters
    ----------
    point_indices : IntegerArray
        Two points of each bar, with shape (S, 2).
    distances : FloatArray
        Measured lengths D, with shape (S,).
    whitening : FloatArray
        Reciprocal standard deviations ``1 / σ`` as 1 × 1 matrices, (S, 1, 1).
    loss : RobustLoss
        Robust loss ρ of the bars.
    """

    point_indices: IntegerArray
    distances: FloatArray
    whitening: FloatArray
    loss: RobustLoss = field(default_factory=TrivialLoss)

    @classmethod
    def create(cls, scale_bars: ScaleBars | None) -> ScaleBarTerms:
        """Collect the terms of ``scale_bars``; ``None`` gives no terms."""
        if scale_bars is None:
            return cls(
                point_indices=np.zeros((0, 2), dtype=np.int64),
                distances=np.zeros(0, dtype=np.float64),
                whitening=np.zeros((0, 1, 1), dtype=np.float64),
            )
        return cls(
            point_indices=scale_bars.point_indices,
            distances=scale_bars.distances,
            whitening=(1.0 / scale_bars.standard_deviations)[:, np.newaxis, np.newaxis],
            loss=scale_bars.loss,
        )

    @property
    def count(self) -> int:
        """Return the number of bars S."""
        return len(self.distances)

    def _directions(self, state: BundleState) -> tuple[FloatArray, FloatArray]:
        """Return the lengths |X_a − X_b| (S,) and unit directions u (S, 3)."""
        differences = (
            state.points[self.point_indices[:, 0]]
            - state.points[self.point_indices[:, 1]]
        )
        lengths: FloatArray = np.linalg.norm(differences, axis=1)
        return lengths, differences / np.where(lengths > 0.0, lengths, 1.0)[
            :, np.newaxis
        ]

    def evaluate(self, state: BundleState) -> ResidualEvaluation:
        """Return the whitened residuals, (S, 1), and robust costs at ``state``."""
        lengths, _ = self._directions(state)
        return ResidualEvaluation.create(
            (lengths - self.distances)[:, np.newaxis], self.whitening, self.loss
        )

    def endpoint_jacobians(self, state: BundleState) -> FloatArray:
        """Return the unwhitened Jacobians ``±uᵀ`` of each bar's endpoints, (S, 2, 1, 3)."""
        _, directions = self._directions(state)
        return np.stack([directions, -directions], axis=1)[:, :, np.newaxis, :]

    def gauge_rows(
        self,
        state: BundleState,
        point_generators: FloatArray,
        layout: ParameterLayout,
    ) -> FloatArray:
        """
        Return how the similarity generators move the residuals, (S, 7 + 3 · A_p).

        Free endpoints move with the generators and fixed ones do not; only the
        scale changes a length.

        Parameters
        ----------
        state : BundleState
            Parameters the motions are tangent at.
        point_generators : FloatArray
            Motion of each point under the seven similarity generators, (M, 3, 7).
        layout : ParameterLayout
            Free points, and the auxiliary blocks, which no bar depends on as
            a column.
        """
        jacobians = self.endpoint_jacobians(state)
        is_free = layout.free_points[self.point_indices]
        motions = np.zeros((self.count, 1, _SIMILARITY_DIMENSION), dtype=np.float64)
        for end in range(2):
            motions += (
                jacobians[:, end] @ point_generators[self.point_indices[:, end]]
            ) * is_free[:, end, np.newaxis, np.newaxis]
        padding = AUXILIARY_BLOCK_WIDTH * layout.parameter_auxiliary_count
        return np.pad(motions[:, 0, :], ((0, 0), (0, padding)))

    def linearize(
        self,
        state: BundleState,
        evaluation: ResidualEvaluation,
        layout: ParameterLayout,
    ) -> PriorRowEquations:
        """
        Return the whitened, robustly corrected linearization of the bars.

        Parameters
        ----------
        state : BundleState
            Parameters to linearize at.
        evaluation : ResidualEvaluation
            Evaluation of the bars at ``state``.
        layout : ParameterLayout
            Auxiliary blocks of the system points.
        """
        correction = RobustCorrection.compute(evaluation.errors, self.loss)
        corrected = correction.matrices @ self.whitening
        jacobians = self.endpoint_jacobians(state)
        blocks = layout.point_blocks[self.point_indices]
        rows = [np.flatnonzero(np.greater_equal(blocks[:, end], 0)) for end in range(2)]
        empty = np.zeros(0, dtype=np.int64)
        return PriorRowEquations.create(
            residuals=correction.residuals,
            pose_rows=empty,
            pose_blocks=empty,
            pose_jacobians=np.zeros((0, 1, POSE_PARAMETER_COUNT), dtype=np.float64),
            auxiliary_rows=np.concatenate(rows),
            auxiliary_blocks=np.concatenate(
                [blocks[rows[end], end] for end in range(2)]
            ),
            auxiliary_jacobians=np.concatenate(
                [corrected[rows[end]] @ jacobians[rows[end], end] for end in range(2)]
            ),
            auxiliary_offset=layout.auxiliary_offset,
        )
