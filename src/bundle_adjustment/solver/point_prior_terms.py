from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..control_points import ControlPoints
from ..robust_loss import RobustLoss
from ..robust_losses import TrivialLoss
from .bundle_state import BundleState
from .parameter_layout import POSE_PARAMETER_COUNT, ParameterLayout
from .point_prior_equations import PointPriorEquations
from .prior_row_equations import PriorRowEquations
from .problem_structure import ProblemStructure
from .residual_evaluation import ResidualEvaluation
from .robust_correction import RobustCorrection


@dataclass(frozen=True)
class PointPriorTerms:
    """
    Weighted control points as the solver evaluates and linearizes them.

    The residual of a control point is ``r = X − X̄``, whose Jacobian with respect
    to the point is the identity.

    Parameters
    ----------
    point_indices : IntegerArray
        Point of each weighted control point, distinct, with shape (G,).
    positions : FloatArray
        Measured positions X̄ relative to the state's origin, with shape (G, 3).
    whitening : FloatArray
        Whitening matrices L of the measurements, with shape (G, 3, 3).
    loss : RobustLoss
        Robust loss ρ of the control points.
    """

    point_indices: IntegerArray
    positions: FloatArray
    whitening: FloatArray
    loss: RobustLoss = field(default_factory=TrivialLoss)

    @classmethod
    def create(
        cls, control_points: ControlPoints | None, origin: FloatArray | None = None
    ) -> PointPriorTerms:
        """
        Collect the weighted control points; ``None`` gives no terms.

        Parameters
        ----------
        control_points : ControlPoints or None
            Control points of every role.
        origin : FloatArray or None, default None
            World origin of the solver's state, with shape (3,); ``None`` for the
            world origin.
        """
        if control_points is None:
            return cls(
                point_indices=np.zeros(0, dtype=np.int64),
                positions=np.zeros((0, 3), dtype=np.float64),
                whitening=np.zeros((0, 3, 3), dtype=np.float64),
            )
        is_weighted = control_points.is_weighted
        measurements = control_points.measurements
        return cls(
            point_indices=control_points.point_indices[is_weighted],
            positions=measurements.positions[is_weighted]
            - (np.zeros(3) if origin is None else origin),
            whitening=measurements.whitening_matrices[is_weighted],
            loss=control_points.loss,
        )

    @property
    def count(self) -> int:
        """Return the number of weighted control points G."""
        return len(self.point_indices)

    def evaluate(self, state: BundleState) -> ResidualEvaluation:
        """Return the whitened residuals and robust costs at ``state``."""
        return ResidualEvaluation.create(
            state.points[self.point_indices] - self.positions, self.whitening, self.loss
        )

    def eliminated(self, structure: ProblemStructure) -> tuple[BoolArray, IntegerArray]:
        """
        Return which control points are eliminated points, and their positions there.

        Returns
        -------
        tuple[BoolArray, IntegerArray]
            Whether each control point is an eliminated point, (G,), and the
            position among the eliminated points of each that is, (G_e,).
        """
        is_eliminated = np.isin(self.point_indices, structure.points)
        positions = np.searchsorted(structure.points, self.point_indices[is_eliminated])
        return is_eliminated, positions.astype(np.int64)

    def linearize(
        self, evaluation: ResidualEvaluation, structure: ProblemStructure
    ) -> PointPriorEquations:
        """
        Return the whitened, robustly corrected linearization of the control points on eliminated points.

        Control points whose point is fixed or has no active observation are left
        out: their residuals do not change. Those on system points are in
        ``system_rows``.

        Parameters
        ----------
        evaluation : ResidualEvaluation
            Evaluation of the control points at the state.
        structure : ProblemStructure
            Eliminated points.
        """
        is_eliminated, points = self.eliminated(structure)
        correction = RobustCorrection.compute(
            evaluation.errors[is_eliminated], self.loss
        )
        return PointPriorEquations(
            points=points,
            jacobians=correction.matrices @ self.whitening[is_eliminated],
            residuals=correction.residuals,
        )

    def system_rows(
        self, evaluation: ResidualEvaluation, layout: ParameterLayout
    ) -> PriorRowEquations:
        """
        Return the whitened, robustly corrected linearization of the control points on system points.

        Parameters
        ----------
        evaluation : ResidualEvaluation
            Evaluation of the control points at the state.
        layout : ParameterLayout
            Auxiliary blocks of the system points.
        """
        blocks = layout.point_blocks[self.point_indices]
        rows = np.flatnonzero(np.greater_equal(blocks, 0))
        correction = RobustCorrection.compute(evaluation.errors[rows], self.loss)
        empty = np.zeros(0, dtype=np.int64)
        return PriorRowEquations.create(
            residuals=correction.residuals,
            pose_rows=empty,
            pose_blocks=empty,
            pose_jacobians=np.zeros((0, 3, POSE_PARAMETER_COUNT), dtype=np.float64),
            auxiliary_rows=np.arange(len(rows), dtype=np.int64),
            auxiliary_blocks=blocks[rows],
            auxiliary_jacobians=correction.matrices @ self.whitening[rows],
            auxiliary_offset=layout.auxiliary_offset,
        )
