from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray


@dataclass(frozen=True)
class ObservationEvaluation:
    """
    Projections and robust costs of a set of observations at one state.

    The linearization at an accepted state reuses them, so each state projects
    its observations once.

    Parameters
    ----------
    camera_points : FloatArray
        Observed points in the frames of their images, with shape (R, 3).
    differences : FloatArray
        Reprojection errors (projected minus observed pixels), with shape (R, 2),
        zero where invalid.
    turns : FloatArray
        Full turns of a panorama taken off each horizontal error, whose projection
        lies across the image seam from its pixel, with shape (R,); zero for other
        cameras.
    errors : FloatArray
        Whitened reprojection errors ``L (projected − observed)``, with shape
        (R, 2), zero where invalid.
    is_valid : BoolArray
        Whether each observation projects validly, with shape (R,).
    costs : FloatArray
        ρ(s) of each squared whitened error s, zero where invalid, with shape (R,).
    """

    camera_points: FloatArray
    differences: FloatArray
    turns: FloatArray
    errors: FloatArray
    is_valid: BoolArray
    costs: FloatArray

    @property
    def squared_norms(self) -> FloatArray:
        """Return the squared whitened errors s, with shape (R,)."""
        return np.sum(self.errors * self.errors, axis=1)

    def cost(self, is_counted: BoolArray | None = None) -> float:
        """
        Return ``0.5 · Σ ρ(s)`` over the valid observations.

        Parameters
        ----------
        is_counted : BoolArray or None, default None
            Observations to sum over, with shape (R,); ``None`` sums all.
        """
        if is_counted is None:
            return 0.5 * float(np.sum(self.costs))
        return 0.5 * float(np.sum(self.costs[is_counted]))

    def take(self, positions: IntegerArray) -> ObservationEvaluation:
        """Return the evaluation of the observations at ``positions``."""
        return ObservationEvaluation(
            camera_points=self.camera_points[positions],
            differences=self.differences[positions],
            turns=self.turns[positions],
            errors=self.errors[positions],
            is_valid=self.is_valid[positions],
            costs=self.costs[positions],
        )
