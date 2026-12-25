from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray

from .batched import apply, transposed


@dataclass(frozen=True)
class PointPriorEquations:
    """
    What the weighted control points add to the point blocks before their elimination.

    A control point's residual depends on its point alone, so it adds
    ``J̃ᵀ J̃`` to the point's 3 × 3 block V_j and ``−J̃ᵀ ẽ`` to its gradient, and
    nothing to U or W. The points are then eliminated as before, and the prior
    reaches the cameras through the Schur complement.

    Parameters
    ----------
    points : IntegerArray
        Eliminated point of each weighted control point that has one, distinct,
        with shape (G_e,).
    jacobians : FloatArray
        J̃ of each of these control points with respect to its point, the corrected
        whitening matrix, with shape (G_e, 3, 3).
    residuals : FloatArray
        Corrected residuals ẽ of these control points, with shape (G_e, 3).
    """

    points: IntegerArray
    jacobians: FloatArray
    residuals: FloatArray

    def accumulate(
        self, point_matrices: FloatArray, point_gradients: FloatArray
    ) -> None:
        """
        Add the control points to the point blocks and gradients in place.

        Parameters
        ----------
        point_matrices : FloatArray
            V_j of the eliminated points, with shape (P_e, 3, 3), modified.
        point_gradients : FloatArray
            Negative gradients of the eliminated points, (P_e, 3), modified.
        """
        transposed_jacobians = transposed(self.jacobians)
        point_matrices[self.points] += transposed_jacobians @ self.jacobians
        point_gradients[self.points] -= apply(transposed_jacobians, self.residuals)

    def model_decrease(self, point_steps: FloatArray) -> float:
        """
        Return the control points' decrease of the undamped linear model.

        Parameters
        ----------
        point_steps : FloatArray
            Steps of the eliminated points, with shape (P_e, 3).
        """
        products = apply(self.jacobians, point_steps[self.points])
        return float(
            -np.sum(self.residuals * products) - 0.5 * np.sum(products * products)
        )
