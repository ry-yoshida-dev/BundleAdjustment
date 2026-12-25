from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..robust_loss import RobustLoss
from .batched import apply


@dataclass(frozen=True)
class ResidualEvaluation:
    """
    Whitened residuals of position priors at one state, with their robust costs.

    Parameters
    ----------
    differences : FloatArray
        Estimated minus measured positions, with shape (K, 3).
    errors : FloatArray
        Whitened residuals ``L · difference``, with shape (K, 3).
    costs : FloatArray
        ρ(s) of each squared whitened residual s, with shape (K,).
    """

    differences: FloatArray
    errors: FloatArray
    costs: FloatArray

    @classmethod
    def create(
        cls, differences: FloatArray, whitening: FloatArray, loss: RobustLoss
    ) -> ResidualEvaluation:
        """
        Whiten residuals and evaluate their robust costs.

        Parameters
        ----------
        differences : FloatArray
            Estimated minus measured positions, with shape (K, 3).
        whitening : FloatArray
            Whitening matrices L, with shape (K, 3, 3).
        loss : RobustLoss
            Robust loss ρ.
        """
        errors = apply(whitening, differences)
        return cls(
            differences=differences,
            errors=errors,
            costs=loss.costs(np.sum(errors * errors, axis=1)),
        )

    @property
    def squared_norms(self) -> FloatArray:
        """Return the squared whitened residuals s, with shape (K,)."""
        return np.sum(self.errors * self.errors, axis=1)

    def cost(self) -> float:
        """Return ``0.5 · Σ ρ(s)``."""
        return 0.5 * float(np.sum(self.costs))
