from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray

from ..robust_loss import RobustLoss


@dataclass(frozen=True)
class TrivialLoss(RobustLoss):
    """
    Least squares: ``ρ(s) = s``, which weights every observation equally.
    """

    @override
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        return np.array(squared_norms, dtype=np.float64)

    @override
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        return np.ones_like(squared_norms, dtype=np.float64)

    @override
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        return np.zeros_like(squared_norms, dtype=np.float64)
