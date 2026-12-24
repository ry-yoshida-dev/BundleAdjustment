from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray

from .scaled_loss import ScaledLoss


@dataclass(frozen=True)
class CauchyLoss(ScaledLoss):
    """
    Cauchy loss: ``ρ(s) = c² log(1 + s / c²)``.

    Errors far beyond c count only logarithmically, which suppresses gross
    outliers strongly.
    """

    @override
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        squared_scale = self.scale**2
        return squared_scale * np.log1p(squared_norms / squared_scale)

    @override
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        return 1.0 / (1.0 + squared_norms / self.scale**2)

    @override
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        squared_scale = self.scale**2
        ratio: FloatArray = 1.0 + squared_norms / squared_scale
        return -1.0 / (squared_scale * ratio * ratio)
