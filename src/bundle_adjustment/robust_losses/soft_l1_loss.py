from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray

from .scaled_loss import ScaledLoss


@dataclass(frozen=True)
class SoftL1Loss(ScaledLoss):
    """
    Soft L1 loss: ``ρ(s) = 2c² (√(1 + s / c²) − 1)``.

    A smooth version of the Huber loss.
    """

    @override
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        squared_scale = self.scale**2
        return (
            2.0 * squared_scale * (np.sqrt(1.0 + squared_norms / squared_scale) - 1.0)
        )

    @override
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        return 1.0 / np.sqrt(1.0 + squared_norms / self.scale**2)

    @override
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        squared_scale = self.scale**2
        return -0.5 / squared_scale * (1.0 + squared_norms / squared_scale) ** -1.5
