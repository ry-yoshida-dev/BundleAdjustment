from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray

from .scaled_loss import ScaledLoss


@dataclass(frozen=True)
class HuberLoss(ScaledLoss):
    """
    Huber loss: ``ρ(s) = s`` for ``s ≤ c²`` and ``2c√s − c²`` beyond.

    Errors beyond c count linearly instead of quadratically.
    """

    @override
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        squared_scale = self.scale**2
        root = np.sqrt(np.maximum(squared_norms, 0.0))
        return np.where(
            squared_norms <= squared_scale,
            squared_norms,
            2.0 * self.scale * root - squared_scale,
        )

    @override
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        root = np.sqrt(np.maximum(squared_norms, self.scale**2))
        return np.where(squared_norms <= self.scale**2, 1.0, self.scale / root)

    @override
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        root = np.sqrt(np.maximum(squared_norms, self.scale**2))
        return np.where(
            squared_norms <= self.scale**2, 0.0, -0.5 * self.scale / root**3
        )
