from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

import numpy as np

from ..robust_loss import RobustLoss


@dataclass(frozen=True)
class ScaledLoss(RobustLoss, ABC):
    """
    A robust loss with a scale c, the whitened error at which it starts to reduce weights.

    Parameters
    ----------
    scale : float, default 1.0
        Scale c in units of standard deviations.

    Raises
    ------
    ValueError
        If ``scale`` is not positive and finite.
    """

    scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate the scale."""
        if not (np.isfinite(self.scale) and self.scale > 0.0):
            raise ValueError(
                f"Invalid scale: must be positive and finite, got {self.scale}."
            )
