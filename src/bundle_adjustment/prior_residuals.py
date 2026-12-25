from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray


@dataclass(frozen=True)
class PriorResiduals:
    """
    Residuals of position priors in the adjusted scene, metric and whitened.

    Parameters
    ----------
    differences : FloatArray
        Estimated minus measured positions with shape (K, 3), in the units of the
        world frame; NaN where no estimate exists.
    whitened : FloatArray
        ``L · difference`` with ``LᵀL`` the inverse covariance of the measurement,
        with shape (K, 3): standard normal for consistent measurements.
    """

    differences: FloatArray
    whitened: FloatArray

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.differences)

    @property
    def distances(self) -> FloatArray:
        """Return the length of each difference, with shape (K,)."""
        return np.linalg.norm(self.differences, axis=1)

    @property
    def squared_norms(self) -> FloatArray:
        """
        Return each squared whitened residual, the Mahalanobis distance, (K,).

        For consistent measurements and a converged adjustment it follows χ² with
        at most three degrees of freedom.
        """
        return np.sum(self.whitened * self.whitened, axis=1)

    @property
    def root_mean_square(self) -> FloatArray:
        """
        Return the root mean square of the differences per axis, with shape (3,).

        Priors without an estimate are left out; NaN when none has one.
        """
        is_estimated = np.all(np.isfinite(self.differences), axis=1)
        if not np.any(is_estimated):
            return np.full(3, np.nan)
        return np.sqrt(np.mean(self.differences[is_estimated] ** 2, axis=0))
