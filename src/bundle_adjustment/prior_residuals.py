from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray


@dataclass(frozen=True)
class PriorResiduals:
    """
    Residuals of priors in the adjusted scene, metric and whitened.

    Parameters
    ----------
    differences : FloatArray
        Estimated minus measured values with shape (K, d), d = 3 for positions
        and rotations and 1 for distances, in the units of the measurements; NaN
        where no estimate exists.
    whitened : FloatArray
        ``L · difference`` with ``LᵀL`` the inverse covariance of the measurement,
        with shape (K, d). It accounts for the measurement alone: it is
        standard normal only when the estimate is much more accurate than the
        measurement. A check point's residual also carries the error of its
        triangulation, whose covariance ``BundleAdjuster.covariances`` predicts,
        so it is tested against the sum of both.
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

        For consistent measurements, a converged adjustment, and an estimate
        much more accurate than the measurement, it follows χ² with at most d
        degrees of freedom.
        """
        return np.sum(self.whitened * self.whitened, axis=1)

    @property
    def root_mean_square(self) -> FloatArray:
        """
        Return the root mean square of the differences per axis, with shape (d,).

        Priors without an estimate are left out; NaN when none has one.
        """
        is_estimated = np.all(np.isfinite(self.differences), axis=1)
        if not np.any(is_estimated):
            return np.full(cast(int, self.differences.shape[1]), np.nan)
        return np.sqrt(np.mean(self.differences[is_estimated] ** 2, axis=0))
