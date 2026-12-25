from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from .covariance_matrices import CovarianceMatrices


def _identity() -> FloatArray:
    return np.eye(3, dtype=np.float64)


@dataclass(frozen=True)
class PositionMeasurements:
    """
    Measured world positions with their covariances, such as GNSS fixes or surveyed points.

    The positions must be in the world frame of the reconstruction, which is then
    metric and georeferenced, typically a local east-north-up or projected frame
    in metres. Offsets of projected coordinates, such as UTM eastings and
    northings, need no reduction: the adjustment measures positions from their
    mean internally.

    Parameters
    ----------
    positions : array_like
        Measured positions with shape (K, 3).
    covariances : array_like, default identity
        Covariances with shape (3, 3), shared, or (K, 3, 3), in squared units of
        the positions; any symmetric positive definite matrix, so correlated axes,
        such as a GNSS fix rotated from its own frame, are kept.

    Raises
    ------
    ValueError
        If a shape is invalid, a position is not finite, or a covariance is not
        symmetric positive definite.
    """

    positions: FloatArray
    covariances: FloatArray = field(default_factory=_identity)

    def __post_init__(self) -> None:
        """Validate the measurements and store read-only array copies."""
        positions = np.array(self.positions, dtype=np.float64, copy=True)
        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError(
                f"Invalid positions: must have shape (K, 3), got shape {positions.shape}."
            )
        if not np.all(np.isfinite(positions)):
            raise ValueError("Invalid positions: must be finite.")
        positions.setflags(write=False)
        covariances = CovarianceMatrices.validated(
            self.covariances, len(positions), 3, "position covariances"
        )
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "covariances", covariances)

    @classmethod
    def isotropic(
        cls, positions: npt.ArrayLike, standard_deviation: float
    ) -> PositionMeasurements:
        """
        Create measurements whose coordinates share one standard deviation.

        Parameters
        ----------
        positions : array_like
            Measured positions with shape (K, 3).
        standard_deviation : float
            Standard deviation of each coordinate.

        Raises
        ------
        ValueError
            If the standard deviation is not positive and finite, or as the
            constructor.
        """
        return cls.per_axis(positions, np.full(3, standard_deviation))

    @classmethod
    def per_axis(
        cls, positions: npt.ArrayLike, standard_deviations: npt.ArrayLike
    ) -> PositionMeasurements:
        """
        Create measurements with independent standard deviations per axis.

        Parameters
        ----------
        positions : array_like
            Measured positions with shape (K, 3).
        standard_deviations : array_like
            Standard deviations of the three coordinates, with shape (3,), shared,
            or (K, 3), such as a horizontal and a vertical accuracy of GNSS.

        Raises
        ------
        ValueError
            If a standard deviation is not positive and finite, or as the
            constructor.
        """
        values = cls(positions=np.asarray(positions, dtype=np.float64)).positions
        count = len(values)
        deviations = np.asarray(standard_deviations, dtype=np.float64)
        if deviations.shape not in ((3,), (count, 3)):
            raise ValueError(
                f"Invalid standard deviations: must have shape (3,) or ({count}, 3), got shape {deviations.shape}."
            )
        if not np.all(np.isfinite(deviations) & (deviations > 0.0)):
            raise ValueError(
                "Invalid standard deviations: must be positive and finite."
            )
        variances = np.broadcast_to(deviations**2, (count, 3))
        return cls(
            positions=values, covariances=variances[:, :, np.newaxis] * np.eye(3)
        )

    @property
    def count(self) -> int:
        """Return the number of measurements K."""
        return len(self.positions)

    @property
    def whitening_matrices(self) -> FloatArray:
        """
        Return matrices L with ``L.T @ L`` the inverse covariance, with shape (K, 3, 3).

        ``L @ (estimate − measurement)`` has the identity covariance.
        """
        return CovarianceMatrices.whitening(self.covariances)
