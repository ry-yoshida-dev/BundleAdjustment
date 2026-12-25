from __future__ import annotations

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

_SYMMETRY_TOLERANCE = 1e-10
"""Largest asymmetry of a covariance relative to its largest entry."""


class CovarianceMatrices:
    """Validation and whitening of stacks of covariance matrices of measurements."""

    @staticmethod
    def validated(
        values: npt.ArrayLike, count: int, dimension: int, name: str
    ) -> FloatArray:
        """
        Return a read-only stack of covariances, broadcast from one shared matrix if given.

        Symmetry is checked relative to the magnitude of each matrix, so that
        covariances of any unit, such as squared metres of millimetre accuracy,
        are checked alike; the result is exactly symmetric.

        Parameters
        ----------
        values : array_like
            Covariances with shape (d, d), shared, or (count, d, d).
        count : int
            Number of measurements.
        dimension : int
            Dimension d of each measurement.
        name : str
            Name used in error messages.

        Returns
        -------
        FloatArray
            Covariances with shape (count, d, d).

        Raises
        ------
        ValueError
            If the shape is invalid, or a covariance is not finite, symmetric, and
            positive definite.
        """
        covariances = np.array(values, dtype=np.float64, copy=True)
        square = (dimension, dimension)
        if covariances.shape == square:
            covariances = np.array(np.broadcast_to(covariances, (count, *square)))
        if covariances.shape != (count, *square):
            raise ValueError(
                f"Invalid {name}: must have shape {square} or ({count}, {dimension}, {dimension}), got shape {covariances.shape}."
            )
        if not np.all(np.isfinite(covariances)):
            raise ValueError(f"Invalid {name}: must be finite.")
        transposed = np.swapaxes(covariances, -1, -2)
        asymmetry = np.max(np.abs(covariances - transposed), axis=(1, 2), initial=0.0)
        magnitude = np.max(np.abs(covariances), axis=(1, 2), initial=0.0)
        if np.any(asymmetry > _SYMMETRY_TOLERANCE * magnitude):
            raise ValueError(f"Invalid {name}: must be symmetric.")
        covariances = 0.5 * (covariances + transposed)
        if count > 0 and np.any(np.linalg.eigvalsh(covariances) <= 0.0):
            raise ValueError(f"Invalid {name}: must be positive definite.")
        covariances.setflags(write=False)
        return covariances

    @staticmethod
    def whitening(covariances: FloatArray) -> FloatArray:
        """
        Return matrices L with ``L.T @ L`` the inverse covariance, with shape (R, d, d).

        ``L @ residual`` has the identity covariance. L is the transposed Cholesky
        factor of the information matrix, the square-root information of Ceres.

        Parameters
        ----------
        covariances : FloatArray
            Symmetric positive definite covariances with shape (R, d, d).
        """
        lower = np.linalg.cholesky(np.linalg.inv(covariances))
        return np.swapaxes(lower, -1, -2)
