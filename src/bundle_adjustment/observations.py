from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from array_type import FloatArray, IntegerArray
from rotation import SingleRotation

from .reconstruction import Reconstruction


def _identity() -> FloatArray:
    return np.eye(2, dtype=np.float64)


@dataclass(frozen=True)
class Observations:
    """
    Pixels at which images observe points, with their uncertainties.

    Parameters
    ----------
    image_indices : array_like
        Image of each observation, with shape (O,).
    point_indices : array_like
        Point of each observation, with shape (O,).
    pixels : array_like
        Observed pixel coordinates with shape (O, 2), in the pixel origin of the
        image's intrinsic.
    covariances : array_like, default identity
        Pixel covariances with shape (2, 2), shared, or (O, 2, 2). They weight the
        reprojection errors and set the scale of the propagated covariances.

    Raises
    ------
    ValueError
        If a shape is invalid, an index is negative or not an integer, a pixel is
        not finite, or a covariance is not symmetric positive definite.
    """

    image_indices: IntegerArray
    point_indices: IntegerArray
    pixels: FloatArray
    covariances: FloatArray = field(default_factory=_identity)

    def __post_init__(self) -> None:
        """Validate the observations and store read-only array copies."""
        pixels = np.array(self.pixels, dtype=np.float64, copy=True)
        if pixels.ndim != 2 or pixels.shape[-1] != 2:
            raise ValueError(
                f"Invalid pixels: must have shape (O, 2), got shape {pixels.shape}."
            )
        if not np.all(np.isfinite(pixels)):
            raise ValueError("Invalid pixels: must be finite.")
        count = len(pixels)
        image_indices = self._indices(self.image_indices, count, "image indices")
        point_indices = self._indices(self.point_indices, count, "point indices")
        covariances = np.array(self.covariances, dtype=np.float64, copy=True)
        if covariances.shape == (2, 2):
            covariances = np.array(np.broadcast_to(covariances, (count, 2, 2)))
        if covariances.shape != (count, 2, 2):
            raise ValueError(
                f"Invalid covariances: must have shape (2, 2) or ({count}, 2, 2), got shape {covariances.shape}."
            )
        if not np.all(np.isfinite(covariances)):
            raise ValueError("Invalid covariances: must be finite.")
        if not np.allclose(covariances, np.swapaxes(covariances, -1, -2)):
            raise ValueError("Invalid covariances: must be symmetric.")
        if count > 0 and np.any(np.linalg.eigvalsh(covariances) <= 0.0):
            raise ValueError("Invalid covariances: must be positive definite.")
        for array in (image_indices, point_indices, pixels, covariances):
            array.setflags(write=False)
        object.__setattr__(self, "image_indices", image_indices)
        object.__setattr__(self, "point_indices", point_indices)
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "covariances", covariances)

    @classmethod
    def isotropic(
        cls,
        image_indices: npt.ArrayLike,
        point_indices: npt.ArrayLike,
        pixels: npt.ArrayLike,
        standard_deviation: float = 1.0,
    ) -> Observations:
        """
        Create observations whose pixel errors share one standard deviation.

        Parameters
        ----------
        image_indices, point_indices : array_like
            Image and point of each observation, with shape (O,).
        pixels : array_like
            Observed pixel coordinates with shape (O, 2).
        standard_deviation : float, default 1.0
            Standard deviation of each pixel coordinate.

        Raises
        ------
        ValueError
            If the standard deviation is not positive, or as the constructor.
        """
        if not (np.isfinite(standard_deviation) and standard_deviation > 0.0):
            raise ValueError(
                f"Invalid standard deviation: must be positive and finite, got {standard_deviation}."
            )
        return cls(
            image_indices=np.asarray(image_indices),
            point_indices=np.asarray(point_indices),
            pixels=np.asarray(pixels, dtype=np.float64),
            covariances=np.eye(2) * standard_deviation**2,
        )

    @property
    def count(self) -> int:
        """Return the number of observations O."""
        return len(self.pixels)

    @property
    def whitening_matrices(self) -> FloatArray:
        """
        Return matrices L with ``L.T @ L`` the inverse covariance, with shape (O, 2, 2).

        ``L @ residual`` has the identity covariance.
        """
        lower = np.linalg.cholesky(np.linalg.inv(self.covariances))
        return np.swapaxes(lower, -1, -2)

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the indices refer to images and points of ``reconstruction``.

        Raises
        ------
        ValueError
            If an index is out of range.
        """
        _ = Reconstruction.index_array(
            self.image_indices, reconstruction.image_count, "image indices"
        )
        _ = Reconstruction.index_array(
            self.point_indices, reconstruction.point_count, "point indices"
        )

    @staticmethod
    def _indices(values: npt.ArrayLike, count: int, name: str) -> IntegerArray:
        array = np.asarray(values)
        if array.shape != (count,):
            raise ValueError(
                f"Invalid {name}: must have shape ({count},), got shape {array.shape}."
            )
        if count > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        indices = np.array(array, dtype=np.int64, copy=True)
        if np.any(indices < 0):
            raise ValueError(f"Invalid {name}: must not be negative.")
        return indices
