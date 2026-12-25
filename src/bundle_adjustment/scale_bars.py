from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from array_type import FloatArray, IntegerArray
from rotation import SingleRotation

from .reconstruction import Reconstruction
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss


@dataclass(frozen=True)
class ScaleBars:
    """
    Measured distances between pairs of points, such as the targets of calibrated scale bars.

    Each bar adds the residual ``r = |X_a − X_b| − D`` of the distance between
    its two points against the measured length D, whitened by its standard
    deviation σ, and the adjustment minimizes ``0.5 · ρ(r² / σ²)`` for each bar.
    A distance fixes only the scale of the scene: unlike control points, scale
    bars leave its position and orientation free, as in close-range
    photogrammetry without a world frame. The free endpoints are estimated
    jointly with the cameras instead of being eliminated, since a bar couples
    two points.

    Parameters
    ----------
    point_indices : array_like
        Two distinct points of each bar, with shape (S, 2).
    distances : array_like
        Measured lengths D in the units of the world frame, positive, with shape
        (S,).
    standard_deviations : array_like
        Standard deviations σ of the lengths, positive, with shape (S,);
        ``uniform`` shares one.
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ of each bar's squared whitened residual.

    Raises
    ------
    ValueError
        If the shapes do not match, an index is negative or not an integer, the
        two points of a bar are the same, or a length or standard deviation is
        not finite and positive.
    """

    point_indices: IntegerArray
    distances: FloatArray
    standard_deviations: FloatArray
    loss: RobustLoss = field(default_factory=TrivialLoss)

    def __post_init__(self) -> None:
        """Validate the bars and store read-only array copies."""
        distances = np.array(self.distances, dtype=np.float64, copy=True)
        if distances.ndim != 1:
            raise ValueError(
                f"Invalid scale bar distances: must have shape (S,), got shape {distances.shape}."
            )
        count = len(distances)
        indices = np.asarray(self.point_indices)
        if indices.shape != (count, 2):
            raise ValueError(
                f"Invalid scale bar point indices: must have shape ({count}, 2), got shape {indices.shape}."
            )
        point_indices = Reconstruction.index_vector(
            indices.reshape(-1), 2 * count, "scale bar point indices"
        ).reshape(count, 2)
        if np.any(np.equal(point_indices[:, 0], point_indices[:, 1])):
            raise ValueError(
                "Invalid scale bar point indices: the two points of a bar must differ."
            )
        deviations = np.array(self.standard_deviations, dtype=np.float64, copy=True)
        if deviations.shape != (count,):
            raise ValueError(
                f"Invalid scale bar standard deviations: must have shape ({count},), got shape {deviations.shape}."
            )
        for name, values in (
            ("distances", distances),
            ("standard deviations", deviations),
        ):
            if not np.all(np.isfinite(values)) or np.any(np.less_equal(values, 0.0)):
                raise ValueError(
                    f"Invalid scale bar {name}: must be finite and positive."
                )
        for array in (point_indices, distances, deviations):
            array.setflags(write=False)
        object.__setattr__(self, "point_indices", point_indices)
        object.__setattr__(self, "distances", distances)
        object.__setattr__(self, "standard_deviations", deviations)

    @classmethod
    def uniform(
        cls,
        point_indices: npt.ArrayLike,
        distances: npt.ArrayLike,
        standard_deviation: float,
        loss: RobustLoss | None = None,
    ) -> ScaleBars:
        """
        Create bars whose lengths share one standard deviation.

        Parameters
        ----------
        point_indices : array_like
            Two distinct points of each bar, with shape (S, 2).
        distances : array_like
            Measured lengths with shape (S,).
        standard_deviation : float
            Standard deviation σ of every length.
        loss : RobustLoss or None, default None
            Robust loss; ``None`` for ``TrivialLoss()``.
        """
        lengths = np.asarray(distances, dtype=np.float64)
        return cls(
            point_indices=np.asarray(point_indices),
            distances=lengths,
            standard_deviations=np.full(lengths.shape, standard_deviation),
            loss=TrivialLoss() if loss is None else loss,
        )

    @property
    def count(self) -> int:
        """Return the number of bars S."""
        return len(self.distances)

    @property
    def endpoint_indices(self) -> IntegerArray:
        """Return the points of all bars, distinct and ascending, with shape (Q,)."""
        return np.unique(self.point_indices)

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the bars refer to points of ``reconstruction``.

        Raises
        ------
        ValueError
            If a point index is out of range.
        """
        _ = Reconstruction.index_array(
            self.point_indices,
            reconstruction.point_count,
            "scale bar point indices",
        )
