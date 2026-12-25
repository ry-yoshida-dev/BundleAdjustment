from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, IntegerArray
from rotation import SingleRotation

from .control_point_role import ControlPointRole
from .position_measurements import PositionMeasurements
from .reconstruction import Reconstruction
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss


@dataclass(frozen=True)
class ControlPoints:
    """
    Points of the reconstruction whose world positions were measured, such as surveyed markers.

    Each point has a role (``ControlPointRole``): a ground control point weighted
    by its covariance, one held fixed, or a check point that is only reported.
    The observations of the points are ordinary ``Observations``.

    Parameters
    ----------
    point_indices : array_like
        Point of each control point, with shape (G,); distinct.
    measurements : PositionMeasurements
        Measured positions X̄ and their covariances, one per control point.
    roles : Sequence[ControlPointRole]
        Role of each control point.
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ of the squared whitened residual of each weighted control
        point, which bounds the influence of a misidentified marker.

    Raises
    ------
    ValueError
        If the indices or roles do not match the measurements, or an index is
        repeated, negative, or not an integer.
    """

    point_indices: IntegerArray
    measurements: PositionMeasurements
    roles: Sequence[ControlPointRole]
    loss: RobustLoss = field(default_factory=TrivialLoss)

    def __post_init__(self) -> None:
        """Validate the control points and store a tuple and a read-only array copy."""
        count = self.measurements.count
        point_indices = Reconstruction.index_vector(
            self.point_indices, count, "control point indices"
        )
        if len(np.unique(point_indices)) != count:
            raise ValueError("Invalid control point indices: must be distinct.")
        roles = tuple(self.roles)
        if len(roles) != count:
            raise ValueError(
                f"Invalid roles: must have one per control point, {count}, got {len(roles)}."
            )
        point_indices.setflags(write=False)
        object.__setattr__(self, "point_indices", point_indices)
        object.__setattr__(self, "roles", roles)

    @property
    def count(self) -> int:
        """Return the number of control points G."""
        return len(self.point_indices)

    @property
    def is_weighted(self) -> BoolArray:
        """Return whether each control point is weighted by its covariance, (G,)."""
        return np.array([role.is_weighted for role in self.roles], dtype=np.bool_)

    @property
    def is_fixed(self) -> BoolArray:
        """Return whether each control point is held at its measured position, (G,)."""
        return np.array([role.is_fixed for role in self.roles], dtype=np.bool_)

    @property
    def is_excluded(self) -> BoolArray:
        """Return whether each control point is a check point, (G,)."""
        return np.array([role.is_excluded for role in self.roles], dtype=np.bool_)

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the control points refer to points of ``reconstruction``.

        Raises
        ------
        ValueError
            If a point index is out of range.
        """
        _ = Reconstruction.index_array(
            self.point_indices, reconstruction.point_count, "control point indices"
        )
