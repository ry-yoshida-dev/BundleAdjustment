from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckPointParameters:
    """
    When a check point triangulated from the refined cameras counts as determined.

    Check points take no part in the adjustment. Afterwards each one starts from
    the linear triangulation of its rays through the refined cameras and is
    refined by its reprojection errors with the cameras fixed. A check point that
    fails any test below has NaN residuals, so that a bad triangulation does not
    pass for an error of the georeferencing. The defaults follow the
    triangulation filters of COLMAP.

    Parameters
    ----------
    min_view_count : int, default 2
        Fewest images that must see the point validly.
    min_triangulation_angle : float, default radians(1.5)
        Smallest largest angle, in radians, between the rays of two of those
        images at the point; smaller angles leave the depth poorly determined.
    max_reprojection_error : float, default 4.0
        Largest whitened reprojection error ``sqrt(rᵀ Σ⁻¹ r)`` of any of those
        observations, in standard deviations of the pixel covariance.

    Raises
    ------
    ValueError
        If the view count is below two, the angle is not in [0, π), or the error
        is not positive and finite.
    """

    min_view_count: int = 2
    min_triangulation_angle: float = math.radians(1.5)
    max_reprojection_error: float = 4.0

    def __post_init__(self) -> None:
        """Validate the thresholds."""
        if self.min_view_count < 2:
            raise ValueError(
                f"Invalid min view count: must be at least 2, got {self.min_view_count}."
            )
        if not 0.0 <= self.min_triangulation_angle < math.pi:
            angle = self.min_triangulation_angle
            raise ValueError(
                f"Invalid min triangulation angle: must lie in [0, π), got {angle}."
            )
        if not (
            math.isfinite(self.max_reprojection_error)
            and self.max_reprojection_error > 0.0
        ):
            error = self.max_reprojection_error
            raise ValueError(
                f"Invalid max reprojection error: must be positive and finite, got {error}."
            )
