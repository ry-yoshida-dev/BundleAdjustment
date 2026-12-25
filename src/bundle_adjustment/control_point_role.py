from __future__ import annotations

from enum import Enum


class ControlPointRole(Enum):
    """
    How bundle adjustment uses a point whose world position was measured.

    Attributes
    ----------
    CONTROL : ControlPointRole
        A ground control point weighted by its covariance: the residual
        ``X − X̄`` of the point, whitened as the camera center priors, joins the
        cost, and its 3 × 3 normal block adds to the point's block before the
        points are eliminated. The usual choice, as Metashape's markers with
        their accuracy.
    FIXED : ControlPointRole
        A ground control point held exactly at its measured position, as a point
        fixed by ``ParameterMask``; its covariance is not used. Suited to
        surveyed points far more accurate than the reconstruction.
    CHECK : ControlPointRole
        A check point: its observations are left out of the adjustment, and the
        point is then triangulated from the refined cameras, so that its
        difference to the measured position is an independent accuracy estimate.
    """

    CONTROL = "control"
    FIXED = "fixed"
    CHECK = "check"

    @property
    def is_weighted(self) -> bool:
        """
        Whether the measured position joins the cost with its covariance.

        Returns
        -------
        bool
            ``True`` only for ``CONTROL``.
        """
        match self:
            case ControlPointRole.CONTROL:
                return True
            case ControlPointRole.FIXED | ControlPointRole.CHECK:
                return False

    @property
    def is_fixed(self) -> bool:
        """
        Whether the point is held at its measured position.

        Returns
        -------
        bool
            ``True`` only for ``FIXED``.
        """
        match self:
            case ControlPointRole.FIXED:
                return True
            case ControlPointRole.CONTROL | ControlPointRole.CHECK:
                return False

    @property
    def is_excluded(self) -> bool:
        """
        Whether the point and its observations are left out of the adjustment.

        Returns
        -------
        bool
            ``True`` only for ``CHECK``.
        """
        match self:
            case ControlPointRole.CHECK:
                return True
            case ControlPointRole.CONTROL | ControlPointRole.FIXED:
                return False
