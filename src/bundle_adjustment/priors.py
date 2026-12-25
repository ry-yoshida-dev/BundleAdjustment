from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rotation import SingleRotation

from .camera_center_priors import CameraCenterPriors
from .camera_orientation_priors import CameraOrientationPriors
from .control_points import ControlPoints
from .reconstruction import Reconstruction
from .scale_bars import ScaleBars


@dataclass(frozen=True)
class Priors:
    """
    External measurements of the scene that bundle adjustment fits besides the pixels.

    Priors tie the reconstruction to a world frame, so that the adjustment removes
    deformations that a similarity transform cannot, such as the doming of
    nadir images with mis-modelled radial distortion, or the drift of long
    corridors. Once they determine the seven similarity degrees of freedom,
    such as three camera centers or control points not on one line, the gauge
    must not be fixed by the mask: fixed poses would override the measurements.

    Parameters
    ----------
    camera_centers : CameraCenterPriors or None, default None
        Measured camera centers, such as GNSS fixes; ``None`` for none.
    control_points : ControlPoints or None, default None
        Points with measured positions: weighted, fixed, or check points;
        ``None`` for none.
    camera_orientations : CameraOrientationPriors or None, default None
        Measured camera orientations, such as from an IMU; ``None`` for none.
    scale_bars : ScaleBars or None, default None
        Measured distances between points; ``None`` for none. Their points
        must not be check points, which take no part in the adjustment.
    """

    camera_centers: CameraCenterPriors | None = None
    control_points: ControlPoints | None = None
    camera_orientations: CameraOrientationPriors | None = None
    scale_bars: ScaleBars | None = None

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the priors refer to images and points of ``reconstruction``.

        Raises
        ------
        ValueError
            If an index is out of range, or a scale bar ends at a check point.
        """
        if self.camera_centers is not None:
            self.camera_centers.validate_for(reconstruction)
        if self.control_points is not None:
            self.control_points.validate_for(reconstruction)
        if self.camera_orientations is not None:
            self.camera_orientations.validate_for(reconstruction)
        if self.scale_bars is not None:
            self.scale_bars.validate_for(reconstruction)
            if self.control_points is not None and np.any(
                np.isin(
                    self.scale_bars.endpoint_indices,
                    self.control_points.point_indices[self.control_points.is_excluded],
                )
            ):
                raise ValueError(
                    "Invalid scale bars: a scale bar must not end at a check point."
                )
