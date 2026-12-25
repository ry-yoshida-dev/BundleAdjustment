from __future__ import annotations

from dataclasses import dataclass

from rotation import SingleRotation

from .camera_center_priors import CameraCenterPriors
from .camera_orientation_priors import CameraOrientationPriors
from .control_points import ControlPoints
from .reconstruction import Reconstruction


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
    """

    camera_centers: CameraCenterPriors | None = None
    control_points: ControlPoints | None = None
    camera_orientations: CameraOrientationPriors | None = None

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the priors refer to images and points of ``reconstruction``.

        Raises
        ------
        ValueError
            If an index is out of range.
        """
        if self.camera_centers is not None:
            self.camera_centers.validate_for(reconstruction)
        if self.control_points is not None:
            self.control_points.validate_for(reconstruction)
        if self.camera_orientations is not None:
            self.camera_orientations.validate_for(reconstruction)
