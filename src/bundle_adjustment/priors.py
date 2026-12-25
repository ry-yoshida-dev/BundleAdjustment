from __future__ import annotations

from dataclasses import dataclass, replace

from array_type import FloatArray
from rotation import SingleRotation

from .camera_center_priors import CameraCenterPriors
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
    """

    camera_centers: CameraCenterPriors | None = None
    control_points: ControlPoints | None = None

    def with_lever_arm(self, lever_arm: FloatArray | None) -> Priors:
        """
        Return these priors with the lever arm of their camera center priors replaced.

        After an adjustment that estimated the lever arm, pass
        ``priors.with_lever_arm(result.lever_arm)`` to ``BundleAdjuster.covariances``
        so that it linearizes at the refined lever arm.

        Parameters
        ----------
        lever_arm : FloatArray or None
            Lever arm with shape (3,); ``None`` keeps the priors unchanged, as
            ``AdjustmentResult.lever_arm`` is without camera center priors.
        """
        if lever_arm is None or self.camera_centers is None:
            return self
        return replace(
            self, camera_centers=self.camera_centers.with_lever_arm(lever_arm)
        )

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
