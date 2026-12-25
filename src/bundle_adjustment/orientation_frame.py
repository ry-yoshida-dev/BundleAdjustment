from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import FloatArray


class OrientationFrame(Enum):
    """
    The frame in which an orientation prior's rotation error and covariance are expressed.

    The error of an estimated world-to-camera rotation R against a measured one
    R̄ is the rotation vector ``r = log(R R̄ᵀ)``, the small rotation that takes
    R̄ to R, applied on the camera side.

    Attributes
    ----------
    CAMERA : OrientationFrame
        The error ``r`` in the camera frame (x right, y down, z forward), for
        accuracies given about the camera axes, such as those of a gimbal.
    WORLD : OrientationFrame
        The error ``R̄ᵀ r`` in the world frame, for accuracies given about world
        axes, such as the heading accuracy of an IMU about the vertical of an
        east-north-up frame. Pitch and roll accuracies refer to horizontal axes
        that turn with the heading, so independent per-axis accuracies about the
        world axes represent them only when they are equal, the common case;
        otherwise give the full covariance, rotated into the world by the
        heading of each prior.
    """

    CAMERA = "camera"
    WORLD = "world"

    def frame_rotations(self, measured: FloatArray) -> FloatArray:
        """
        Return the rotations that take camera-frame errors into this frame, (K, 3, 3).

        Parameters
        ----------
        measured : FloatArray
            Measured world-to-camera rotations R̄ with shape (K, 3, 3).
        """
        match self:
            case OrientationFrame.CAMERA:
                return np.broadcast_to(np.eye(3), measured.shape).copy()
            case OrientationFrame.WORLD:
                return np.swapaxes(measured, -1, -2).copy()
