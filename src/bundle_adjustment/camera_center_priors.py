from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from array_type import FloatArray, IntegerArray
from rotation import SingleRotation

from .position_measurements import PositionMeasurements
from .reconstruction import Reconstruction
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss


def _zero_lever_arm() -> FloatArray:
    return np.zeros(3, dtype=np.float64)


@dataclass(frozen=True)
class CameraCenterPriors:
    """
    Measured positions of camera centers, such as GNSS fixes of the images.

    Each prior adds the residual ``r = C + Rᵀ l − C̄`` of its image, with the camera
    center C, the world-to-camera rotation R, the lever arm l, and the measured
    position C̄, whitened by its covariance Σ as ``L r`` with ``LᵀL = Σ⁻¹``: the
    square-root information of a Ceres ``NormalPrior``, and the position prior of
    COLMAP's pose-prior bundle adjustment. The adjustment minimizes
    ``0.5 · ρ(rᵀ Σ⁻¹ r)`` for each prior together with the reprojection errors.

    The lever arm l is the offset of the measured point, such as the GNSS antenna
    phase center, from the projection center, in the camera frame (x right, y
    down, z forward for the usual OpenCV-style cameras), the "GPS/INS offset" of
    Metashape. It is either known and fixed, or one unknown shared by all priors;
    it is then determined only if the images have different orientations, such as
    flight lines in opposite directions, or control points fix the scene.

    Parameters
    ----------
    image_indices : array_like
        Image of each prior, with shape (K,); an image may have several.
    measurements : PositionMeasurements
        Measured positions C̄ and their covariances, one per prior.
    lever_arm : array_like, default zeros
        Lever arm l in the camera frame, with shape (3,): its value, or its
        starting value when estimated.
    is_lever_arm_estimated : bool, default False
        Whether to refine the lever arm as one unknown shared by all priors.
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ of each prior's squared whitened residual, which bounds the
        influence of wrong fixes, such as GNSS multipath. A scale near
        ``√7.81 ≈ 2.8``, the 95 % quantile of χ² with three degrees of freedom,
        keeps consistent fixes at full weight.

    Raises
    ------
    ValueError
        If the indices do not match the measurements, an index is negative or not
        an integer, or the lever arm is not three finite values.
    """

    image_indices: IntegerArray
    measurements: PositionMeasurements
    lever_arm: FloatArray = field(default_factory=_zero_lever_arm)
    is_lever_arm_estimated: bool = False
    loss: RobustLoss = field(default_factory=TrivialLoss)

    def __post_init__(self) -> None:
        """Validate the priors and store read-only array copies."""
        image_indices = Reconstruction.index_vector(
            self.image_indices, self.measurements.count, "prior image indices"
        )
        lever_arm = np.array(self.lever_arm, dtype=np.float64, copy=True)
        if lever_arm.shape != (3,) or not np.all(np.isfinite(lever_arm)):
            raise ValueError(
                f"Invalid lever arm: must be three finite values, got {lever_arm}."
            )
        image_indices.setflags(write=False)
        lever_arm.setflags(write=False)
        object.__setattr__(self, "image_indices", image_indices)
        object.__setattr__(self, "lever_arm", lever_arm)

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    def with_lever_arm(self, lever_arm: FloatArray) -> CameraCenterPriors:
        """
        Return these priors with another lever arm, such as the one an adjustment estimated.

        Parameters
        ----------
        lever_arm : FloatArray
            Lever arm in the camera frame, with shape (3,).
        """
        return replace(self, lever_arm=lever_arm)

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the priors refer to images of ``reconstruction``.

        Raises
        ------
        ValueError
            If an image index is out of range.
        """
        _ = Reconstruction.index_array(
            self.image_indices, reconstruction.image_count, "prior image indices"
        )
