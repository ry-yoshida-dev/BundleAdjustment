from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray
from rotation import SingleRotation

from .position_measurements import PositionMeasurements
from .reconstruction import Reconstruction
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss


def _zero_lever_arms() -> FloatArray:
    return np.zeros((1, 3), dtype=np.float64)


@dataclass(frozen=True)
class CameraCenterPriors:
    """
    Measured positions of camera centers, such as GNSS fixes of the images.

    Each prior adds the residual ``r = C + Rᵀ l + b − C̄`` of its image, with the
    camera center C, the world-to-camera rotation R, the lever arm l of its
    sensor, the bias b of its flight, and the measured position C̄, whitened by its covariance Σ as ``L r`` with
    ``LᵀL = Σ⁻¹``: the square-root information of a Ceres ``NormalPrior``, and the
    position prior of COLMAP's pose-prior bundle adjustment. The adjustment
    minimizes ``0.5 · ρ(rᵀ Σ⁻¹ r)`` for each prior together with the reprojection
    errors.

    A lever arm l is the offset of the measured point, such as the GNSS antenna
    phase center, from the projection center, in the camera frame (x right, y
    down, z forward for the usual OpenCV-style cameras), the "GPS/INS offset" of
    Metashape. Each prior names its lever arm, so that the cameras of a rig or of
    several payloads, each with its own offset from one antenna, have their own.
    Each lever arm is either known and fixed, or one unknown shared by its
    priors; it is then determined only if their images have different
    orientations, such as flight lines in opposite directions, or control points
    fix the scene, which ``AdjustmentResult.is_lever_arm_determined`` reports.

    A bias b is an unknown world shift shared by the priors of one flight or
    session, such as the datum offset of a GNSS base station or of a network
    RTK session; priors without a flight have none. A bias is determined only
    relative to something it does not shift, such as control points or priors
    of another flight without a bias; ``AdjustmentResult.is_bias_determined``
    reports it.

    Parameters
    ----------
    image_indices : array_like
        Image of each prior, with shape (K,); an image may have several.
    measurements : PositionMeasurements
        Measured positions C̄ and their covariances, one per prior.
    lever_arms : array_like, default zeros((1, 3))
        Lever arms in the camera frame, with shape (L, 3), or (3,) for one: their
        values, or their starting values when estimated.
    lever_arm_indices : array_like or None, default None
        Lever arm of each prior, with shape (K,); ``None`` gives every prior the
        first.
    is_lever_arm_estimated : array_like, default False
        Whether to refine each lever arm, with shape (L,), or one value for all.
        An estimated lever arm needs at least one prior.
    bias_indices : array_like or None, default None
        Flight of each prior, whose bias it shares, with shape (K,), −1 for
        priors without a bias; ``None`` for no biases. Every flight from 0 to
        the largest index needs a prior.
    biases : array_like or None, default None
        Starting biases of the flights, with shape (B, 3); ``None`` for zeros.
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ of each prior's squared whitened residual, which bounds the
        influence of wrong fixes, such as GNSS multipath. A scale near
        ``√7.81 ≈ 2.8``, the 95 % quantile of χ² with three degrees of freedom,
        keeps consistent fixes at full weight.

    Raises
    ------
    ValueError
        If the indices do not match the measurements, an index is negative, not
        an integer, or names no lever arm, a lever arm is not three finite
        values, an estimated lever arm or a flight has no prior, or the biases
        do not match the flights.
    """

    image_indices: IntegerArray
    measurements: PositionMeasurements
    lever_arms: FloatArray = field(default_factory=_zero_lever_arms)
    lever_arm_indices: IntegerArray | None = None
    is_lever_arm_estimated: bool | BoolArray = False
    bias_indices: IntegerArray | None = None
    biases: FloatArray | None = None
    loss: RobustLoss = field(default_factory=TrivialLoss)

    def __post_init__(self) -> None:
        """Validate the priors and store read-only array copies."""
        count = self.measurements.count
        image_indices = Reconstruction.index_vector(
            self.image_indices, count, "prior image indices"
        )
        lever_arms = np.array(self.lever_arms, dtype=np.float64, copy=True)
        if lever_arms.shape == (3,):
            lever_arms = lever_arms[np.newaxis]
        if (
            lever_arms.ndim != 2
            or lever_arms.shape[1] != 3
            or len(lever_arms) == 0
            or not np.all(np.isfinite(lever_arms))
        ):
            raise ValueError(
                "Invalid lever arms: must be finite with shape (L, 3), "
                + f"got shape {lever_arms.shape}."
            )
        lever_count = len(lever_arms)
        lever_arm_indices = (
            np.zeros(count, dtype=np.int64)
            if self.lever_arm_indices is None
            else Reconstruction.index_vector(
                self.lever_arm_indices, count, "lever arm indices"
            )
        )
        if np.any(np.greater_equal(lever_arm_indices, lever_count)):
            raise ValueError(
                f"Invalid lever arm indices: must be less than {lever_count}."
            )
        is_estimated = np.array(
            np.broadcast_to(
                np.asarray(self.is_lever_arm_estimated, dtype=np.bool_), (lever_count,)
            )
        )
        is_used = np.bincount(lever_arm_indices, minlength=lever_count) > 0
        if np.any(is_estimated & ~is_used):
            raise ValueError(
                "Invalid lever arms: an estimated lever arm must have a prior."
            )
        bias_indices: IntegerArray = np.full(count, -1, dtype=np.int64)
        if self.bias_indices is not None:
            # Shifted by one, −1 for priors without a bias is the smallest index.
            shifted = Reconstruction.index_vector(
                np.asarray(self.bias_indices) + 1, count, "bias indices plus one"
            )
            bias_indices = shifted - 1
        bias_count = int(np.max(bias_indices, initial=-1)) + 1
        is_flight_used = np.bincount(bias_indices + 1, minlength=bias_count + 1)[1:] > 0
        if not np.all(is_flight_used):
            raise ValueError("Invalid bias indices: every flight must have a prior.")
        biases = (
            np.zeros((bias_count, 3), dtype=np.float64)
            if self.biases is None
            else np.array(self.biases, dtype=np.float64, copy=True)
        )
        if biases.shape != (bias_count, 3) or not np.all(np.isfinite(biases)):
            raise ValueError(
                f"Invalid biases: must be finite with shape ({bias_count}, 3), "
                + f"got shape {biases.shape}."
            )
        for name, array in (
            ("image_indices", image_indices),
            ("bias_indices", bias_indices),
            ("biases", biases),
            ("lever_arms", lever_arms),
            ("lever_arm_indices", lever_arm_indices),
            ("is_lever_arm_estimated", is_estimated),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    @property
    def lever_arm_count(self) -> int:
        """Return the number of lever arms L."""
        return len(self.lever_arms)

    @property
    def bias_count(self) -> int:
        """Return the number of flights with a bias B."""
        return 0 if self.biases is None else len(self.biases)

    @property
    def prior_bias_indices(self) -> IntegerArray:
        """Return the flight of each prior, −1 for none, with shape (K,)."""
        if self.bias_indices is None:
            return np.full(self.count, -1, dtype=np.int64)
        return self.bias_indices

    @property
    def flight_biases(self) -> FloatArray:
        """Return the bias of each flight, with shape (B, 3)."""
        if self.biases is None:
            return np.zeros((0, 3), dtype=np.float64)
        return self.biases

    @property
    def is_each_lever_arm_estimated(self) -> BoolArray:
        """Return whether each lever arm is refined, with shape (L,)."""
        return np.array(
            np.broadcast_to(
                np.asarray(self.is_lever_arm_estimated, dtype=np.bool_),
                (self.lever_arm_count,),
            )
        )

    @property
    def prior_lever_arm_indices(self) -> IntegerArray:
        """Return the lever arm of each prior, with shape (K,)."""
        if self.lever_arm_indices is None:
            return np.zeros(self.count, dtype=np.int64)
        return self.lever_arm_indices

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
