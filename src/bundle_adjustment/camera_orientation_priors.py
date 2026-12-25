from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray, IntegerArray
from rotation import SingleRotation

from .covariance_matrices import CovarianceMatrices
from .orientation_frame import OrientationFrame
from .reconstruction import Reconstruction
from .robust_loss import RobustLoss
from .robust_losses import TrivialLoss

_ORTHOGONALITY_TOLERANCE = 1e-6


@dataclass(frozen=True)
class CameraOrientationPriors:
    """
    Measured orientations of cameras, such as from an IMU or a gimbal.

    Each prior adds the rotation error ``r = log(R R̄ᵀ)`` of its image's
    world-to-camera rotation R against the measured one R̄, expressed in
    ``frame`` and whitened by its covariance Σ as ``L r`` with ``LᵀL = Σ⁻¹``, as
    the camera centers are; the adjustment minimizes ``0.5 · ρ(rᵀ Σ⁻¹ r)`` for
    each prior. Its Jacobian with respect to the rotation increment δ of the
    update ``R ← exp([δ]×) R`` is the inverse left Jacobian ``J_l(r)⁻¹`` of SO(3),
    exact at any error up to π. The measured rotations must already include any
    boresight rotation between the IMU and the camera.

    Parameters
    ----------
    image_indices : array_like
        Image of each prior, with shape (K,).
    rotations : array_like
        Measured world-to-camera rotation matrices R̄, with shape (K, 3, 3), in
        the convention of the reconstruction's extrinsics.
    covariances : array_like
        Covariances of the rotation errors in radians², with shape (3, 3),
        shared, or (K, 3, 3).
    frame : OrientationFrame, default OrientationFrame.CAMERA
        Frame in which the errors and covariances are expressed.
    loss : RobustLoss, default TrivialLoss()
        Robust loss ρ of each prior's squared whitened error.

    Raises
    ------
    ValueError
        If the shapes do not match, an index is negative or not an integer, a
        rotation is not a rotation matrix, or a covariance is not symmetric
        positive definite.
    """

    image_indices: IntegerArray
    rotations: FloatArray
    covariances: FloatArray
    frame: OrientationFrame = OrientationFrame.CAMERA
    loss: RobustLoss = field(default_factory=TrivialLoss)

    def __post_init__(self) -> None:
        """Validate the priors and store read-only array copies."""
        rotations = np.array(self.rotations, dtype=np.float64, copy=True)
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
            raise ValueError(
                f"Invalid rotations: must have shape (K, 3, 3), got shape {rotations.shape}."
            )
        count = len(rotations)
        image_indices = Reconstruction.index_vector(
            self.image_indices, count, "orientation prior image indices"
        )
        products = rotations @ np.swapaxes(rotations, -1, -2)
        if not np.all(np.isfinite(rotations)) or not np.allclose(
            products, np.eye(3), atol=_ORTHOGONALITY_TOLERANCE
        ):
            raise ValueError("Invalid rotations: must be orthogonal matrices.")
        determinants = cast(FloatArray, np.linalg.det(rotations))
        if np.any(np.less_equal(determinants, 0.0)):
            raise ValueError("Invalid rotations: must have determinant one.")
        covariances = CovarianceMatrices.validated(
            self.covariances, count, 3, "orientation covariances"
        )
        image_indices.setflags(write=False)
        rotations.setflags(write=False)
        object.__setattr__(self, "image_indices", image_indices)
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "covariances", covariances)

    @classmethod
    def per_axis(
        cls,
        image_indices: npt.ArrayLike,
        rotations: npt.ArrayLike,
        standard_deviations: npt.ArrayLike,
        frame: OrientationFrame = OrientationFrame.CAMERA,
        loss: RobustLoss | None = None,
    ) -> CameraOrientationPriors:
        """
        Create priors with independent errors about the three axes of ``frame``.

        Parameters
        ----------
        image_indices : array_like
            Image of each prior, with shape (K,).
        rotations : array_like
            Measured world-to-camera rotation matrices with shape (K, 3, 3).
        standard_deviations : array_like
            Standard deviations in radians about the three axes, with shape (3,),
            shared, or (K, 3).
        frame : OrientationFrame, default OrientationFrame.CAMERA
            Frame of the axes. With ``WORLD`` they are the world axes, such as
            east, north, and up, so IMU pitch and roll accuracies, about axes
            that turn with the heading, fit only when they are equal.
        loss : RobustLoss or None, default None
            Robust loss; ``None`` for ``TrivialLoss()``.
        """
        deviations = np.asarray(standard_deviations, dtype=np.float64)
        variances = deviations**2
        covariances = variances[..., np.newaxis] * np.eye(3)
        return cls(
            image_indices=np.asarray(image_indices),
            rotations=np.asarray(rotations, dtype=np.float64),
            covariances=covariances,
            frame=frame,
            loss=TrivialLoss() if loss is None else loss,
        )

    @property
    def count(self) -> int:
        """Return the number of priors K."""
        return len(self.image_indices)

    @property
    def whitening_matrices(self) -> FloatArray:
        """Return matrices L with ``LᵀL`` the inverse covariance, with shape (K, 3, 3)."""
        return CovarianceMatrices.whitening(self.covariances)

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
            self.image_indices,
            reconstruction.image_count,
            "orientation prior image indices",
        )
