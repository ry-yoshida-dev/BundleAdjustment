from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from array_type import FloatArray


@dataclass(frozen=True)
class ReconstructionCovariance:
    """
    First-order covariances of the parameters of a reconstruction.

    Entries of fixed parameters are zero. Tied parameters (``IntrinsicTie``) are one
    unknown, so their variances and covariances with every other parameter are equal
    and their correlation is one. A pose is its rotation increment δ of
    ``R ← exp([δ]×) R``, a rotation vector in the camera frame in radians, and its
    camera center C in the world.

    Parameters
    ----------
    poses : FloatArray
        Covariance of (δ, C) of each image, with shape (N, 6, 6).
    camera_centers : FloatArray
        Covariance of each camera center, the (C, C) block of ``poses``, with shape
        (N, 3, 3).
    intrinsics : Sequence[FloatArray]
        Covariance of the camera model parameters of each intrinsic, with shape
        (P_k, P_k).
    points : FloatArray
        Covariance of each point, with shape (M, 3, 3), NaN for free points that
        the observations do not determine; the measurement covariance for
        weighted control points on free points without active observations that
        lie at their measurements, as ``adjust`` places them, and NaN for those
        elsewhere. The
        endpoints of scale bars come from the reduced camera system, in which
        they are estimated.
    camera_parameters : FloatArray
        Joint covariance of all free camera parameters, with shape (C, C), poses
        first in image order, then intrinsics; singular when parameters are tied.
    lever_arms : FloatArray or None
        Covariance of each lever arm of the camera center priors, with shape
        (L, 3, 3), zero for fixed ones; ``None`` without camera center priors.
    biases : FloatArray or None
        Covariance of each bias of the camera center priors, (B, 3, 3);
        ``None`` without camera center priors.
    lever_arm_poses : FloatArray or None
        Cross-covariance of each lever arm with the (δ, C) of each image, with
        shape (L, N, 3, 6), zero for fixed lever arms and poses; ``None``
        without camera center priors. With ``poses`` and ``lever_arms`` it
        propagates the antenna position ``C + Rᵀ l`` of any image.
    bias_poses : FloatArray or None
        Cross-covariance of each bias with the (δ, C) of each image, with shape
        (B, N, 3, 6); ``None`` without camera center priors.
    variance_factor : float
        Factor the covariances were scaled by: 1, or the a posteriori variance
        factor when requested.
    gauge_dimension : int
        Number of similarity degrees of freedom that neither the fixed
        parameters nor the priors determine; the covariances are those of the
        minimum-norm solution when it is positive.
    """

    poses: FloatArray
    camera_centers: FloatArray
    intrinsics: Sequence[FloatArray]
    points: FloatArray
    camera_parameters: FloatArray
    lever_arms: FloatArray | None
    biases: FloatArray | None
    lever_arm_poses: FloatArray | None
    bias_poses: FloatArray | None
    variance_factor: float
    gauge_dimension: int
