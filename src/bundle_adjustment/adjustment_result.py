from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray
from rotation import SingleRotation

from .prior_residuals import PriorResiduals
from .priors import Priors
from .reconstruction import Reconstruction
from .termination_reason import TerminationReason


@dataclass(frozen=True, eq=False)
class AdjustmentResult[S: SingleRotation]:
    """
    Outcome of bundle adjustment.

    Parameters
    ----------
    reconstruction : Reconstruction
        Refined scene.
    initial_cost : float
        Robust cost ``0.5 * Σ ρ(s)`` of the input scene over the observations used
        at the start and the priors, each term with its own loss and squared
        whitened norm ``s``.
    final_cost : float
        Robust cost of the refined scene over the observations used at the end and
        the priors.
    iteration_count : int
        Number of iterations, accepted or not.
    termination_reason : TerminationReason
        Why the solver stopped.
    is_used : BoolArray
        Whether each observation took part until the end, with shape (O,): those
        that did not project validly in the input scene are left out, and so are
        the deactivated ones and those of check points.
    is_deactivated : BoolArray
        Whether each observation was used at the start but deactivated during the
        adjustment, because an accepted step made it project invalidly or its
        derivatives were invalid, with shape (O,).
    residuals : FloatArray
        Reprojection errors (projected minus observed pixels) in the refined scene,
        with check points triangulated, with shape (O, 2), NaN where the
        projection is invalid.
    priors : Priors or None
        The priors of the adjustment with the estimated lever arms and the
        biases refined; pass
        them to ``BundleAdjuster.covariances`` so that it linearizes where the
        adjustment ended. ``None`` without priors.
    is_lever_arm_determined : BoolArray
        Whether each lever arm of the camera center priors is fixed or
        determined by the observations and priors, with shape (L,), empty
        without them. An estimated lever arm that can compensate a similarity of the
        scene, such as the forward lever arm and the scale when all optical
        axes meet, or the whole lever arm and the translation when all images
        share one orientation, is not, and adds to ``gauge_dimension``.
    is_bias_determined : BoolArray
        Whether each bias of the camera center priors is determined, with shape
        (B,); a bias of every prior without control points shifts the scene
        with it and is not.
    camera_center_residuals : PriorResiduals or None
        Residuals ``C + Rᵀ l + b − C̄`` of the camera center priors in the refined
        scene; ``None`` without them.
    camera_orientation_residuals : PriorResiduals or None
        Rotation errors of the camera orientation priors in the refined scene,
        in radians in each prior's frame; ``None`` without them.
    scale_bar_residuals : PriorResiduals or None
        Residuals ``|X_a − X_b| − D`` of the scale bars in the refined scene,
        with shape (S, 1); ``None`` without them.
    control_point_residuals : PriorResiduals or None
        Residuals ``X − X̄`` of all control points in their order: weighted ones
        as adjusted, fixed ones zero, and check points as triangulated from the
        refined cameras, NaN for those that fail
        ``BundleAdjuster.check_point_parameters``, such as those seen validly by
        fewer than two images; ``None`` without control points. Their whitened
        residuals use the measurement covariances alone. A check point's
        residual also carries the error of its triangulation, whose covariance
        ``BundleAdjuster.covariances`` predicts in ``points``, also for those
        rejected here, whose residuals are NaN; the Mahalanobis
        distance under the sum of both follows χ² with three degrees of
        freedom for consistent data.
    gauge_dimension : int
        Number of similarity degrees of freedom of the scene, each possibly
        combined with the lever arm, that neither the fixed parameters nor the
        priors determine, at the refined scene: 0 when
        the solution is unique, 7 without any, 4 with a single camera center or
        control point, 6 with scale bars alone, which fix only the scale, and 1
        with points that all lie on one line, which leave the rotation about it
        free. A positive value with priors means they are
        too few for the world frame, and the refined scene is one of a family of
        equally good solutions.
    """

    reconstruction: Reconstruction[S]
    initial_cost: float
    final_cost: float
    iteration_count: int
    termination_reason: TerminationReason
    is_used: BoolArray
    is_deactivated: BoolArray
    residuals: FloatArray
    priors: Priors | None
    is_lever_arm_determined: BoolArray
    is_bias_determined: BoolArray
    camera_center_residuals: PriorResiduals | None
    camera_orientation_residuals: PriorResiduals | None
    scale_bar_residuals: PriorResiduals | None
    control_point_residuals: PriorResiduals | None
    gauge_dimension: int

    @property
    def lever_arms(self) -> FloatArray | None:
        """Return the lever arms of the camera center priors, refined when estimated, (L, 3); ``None`` without them."""
        if self.priors is None or self.priors.camera_centers is None:
            return None
        return self.priors.camera_centers.lever_arms

    @property
    def biases(self) -> FloatArray | None:
        """Return the refined biases of the camera center priors, (B, 3); ``None`` without them."""
        if self.priors is None or self.priors.camera_centers is None:
            return None
        return self.priors.camera_centers.biases
