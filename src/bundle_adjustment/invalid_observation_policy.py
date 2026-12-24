from __future__ import annotations

from enum import Enum


class InvalidObservationPolicy(Enum):
    """
    What a step does to used observations that it makes invalid.

    A step can move a point behind a camera or out of a camera model's valid
    domain, so that the observation no longer projects. Observations that do not
    project validly in the input scene are never used, whatever the policy.

    Attributes
    ----------
    DEACTIVATE : InvalidObservationPolicy
        Compare the cost before and after the step, and the decrease the linear
        model predicts, on the observations valid at both, so the gain ratio stays
        consistent; if the step is accepted, the newly invalid observations are
        deactivated for the rest of the adjustment and reported in the result. One
        such observation cannot stall the other cameras. The default, and the
        choice for incremental reconstruction.
    REJECT_STEP : InvalidObservationPolicy
        Reject any step that makes a used observation invalid and increase the
        damping. Keeps every initially valid observation, but a single point
        drifting towards a camera plane can stop the whole adjustment.
    """

    DEACTIVATE = "deactivate"
    REJECT_STEP = "reject_step"

    @property
    def is_deactivating(self) -> bool:
        """
        Whether accepted steps may deactivate observations.

        Returns
        -------
        bool
            ``True`` only for ``DEACTIVATE``.
        """
        match self:
            case InvalidObservationPolicy.DEACTIVATE:
                return True
            case InvalidObservationPolicy.REJECT_STEP:
                return False
