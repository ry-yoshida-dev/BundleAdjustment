from __future__ import annotations

from enum import Enum


class TerminationReason(Enum):
    """Why bundle adjustment stopped."""

    GRADIENT_TOLERANCE = "gradient_tolerance"
    """
    The largest gradient component fell below the tolerance times its initial value.

    While the function tolerance is positive, the linear model also promises no
    decrease of the cost beyond it.
    """

    FUNCTION_TOLERANCE = "function_tolerance"
    """A step changed the cost by at most the relative tolerance."""

    PARAMETER_TOLERANCE = "parameter_tolerance"
    """The step became negligible relative to the parameters."""

    MAX_ITERATIONS = "max_iterations"
    """The iteration limit was reached before convergence."""

    NO_PROGRESS = "no_progress"
    """
    No step could be taken although the cost has not converged.

    The damping grew to its limit without finding a step that reduces the cost, or
    ``InvalidObservationPolicy.REJECT_STEP`` rejected the steps that the linear model
    promised progress from, and only negligible ones were left.
    """

    OBSERVATIONS_DEACTIVATED = "observations_deactivated"
    """
    Accepted steps deactivated more than ``BundleAdjuster.max_deactivated_fraction`` of the observations used at the start.

    The cost then no longer measures the scene: typically the start lies far
    from the frame of the priors, which pulled the cameras away from their
    points, and the start must first be aligned with them
    (``Reconstruction.transformed``).
    """

    NO_VALID_OBSERVATIONS = "no_valid_observations"
    """
    No observation projects validly in the input scene, and no prior moves it.

    Typically the cameras look away from their points, such as after mixing up
    world-to-camera and camera-to-world poses; nothing was adjusted.
    """

    @property
    def is_converged(self) -> bool:
        """Return whether the reason is a convergence criterion."""
        return self in (
            TerminationReason.GRADIENT_TOLERANCE,
            TerminationReason.FUNCTION_TOLERANCE,
            TerminationReason.PARAMETER_TOLERANCE,
        )
