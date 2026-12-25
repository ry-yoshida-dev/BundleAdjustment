from __future__ import annotations

from dataclasses import dataclass

from .residual_evaluation import ResidualEvaluation


@dataclass(frozen=True)
class PriorEvaluation:
    """
    Evaluation of all priors at one state.

    Parameters
    ----------
    camera_centers : ResidualEvaluation
        Evaluation of the camera center priors.
    """

    camera_centers: ResidualEvaluation

    def cost(self) -> float:
        """Return the robust cost ``0.5 · Σ ρ(s)`` of all priors."""
        return self.camera_centers.cost()
