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
    points : ResidualEvaluation
        Evaluation of the weighted control points.
    """

    camera_centers: ResidualEvaluation
    points: ResidualEvaluation

    def cost(self) -> float:
        """Return the robust cost ``0.5 · Σ ρ(s)`` of all priors."""
        return self.camera_centers.cost() + self.points.cost()
