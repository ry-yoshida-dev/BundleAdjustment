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
    orientations : ResidualEvaluation
        Evaluation of the camera orientation priors.
    scale_bars : ResidualEvaluation
        Evaluation of the scale bars.
    """

    camera_centers: ResidualEvaluation
    points: ResidualEvaluation
    orientations: ResidualEvaluation
    scale_bars: ResidualEvaluation

    def cost(self) -> float:
        """Return the robust cost ``0.5 · Σ ρ(s)`` of all priors."""
        return (
            self.camera_centers.cost()
            + self.points.cost()
            + self.orientations.cost()
            + self.scale_bars.cost()
        )
