from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray, IntegerArray
from camera_parameter import DerivativeMethod

from ..observations import Observations
from ..robust_loss import RobustLoss
from .bundle_state import BundleState
from .camera_prior_terms import CameraPriorTerms
from .observation_evaluation import ObservationEvaluation
from .orientation_prior_terms import OrientationPriorTerms
from .parameter_layout import ParameterLayout
from .point_prior_terms import PointPriorTerms
from .prior_evaluation import PriorEvaluation
from .problem_structure import ProblemStructure
from .scale_bar_terms import ScaleBarTerms


@dataclass(frozen=True)
class ProblemContext:
    """
    What stays fixed during one adjustment: observations, priors, blocks, and settings.

    Parameters
    ----------
    observations : Observations
        All observations.
    whitening : FloatArray
        Whitening matrix of each observation, with shape (O, 2, 2).
    layout : ParameterLayout
        Blocks of the camera parameters.
    loss : RobustLoss
        Robust loss ρ.
    derivative_method : DerivativeMethod
        How camera models differentiate their projections.
    relative_step : float
        Relative step of central differences.
    chunk_entries : int
        Most matrix entries computed at once.
    is_reduced_system_formed : bool
        Whether the reduced camera system is formed explicitly.
    camera_priors : CameraPriorTerms
        Camera center priors, possibly none.
    point_priors : PointPriorTerms
        Weighted control points, possibly none.
    orientation_priors : OrientationPriorTerms
        Camera orientation priors, possibly none.
    scale_bars : ScaleBarTerms
        Scale bars, possibly none.
    """

    observations: Observations
    whitening: FloatArray
    layout: ParameterLayout
    loss: RobustLoss
    derivative_method: DerivativeMethod
    relative_step: float
    chunk_entries: int
    is_reduced_system_formed: bool
    camera_priors: CameraPriorTerms
    point_priors: PointPriorTerms
    orientation_priors: OrientationPriorTerms
    scale_bars: ScaleBarTerms

    def evaluate(
        self,
        state: BundleState,
        rows: IntegerArray,
        intrinsic_rows: tuple[IntegerArray, ...] | None = None,
    ) -> ObservationEvaluation:
        """
        Evaluate some observations at ``state``.

        Parameters
        ----------
        state : BundleState
            Parameters to evaluate at.
        rows : IntegerArray
            Observations to evaluate, with shape (R,).
        intrinsic_rows : tuple[IntegerArray, ...] or None, default None
            Positions in ``rows`` of each intrinsic's observations; ``None`` finds
            them.
        """
        if intrinsic_rows is None:
            intrinsic_rows = ProblemStructure.partition(
                state.intrinsic_indices[self.observations.image_indices[rows]],
                len(state.camera_models),
            )
        return state.evaluate(
            self.observations, rows, intrinsic_rows, self.whitening, self.loss
        )

    def evaluate_priors(self, state: BundleState) -> PriorEvaluation:
        """Evaluate all priors at ``state``."""
        return PriorEvaluation(
            camera_centers=self.camera_priors.evaluate(state),
            points=self.point_priors.evaluate(state),
            orientations=self.orientation_priors.evaluate(state),
            scale_bars=self.scale_bars.evaluate(state),
        )
