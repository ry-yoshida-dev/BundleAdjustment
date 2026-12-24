from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray
from rotation import SingleRotation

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
        at the start.
    final_cost : float
        Robust cost of the refined scene over the observations used at the end.
    iteration_count : int
        Number of iterations, accepted or not.
    termination_reason : TerminationReason
        Why the solver stopped.
    is_used : BoolArray
        Whether each observation took part until the end, with shape (O,): those
        that did not project validly in the input scene are left out, and so are
        the deactivated ones.
    is_deactivated : BoolArray
        Whether each observation was used at the start but deactivated during the
        adjustment, because an accepted step made it project invalidly or its
        derivatives were invalid, with shape (O,).
    residuals : FloatArray
        Reprojection errors (projected minus observed pixels) in the refined scene,
        with shape (O, 2), NaN where the projection is invalid.
    """

    reconstruction: Reconstruction[S]
    initial_cost: float
    final_cost: float
    iteration_count: int
    termination_reason: TerminationReason
    is_used: BoolArray
    is_deactivated: BoolArray
    residuals: FloatArray
