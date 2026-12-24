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
        Robust cost ``0.5 * Σ ρ(s)`` of the input scene.
    final_cost : float
        Robust cost of the refined scene.
    iteration_count : int
        Number of iterations, accepted or not.
    termination_reason : TerminationReason
        Why the solver stopped.
    is_used : BoolArray
        Whether each observation took part, with shape (O,): those that did not
        project validly in the input scene are left out.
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
    residuals: FloatArray
