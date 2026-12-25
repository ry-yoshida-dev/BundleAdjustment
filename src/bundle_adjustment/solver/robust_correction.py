from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..robust_loss import RobustLoss
from .batched import last_axis_length


@dataclass(frozen=True)
class RobustCorrection:
    """
    The corrector of Ceres (Triggs et al.) for whitened residuals of any dimension d.

    For a whitened error e with s = |e|², the corrected residual is
    ``ẽ = √ρ' / (1 − α) · e`` and the matrix ``M = √ρ' (I − α / s · e eᵀ)`` maps a
    whitened Jacobian J to the corrected one ``J̃ = M J``, where α is the smaller
    root of ``α²/2 − α − s ρ''/ρ' = 0`` when ρ'' > 0 and zero otherwise. Then
    ``J̃ᵀ ẽ = ρ' Jᵀ e`` is the exact gradient of ``ρ(s) / 2`` and ``J̃ᵀ J̃`` its
    Gauss-Newton model, positive semidefinite in both cases.

    Parameters
    ----------
    matrices : FloatArray
        Corrector matrices M with shape (R, d, d).
    residuals : FloatArray
        Corrected residuals ẽ with shape (R, d).
    """

    matrices: FloatArray
    residuals: FloatArray

    @classmethod
    def compute(cls, errors: FloatArray, loss: RobustLoss) -> RobustCorrection:
        """
        Correct whitened errors for a robust loss.

        Parameters
        ----------
        errors : FloatArray
            Whitened errors e with shape (R, d).
        loss : RobustLoss
            Robust loss ρ.
        """
        squared_norms: FloatArray = np.sum(errors * errors, axis=1)
        first = loss.weights(squared_norms)
        second = loss.second_derivatives(squared_norms)
        root = np.sqrt(np.maximum(first, 0.0))
        is_corrected = (squared_norms > 0.0) & (second > 0.0) & (first > 0.0)
        ratio = np.divide(second, first, out=np.zeros_like(second), where=is_corrected)
        alpha = np.where(
            is_corrected, 1.0 - np.sqrt(1.0 + 2.0 * squared_norms * ratio), 0.0
        )
        alpha_over_norm = np.divide(
            alpha, squared_norms, out=np.zeros_like(alpha), where=is_corrected
        )
        matrices = np.eye(last_axis_length(errors)) - alpha_over_norm[
            :, np.newaxis, np.newaxis
        ] * (errors[:, :, np.newaxis] * errors[:, np.newaxis, :])
        matrices *= root[:, np.newaxis, np.newaxis]
        residuals = (root / (1.0 - alpha))[:, np.newaxis] * errors
        return cls(matrices=matrices, residuals=residuals)
