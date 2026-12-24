from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import FloatArray


class RobustLoss(ABC):
    """
    Function ρ of the squared whitened residual s of one observation.

    Bundle adjustment minimizes ``0.5 * Σ ρ(s)``, where ``s = rᵀ Σ⁻¹ r`` for the
    reprojection error r and its covariance Σ. The normal equations use ρ'(s) and
    ρ''(s) through the corrector of Triggs et al. as in Ceres: residuals and
    Jacobians are scaled by √ρ', and where ρ'' > 0 the Jacobian is corrected so
    that the Gauss-Newton matrix matches the second-order model of ρ. A loss with
    ``ρ(s) = s`` near zero keeps the weights of small errors, and a sublinear
    growth reduces those of outliers.
    """

    @abstractmethod
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        """Return ρ(s) for squared whitened residuals of any shape."""

    @abstractmethod
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        """Return ρ'(s) for squared whitened residuals of any shape."""

    @abstractmethod
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        """Return ρ''(s) for squared whitened residuals of any shape."""
