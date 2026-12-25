"""Tests for the robust losses."""

from __future__ import annotations

import numpy as np
import pytest

from bundle_adjustment import (
    CauchyLoss,
    HuberLoss,
    RobustLoss,
    ScaledLoss,
    SoftL1Loss,
    TrivialLoss,
)
from bundle_adjustment.solver import RobustCorrection

LOSSES: list[RobustLoss] = [
    TrivialLoss(),
    HuberLoss(scale=1.5),
    CauchyLoss(scale=2.0),
    SoftL1Loss(scale=0.5),
]


@pytest.mark.parametrize("loss", LOSSES, ids=[type(loss).__name__ for loss in LOSSES])
class TestRobustLoss:
    def test_weights_are_derivatives(self, loss: RobustLoss) -> None:
        """ρ'(s) agrees with central differences of ρ(s)."""
        squared_norms = np.array([0.01, 0.5, 2.0, 2.3, 10.0, 100.0])
        step = 1e-6
        differences = (
            loss.costs(squared_norms + step) - loss.costs(squared_norms - step)
        ) / (2.0 * step)
        np.testing.assert_allclose(loss.weights(squared_norms), differences, rtol=1e-6)

    def test_second_derivatives_are_derivatives(self, loss: RobustLoss) -> None:
        """ρ''(s) agrees with central differences of ρ'(s)."""
        squared_norms = np.array([0.01, 0.5, 2.0, 2.3, 10.0, 100.0])
        step = 1e-6
        differences = (
            loss.weights(squared_norms + step) - loss.weights(squared_norms - step)
        ) / (2.0 * step)
        np.testing.assert_allclose(
            loss.second_derivatives(squared_norms), differences, rtol=1e-5, atol=1e-12
        )

    def test_least_squares_near_zero(self, loss: RobustLoss) -> None:
        """Every loss starts as ρ(s) = s with unit weight."""
        np.testing.assert_allclose(loss.costs(np.array([0.0, 1e-8])), [0.0, 1e-8])
        np.testing.assert_allclose(loss.weights(np.array([0.0])), [1.0])

    def test_weights_do_not_grow(self, loss: RobustLoss) -> None:
        weights = loss.weights(np.linspace(0.0, 50.0, 101))
        assert np.all(np.diff(weights) <= 0.0)
        assert np.all(weights > 0.0)


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf")])
def test_rejects_invalid_scale(scale: float) -> None:
    with pytest.raises(ValueError, match="scale"):
        _ = HuberLoss(scale=scale)


def test_scaled_losses_share_the_base() -> None:
    assert all(isinstance(loss, ScaledLoss) for loss in LOSSES[1:])


@pytest.mark.parametrize("loss", LOSSES, ids=[type(loss).__name__ for loss in LOSSES])
@pytest.mark.parametrize("dimension", [2, 3])
class TestRobustCorrection:
    def test_gradient_is_exact(self, loss: RobustLoss, dimension: int) -> None:
        """Mᵀ ẽ is ρ'(s) e, the gradient of ρ(s) / 2 with respect to e."""
        errors = np.random.default_rng(dimension).normal(0.0, 2.0, (50, dimension))
        correction = RobustCorrection.compute(errors, loss)
        squared_norms = np.sum(errors * errors, axis=1)
        gradients = (
            np.swapaxes(correction.matrices, -1, -2)
            @ correction.residuals[:, :, np.newaxis]
        )[:, :, 0]
        expected = loss.weights(squared_norms)[:, np.newaxis] * errors
        np.testing.assert_allclose(gradients, expected, atol=1e-12)


@pytest.mark.parametrize("dimension", [2, 3])
def test_trivial_correction_keeps_errors(dimension: int) -> None:
    """Without a loss beyond least squares, M is the identity and ẽ = e."""
    errors = np.random.default_rng(dimension).normal(0.0, 1e-3, (5, dimension))
    correction = RobustCorrection.compute(errors, TrivialLoss())
    np.testing.assert_allclose(correction.residuals, errors)
    np.testing.assert_allclose(
        correction.matrices,
        np.broadcast_to(np.eye(dimension), (5, dimension, dimension)),
    )
