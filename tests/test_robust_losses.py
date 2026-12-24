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
