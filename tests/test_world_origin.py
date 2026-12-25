"""Tests for adjustments in projected coordinates with large offsets."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray
from rotation import RotationMatrix

from bundle_adjustment import (
    AdjustmentResult,
    BundleAdjuster,
    CameraCenterPriors,
    ControlPointRole,
    ControlPoints,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    TerminationReason,
)

from .aerial_scene import make_aerial_scene
from .conftest import Scene, camera_centers, perturbed, transformed

# A UTM-like easting, northing, and height in metres.
PROJECTED_OFFSET = np.array([500000.0, 4000000.0, 50.0])


def _adjusted(
    offset: FloatArray, is_prior_used: bool
) -> tuple[Reconstruction[RotationMatrix], AdjustmentResult[RotationMatrix]]:
    """Return the shifted truth and the adjustment of a disturbed start to exact data."""
    aerial = make_aerial_scene(0)
    truth = transformed(aerial.truth, np.zeros(3), 1.0, offset)
    if is_prior_used:
        mask = ParameterMask.create(truth, fixed_intrinsics=[0])
    else:
        mask = ParameterMask.fixing_gauge(truth, fixed_intrinsics=[0])
    start = perturbed(Scene(truth, aerial.observations, mask), seed=3, scale=0.3)
    priors = None
    if is_prior_used:
        priors = Priors(
            camera_centers=CameraCenterPriors(
                image_indices=np.arange(truth.image_count),
                measurements=PositionMeasurements.per_axis(
                    camera_centers(truth), [0.03, 0.03, 0.05]
                ),
            ),
            control_points=ControlPoints(
                point_indices=aerial.control_indices,
                measurements=PositionMeasurements.isotropic(
                    truth.points[aerial.control_indices], 0.01
                ),
                roles=[ControlPointRole.CONTROL] * len(aerial.control_indices),
            ),
        )
    result = BundleAdjuster().adjust(start, aerial.observations, mask, priors)
    return truth, result


def _observed_points(result: AdjustmentResult[RotationMatrix]) -> IntegerArray:
    """Return the points that at least three used observations determine."""
    aerial = make_aerial_scene(0)
    counts = np.bincount(
        aerial.observations.point_indices[result.is_used],
        minlength=result.reconstruction.point_count,
    )
    return np.flatnonzero(counts >= 3)


@pytest.mark.parametrize("is_prior_used", [True, False])
def test_projected_coordinates_converge_exactly(is_prior_used: bool) -> None:
    """Exact data reach the truth, where the offset used to stop the solver centimetres early."""
    truth, result = _adjusted(PROJECTED_OFFSET, is_prior_used)
    assert result.termination_reason is not TerminationReason.NO_PROGRESS
    assert result.final_cost < 1e-9 * result.initial_cost
    refined = result.reconstruction
    points = _observed_points(result)
    np.testing.assert_allclose(
        refined.points[points] - PROJECTED_OFFSET,
        truth.points[points] - PROJECTED_OFFSET,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        camera_centers(refined) - PROJECTED_OFFSET,
        camera_centers(truth) - PROJECTED_OFFSET,
        atol=1e-5,
    )


def test_projected_coordinates_match_local_ones() -> None:
    _, local = _adjusted(np.zeros(3), is_prior_used=True)
    _, projected = _adjusted(PROJECTED_OFFSET, is_prior_used=True)
    assert projected.iteration_count == local.iteration_count
    np.testing.assert_allclose(
        projected.reconstruction.points - PROJECTED_OFFSET,
        local.reconstruction.points,
        atol=1e-6,
    )
    np.testing.assert_allclose(projected.residuals, local.residuals, atol=1e-6)
