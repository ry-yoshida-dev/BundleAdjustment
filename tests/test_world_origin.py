"""Tests for adjustments in projected coordinates with large offsets, and starts in another frame."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray
from rotation import RotationMatrix

from bundle_adjustment import (
    AdjustmentResult,
    BundleAdjuster,
    CameraCenterPriors,
    CauchyLoss,
    ControlPointRole,
    ControlPoints,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    TerminationReason,
)

from .aerial_scene import fit_similarity, make_aerial_scene
from .conftest import Scene, camera_centers, perturbed, transformed

# How far an SfM frame may lie from the priors' frame.
FAR_OFFSET = np.array([1e5, 0.0, 0.0])

# A UTM-like easting, northing, and height in metres.
PROJECTED_OFFSET = np.array([500000.0, 4000000.0, 50.0])


def _georeferencing_priors(
    truth: Reconstruction[RotationMatrix], control_indices: IntegerArray
) -> Priors:
    """Return exact GNSS fixes of every image and markers in the frame of ``truth``."""
    return Priors(
        camera_centers=CameraCenterPriors(
            image_indices=np.arange(truth.image_count),
            measurements=PositionMeasurements.per_axis(
                camera_centers(truth), [0.03, 0.03, 0.05]
            ),
        ),
        control_points=ControlPoints(
            point_indices=control_indices,
            measurements=PositionMeasurements.isotropic(
                truth.points[control_indices], 0.01
            ),
            roles=[ControlPointRole.CONTROL] * len(control_indices),
        ),
    )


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
    priors = (
        _georeferencing_priors(truth, aerial.control_indices) if is_prior_used else None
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


def test_null_fix_does_not_stop_the_solver_early() -> None:
    """The origin stays at the scene, although one position 4000 km away was measured."""
    aerial = make_aerial_scene(0)
    truth = transformed(aerial.truth, np.zeros(3), 1.0, PROJECTED_OFFSET)
    mask = ParameterMask.create(truth, fixed_intrinsics=[0])
    start = perturbed(Scene(truth, aerial.observations, mask), seed=3, scale=0.3)
    positions = camera_centers(truth)
    positions[0] = 0.0
    priors = Priors(
        camera_centers=CameraCenterPriors(
            image_indices=np.arange(truth.image_count),
            measurements=PositionMeasurements.isotropic(positions, 0.03),
            loss=CauchyLoss(scale=1.0),
        )
    )
    result = BundleAdjuster().adjust(start, aerial.observations, mask, priors)
    assert result.termination_reason.is_converged
    np.testing.assert_allclose(
        camera_centers(result.reconstruction) - PROJECTED_OFFSET,
        camera_centers(truth) - PROJECTED_OFFSET,
        atol=1e-6,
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


class TestStartInAnotherFrame:
    """An SfM scene in its own frame next to priors 100 km away."""

    def test_unaligned_start_reports_the_deactivated_observations(self) -> None:
        aerial = make_aerial_scene(0)
        truth = transformed(aerial.truth, np.zeros(3), 1.0, FAR_OFFSET)
        mask = ParameterMask.create(truth, fixed_intrinsics=[0])
        result = BundleAdjuster().adjust(
            aerial.truth,
            aerial.observations,
            mask,
            _georeferencing_priors(truth, aerial.control_indices),
        )
        assert result.termination_reason is TerminationReason.OBSERVATIONS_DEACTIVATED
        assert not result.termination_reason.is_converged
        assert np.count_nonzero(result.is_deactivated) > 0.5 * len(result.is_used)

    def test_aligned_start_converges(self) -> None:
        """A similarity from the scene's camera centers to the fixes aligns the start."""
        aerial = make_aerial_scene(0)
        truth = transformed(aerial.truth, np.zeros(3), 1.0, FAR_OFFSET)
        mask = ParameterMask.create(truth, fixed_intrinsics=[0])
        start = transformed(
            perturbed(Scene(aerial.truth, aerial.observations, mask), seed=3),
            np.array([0.3, -0.2, 1.0]),
            0.7,
            np.array([4.0, -2.0, 1.0]),
        )
        priors = _georeferencing_priors(truth, aerial.control_indices)
        assert priors.camera_centers is not None
        rotation_vector, scale, translation = fit_similarity(
            camera_centers(start), priors.camera_centers.measurements.positions
        )
        aligned = transformed(start, rotation_vector, scale, translation)
        result = BundleAdjuster().adjust(aligned, aerial.observations, mask, priors)
        assert result.termination_reason.is_converged
        assert not np.any(result.is_deactivated)
        np.testing.assert_allclose(
            camera_centers(result.reconstruction) - FAR_OFFSET,
            camera_centers(truth) - FAR_OFFSET,
            atol=1e-5,
        )
