"""
Removal of doming by control points and camera center priors.

A nadir block adjusted with a camera model that lacks its radial distortion
bends into a dome. A similarity transform fitted to control points cannot
remove it, but bundle adjustment with the distortion free and the priors in the
cost does: check points measure both.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    Observations,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
)

from .aerial_scene import AerialScene, fit_similarity, make_aerial_scene
from .conftest import FIXED_DISTORTION, antenna_positions, transformed

LEVER_ARM = np.array([0.0, 0.0, -0.15])
"""A GNSS antenna 15 cm behind the projection center, above it in a nadir view."""


@dataclass(frozen=True)
class DomedBlock:
    """A block adjusted without distortion and aligned to the control points by a similarity."""

    scene: AerialScene
    observations: Observations
    aligned: Reconstruction[RotationMatrix]
    marker_positions: FloatArray
    antenna_positions: FloatArray

    @property
    def markers(self) -> IntegerArray:
        """Return the control points, then the check points."""
        return np.concatenate([self.scene.control_indices, self.scene.check_indices])

    def similarity_errors(self) -> FloatArray:
        """Return the errors of the check points after the similarity alone, (4, 3)."""
        check = self.scene.check_indices
        return self.aligned.points[check] - self.scene.truth.points[check]

    def priors(
        self, is_camera_centers_used: bool, is_control_points_used: bool
    ) -> Priors:
        """Return the measured antenna positions and markers that the adjustment uses."""
        check_count = len(self.scene.check_indices)
        control_role = (
            ControlPointRole.CONTROL
            if is_control_points_used
            else ControlPointRole.CHECK
        )
        camera_centers = CameraCenterPriors(
            image_indices=np.arange(self.scene.truth.image_count),
            measurements=PositionMeasurements.per_axis(
                self.antenna_positions, [0.03, 0.03, 0.05]
            ),
            lever_arms=LEVER_ARM,
        )
        return Priors(
            camera_centers=camera_centers if is_camera_centers_used else None,
            control_points=ControlPoints(
                point_indices=self.markers,
                measurements=PositionMeasurements.isotropic(
                    self.marker_positions, 0.01
                ),
                roles=[control_role] * len(self.scene.control_indices)
                + [ControlPointRole.CHECK] * check_count,
            ),
        )

    def adjusted(self, priors: Priors) -> AdjustmentResult[RotationMatrix]:
        """Adjust the aligned block with k1 free and no fixed gauge."""
        mask = ParameterMask.create(
            self.aligned,
            fixed_intrinsic_parameters={0: [*FIXED_DISTORTION, "k2"]},
        )
        return BundleAdjuster().adjust(self.aligned, self.observations, mask, priors)


def _domed_block(pixel_deviation: float, position_deviation: float) -> DomedBlock:
    """
    Return the block as a structure-from-motion pipeline would leave it.

    Bundle adjustment with the distortion fixed at zero, and the focal length and
    principal point at their calibrated values, bends the block; the 7-parameter
    similarity fitted to the control points then places it in the world frame.
    """
    scene = make_aerial_scene(seed=0)
    truth = scene.truth
    generator = np.random.default_rng(1)
    exact = scene.observations
    observations = Observations.isotropic(
        exact.image_indices,
        exact.point_indices,
        exact.pixels + generator.normal(0.0, pixel_deviation, exact.pixels.shape),
        standard_deviation=max(pixel_deviation, 0.1),
    )
    intrinsic = truth.intrinsics[0]
    model = intrinsic.camera_model
    undistorted = model.with_parameters(
        np.where(np.isin(model.parameter_names(), ["k1", "k2"]), 0.0, model.parameters)
    )
    start = Reconstruction(
        intrinsics=[intrinsic.with_camera_model(undistorted)],
        extrinsics=truth.extrinsics,
        intrinsic_indices=truth.intrinsic_indices,
        points=truth.points,
    )
    mask = ParameterMask.fixing_gauge(
        start,
        fixed_intrinsics=[0],
    )
    domed = BundleAdjuster().adjust(start, observations, mask).reconstruction
    control = scene.control_indices
    markers = np.concatenate([control, scene.check_indices])
    marker_positions = truth.points[markers] + generator.normal(
        0.0, position_deviation, (len(markers), 3)
    )
    rotation_vector, scale, translation = fit_similarity(
        domed.points[control], marker_positions[: len(control)]
    )
    return DomedBlock(
        scene=scene,
        observations=observations,
        aligned=transformed(domed, rotation_vector, scale, translation),
        marker_positions=marker_positions,
        antenna_positions=antenna_positions(truth, LEVER_ARM)
        + generator.normal(0.0, 3.0 * position_deviation, (truth.image_count, 3)),
    )


@pytest.fixture(scope="module")
def noisy_block() -> DomedBlock:
    """Return the block with 0.5 px pixel noise, 1 cm markers, and 3 cm GNSS noise."""
    return _domed_block(pixel_deviation=0.5, position_deviation=0.01)


def test_similarity_leaves_a_dome(noisy_block: DomedBlock) -> None:
    """After the similarity, every check point is decimetres off, all on the same side vertically."""
    errors = noisy_block.similarity_errors()
    assert np.min(np.linalg.norm(errors, axis=1)) > 0.5
    vertical = errors[:, 2]
    assert np.all(vertical > 0.0) or np.all(vertical < 0.0)


def test_exact_priors_recover_the_truth() -> None:
    """With exact data, control points and camera centers restore every observed point and k1."""
    block = _domed_block(pixel_deviation=0.0, position_deviation=0.0)
    result = block.adjusted(block.priors(True, True))
    truth = block.scene.truth
    view_counts = np.bincount(
        block.observations.point_indices, minlength=truth.point_count
    )
    observed = np.flatnonzero(view_counts >= 2)
    np.testing.assert_allclose(
        result.reconstruction.points[observed], truth.points[observed], atol=1e-5
    )
    parameters = result.reconstruction.intrinsics[0].camera_model.parameters
    np.testing.assert_allclose(parameters[5:6], -0.05, atol=1e-7)
    assert result.gauge_dimension == 0


@pytest.mark.parametrize(
    ("is_camera_centers_used", "is_control_points_used", "tolerance"),
    [(True, True, 0.15), (False, True, 0.3), (True, False, 0.45)],
    ids=["both", "control-points", "camera-centers"],
)
def test_priors_remove_the_dome(
    noisy_block: DomedBlock,
    is_camera_centers_used: bool,
    is_control_points_used: bool,
    tolerance: float,
) -> None:
    """
    Each kind of prior removes the dome, together most of all.

    With control points alone they fix the world frame; camera centers alone
    fix it as well, from the GNSS positions of the images, without any marker.
    """
    result = noisy_block.adjusted(
        noisy_block.priors(is_camera_centers_used, is_control_points_used)
    )
    assert result.gauge_dimension == 0
    residuals = result.control_point_residuals
    assert residuals is not None
    check_distances = residuals.distances[-len(noisy_block.scene.check_indices) :]
    assert np.all(np.isfinite(check_distances))
    before = np.linalg.norm(noisy_block.similarity_errors(), axis=1)
    assert np.max(check_distances) < tolerance < 0.5 < np.min(before)
