"""Tests for the gauge freedom left by fixed parameters and priors."""

from __future__ import annotations

import numpy as np
import pytest
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    ControlPointRole,
    ControlPoints,
    Observations,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    TerminationReason,
)

from .conftest import FIXED_DISTORTION, Scene, camera_centers

FIXED_PARAMETERS = {0: ["skew"], 1: list(FIXED_DISTORTION)}


def _free_mask(scene: Scene) -> ParameterMask:
    return ParameterMask.create(
        scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
    )


def _camera_priors(scene: Scene, images: list[int]) -> Priors:
    return Priors(
        camera_centers=CameraCenterPriors(
            image_indices=np.array(images),
            measurements=PositionMeasurements.isotropic(
                camera_centers(scene.truth)[images], 0.01
            ),
        )
    )


def _control_points(
    truth: Reconstruction[RotationMatrix], indices: list[int]
) -> Priors:
    return Priors(
        control_points=ControlPoints(
            point_indices=np.array(indices),
            measurements=PositionMeasurements.isotropic(truth.points[indices], 0.01),
            roles=[ControlPointRole.CONTROL] * len(indices),
        )
    )


def _with_collinear_points(scene: Scene) -> Scene:
    """Return the scene with its first three points moved onto one line, observed exactly."""
    truth = scene.truth
    points = np.array(truth.points)
    points[:3] = np.array([[-0.8, -0.6, 0.1], [0.0, 0.0, 0.1], [0.8, 0.6, 0.1]])
    moved = Reconstruction(
        intrinsics=truth.intrinsics,
        extrinsics=truth.extrinsics,
        intrinsic_indices=truth.intrinsic_indices,
        points=points,
    )
    image_indices = scene.observations.image_indices
    point_indices = scene.observations.point_indices
    pixels = np.concatenate(
        [
            moved.camera(index)
            .project(points[point_indices[image_indices == index]])
            .pixels
            for index in range(moved.image_count)
        ]
    )
    return Scene(
        truth=moved,
        observations=Observations.isotropic(image_indices, point_indices, pixels),
        mask=scene.mask,
    )


@pytest.mark.parametrize(
    ("images", "dimension"),
    [([], 7), ([3], 4), ([1, 5], 1), ([0, 3, 6], 0)],
    ids=["none", "one", "two", "three"],
)
def test_camera_center_priors_remove_gauge_directions(
    scene: Scene, images: list[int], dimension: int
) -> None:
    """Each camera center fixes three directions until three not on one line fix all seven."""
    priors = _camera_priors(scene, images) if images else None
    adjuster = BundleAdjuster()
    result = adjuster.adjust(scene.truth, scene.observations, _free_mask(scene), priors)
    assert result.gauge_dimension == dimension
    assert result.termination_reason is not TerminationReason.NO_PROGRESS
    covariance = adjuster.covariances(
        result.reconstruction, scene.observations, _free_mask(scene), priors=priors
    )
    assert covariance.gauge_dimension == dimension


def test_fixed_gauge_has_no_freedom(scene: Scene) -> None:
    result = BundleAdjuster().adjust(scene.truth, scene.observations, scene.mask)
    assert result.gauge_dimension == 0


def test_control_points_on_one_line_leave_the_rotation_about_it(scene: Scene) -> None:
    collinear = _with_collinear_points(scene)
    adjuster = BundleAdjuster()
    on_line = adjuster.adjust(
        collinear.truth,
        collinear.observations,
        _free_mask(collinear),
        _control_points(collinear.truth, [0, 1, 2]),
    )
    assert on_line.gauge_dimension == 1
    spread = adjuster.adjust(
        collinear.truth,
        collinear.observations,
        _free_mask(collinear),
        _control_points(collinear.truth, [0, 1, 5]),
    )
    assert spread.gauge_dimension == 0


def test_check_and_fixed_points_count_as_their_roles(scene: Scene) -> None:
    """Check points constrain nothing; fixed points constrain as fixed parameters do."""
    measurements = PositionMeasurements.isotropic(scene.truth.points[[0, 9, 17]], 0.01)
    adjuster = BundleAdjuster()
    for role, dimension in (
        (ControlPointRole.CHECK, 7),
        (ControlPointRole.FIXED, 0),
        (ControlPointRole.CONTROL, 0),
    ):
        priors = Priors(
            control_points=ControlPoints(
                point_indices=np.array([0, 9, 17]),
                measurements=measurements,
                roles=[role] * 3,
            )
        )
        result = adjuster.adjust(
            scene.truth, scene.observations, _free_mask(scene), priors
        )
        assert result.gauge_dimension == dimension
