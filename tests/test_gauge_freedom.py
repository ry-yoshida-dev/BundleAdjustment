"""Tests for the gauge freedom left by fixed parameters and priors."""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    CameraOrientationPriors,
    ControlPointRole,
    ControlPoints,
    Observations,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    TerminationReason,
)
from bundle_adjustment.solver import GaugeFreedom

from .conftest import (
    FIXED_DISTORTION,
    Scene,
    camera_centers,
    largest_magnitude,
    make_scene,
)
from .dense_reference import dense_problem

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


def _peak_megabytes(run: Callable[[], object]) -> float:
    """Return the peak memory, in MiB, that ``run`` allocates through Python and NumPy."""
    tracemalloc.start()
    try:
        _ = run()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def test_unobserved_fixed_points_leave_the_gauge_free(scene: Scene) -> None:
    observations = scene.observations
    is_kept = np.not_equal(observations.point_indices, 0)
    unobserved = Observations(
        image_indices=observations.image_indices[is_kept],
        point_indices=observations.point_indices[is_kept],
        pixels=observations.pixels[is_kept],
    )
    mask = ParameterMask.create(
        scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS, fixed_points=[0]
    )
    result = BundleAdjuster().adjust(scene.truth, unobserved, mask)
    assert result.gauge_dimension == 7


class TestScaling:
    """The gauge analysis stays linear in the number of constraints."""

    def test_many_camera_center_priors(self) -> None:
        scene = make_scene(image_count=8, point_count=30, seed=0)
        images = np.arange(6000) % 8
        priors = Priors(
            camera_centers=CameraCenterPriors(
                image_indices=images,
                measurements=PositionMeasurements.isotropic(
                    camera_centers(scene.truth)[images], 0.01
                ),
            )
        )
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        peak = _peak_megabytes(
            lambda: adjuster.adjust(scene.truth, scene.observations, mask, priors)
        )
        # A full singular value decomposition of the 18000 prior rows took 5 GB.
        assert peak < 64.0

    def test_check_point_in_a_large_scene(self) -> None:
        scene = make_scene(image_count=8, point_count=3000, seed=0)
        priors = Priors(
            control_points=ControlPoints(
                point_indices=np.array([5]),
                measurements=PositionMeasurements.isotropic(
                    scene.truth.points[[5]], 0.01
                ),
                roles=[ControlPointRole.CHECK],
            )
        )
        adjuster = BundleAdjuster()
        peak = _peak_megabytes(
            lambda: adjuster.adjust(scene.truth, scene.observations, scene.mask, priors)
        )
        # The triangulation fixes the other 2999 points, which took 1.3 GB.
        assert peak < 256.0


class TestUnobservedImages:
    """Images without valid observations do not hold the scene."""

    @staticmethod
    def _without_images(scene: Scene, images: list[int]) -> Observations:
        observations = scene.observations
        rows = np.flatnonzero(~np.isin(observations.image_indices, images))
        return Observations.isotropic(
            observations.image_indices[rows],
            observations.point_indices[rows],
            observations.pixels[rows],
        )

    def test_fixed_pose_of_an_unobserved_image_leaves_the_gauge(
        self, scene: Scene
    ) -> None:
        """The fixed pose of image 0 constrains nothing once no observation uses it."""
        observations = self._without_images(scene, [0])
        mask = ParameterMask.create(
            scene.truth, fixed_poses=[0], fixed_intrinsic_parameters=FIXED_PARAMETERS
        )
        adjuster = BundleAdjuster()
        assert adjuster.adjust(scene.truth, observations, mask).gauge_dimension == 7
        covariance = adjuster.covariances(scene.truth, observations, mask)
        assert covariance.gauge_dimension == 7
        assert np.all(np.isfinite(covariance.points))
        assert not np.any(covariance.poses[:1])

    def test_priors_of_unobserved_images_leave_the_gauge(self, scene: Scene) -> None:
        """Measured centers place only their own images when nothing observes them."""
        observations = self._without_images(scene, [0, 1, 2])
        result = BundleAdjuster().adjust(
            scene.truth,
            observations,
            _free_mask(scene),
            _camera_priors(scene, [0, 1, 2]),
        )
        assert result.gauge_dimension == 7

    @pytest.mark.parametrize(
        ("observed", "is_biased", "dimension"),
        [([], False, 10), ([0], False, 7), ([0, 1], False, 4), ([0, 1], True, 7)],
    )
    def test_free_poses_of_unobserved_images_follow_the_lever_arm(
        self, observed: list[int], is_biased: bool, dimension: int
    ) -> None:
        """Images 7 and 8 have measured poses, which tie nothing to the observed scene."""
        scene = make_scene(image_count=9, point_count=40, seed=3)
        truth = scene.truth
        observations = self._without_images(scene, [7, 8])
        images = np.array([*observed, 7, 8], dtype=np.int64)
        rotations = np.stack([pose.rotation_matrix for pose in truth.extrinsics])
        lever_arm = np.array([0.1, -0.2, 0.3])
        centers = CameraCenterPriors(
            image_indices=images,
            measurements=PositionMeasurements.isotropic(
                camera_centers(truth)[images] + lever_arm @ rotations[images], 0.01
            ),
            lever_arms=lever_arm,
            is_lever_arm_estimated=True,
            bias_indices=np.zeros(len(images), dtype=np.int64) if is_biased else None,
        )
        orientations = CameraOrientationPriors.per_axis(
            [7, 8], rotations[[7, 8]], [0.01, 0.01, 0.01]
        )
        mask = _free_mask(scene)
        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            truth,
            observations,
            mask,
            priors=Priors(camera_centers=centers, camera_orientations=orientations),
        )
        assert covariance.gauge_dimension == dimension
        dense = dense_problem(
            adjuster,
            truth,
            observations,
            mask,
            centers,
            orientation_priors=orientations,
        )
        layout = dense.context.layout
        columns = np.concatenate(
            [
                layout.free_positions,
                np.ravel(layout.auxiliary_positions),
                np.arange(dense.system_size, len(dense.jacobian.T)),
            ]
        )
        inverse = np.linalg.pinv(dense.jacobian[:, columns], rcond=1e-10)
        count = len(layout.free_positions)
        expected = (inverse @ inverse.T)[:count, :count]
        np.testing.assert_allclose(
            covariance.camera_parameters,
            expected,
            atol=1e-8 * largest_magnitude(expected),
        )

    def test_priors_alone_determine_the_cameras(self, scene: Scene) -> None:
        """Without any observation the scene is the cameras, which their priors hold."""
        observations = self._without_images(scene, list(range(8)))
        result = BundleAdjuster().adjust(
            scene.truth,
            observations,
            _free_mask(scene),
            _camera_priors(scene, [0, 1, 2]),
        )
        assert result.gauge_dimension == 0


class TestScaleOfTheWorld:
    """The unit of the world, and points far away, do not change what holds the scene."""

    @pytest.mark.parametrize("scale", [1e-8, 1e7])
    @pytest.mark.parametrize("is_board", [False, True], ids=["gauge", "board"])
    def test_covariances_scale_with_the_scene(
        self, scene: Scene, scale: float, is_board: bool
    ) -> None:
        def standard_deviations(truth: Reconstruction[RotationMatrix]) -> FloatArray:
            mask = (
                ParameterMask.create(
                    truth,
                    fixed_intrinsic_parameters=FIXED_PARAMETERS,
                    fixed_points=range(truth.point_count),
                )
                if is_board
                else scene.mask
            )
            covariance = BundleAdjuster().covariances(truth, scene.observations, mask)
            assert covariance.gauge_dimension == 0
            return np.sqrt(np.diagonal(covariance.poses, axis1=1, axis2=2))

        moved = scene.truth.transformed(np.eye(3), scale, np.zeros(3))
        units = np.array([1.0, 1.0, 1.0, scale, scale, scale])
        np.testing.assert_allclose(
            standard_deviations(moved) / units,
            standard_deviations(scene.truth),
            rtol=1e-6,
        )

    @pytest.mark.parametrize("scale", [1e-8, 1e7])
    def test_free_directions_change_no_projection(
        self, scene: Scene, scale: float
    ) -> None:
        truth = scene.truth.transformed(np.eye(3), scale, np.zeros(3))
        adjuster = BundleAdjuster()
        dense = dense_problem(adjuster, truth, scene.observations, _free_mask(scene))
        gauge = GaugeFreedom.create(
            dense.state,
            dense.context.layout,
            dense.problem.structure,
            dense.context,
            adjuster.gauge_rank_tolerance,
            adjuster.gauge_determined_tolerance,
        )
        assert gauge.dimension == 7
        basis = np.concatenate(
            [gauge.camera_basis, gauge.point_basis.reshape(-1, gauge.dimension)]
        )
        columns = np.linalg.norm(dense.jacobian, axis=0)
        motions = np.linalg.norm(basis * columns[:, np.newaxis], axis=0)
        assert largest_magnitude((dense.jacobian @ basis) / motions) < 1e-9

    def test_a_point_far_away_does_not_free_the_scene(self, scene: Scene) -> None:
        truth = scene.truth
        points = np.array(truth.points)
        points[0] = [1e9, 3e8, 1e8]
        far = Reconstruction(
            intrinsics=truth.intrinsics,
            extrinsics=truth.extrinsics,
            intrinsic_indices=truth.intrinsic_indices,
            points=points,
        )
        covariance = BundleAdjuster().covariances(far, scene.observations, scene.mask)
        assert covariance.gauge_dimension == 0
