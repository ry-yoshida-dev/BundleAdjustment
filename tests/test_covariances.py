"""Tests for BundleAdjuster.covariances."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    CauchyLoss,
    Observations,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    RobustLoss,
    TrivialLoss,
)
from bundle_adjustment.solver import ParameterLayout

from .conftest import (
    Scene,
    antenna_positions,
    largest_magnitude,
    make_scene,
    perturbed,
)
from .dense_reference import dense_problem


def _dense_inverse(
    adjuster: BundleAdjuster,
    reconstruction: Reconstruction[RotationMatrix],
    observations: Observations,
    mask: ParameterMask,
    gauge_dimension: int,
    camera_center_priors: CameraCenterPriors | None = None,
) -> tuple[FloatArray, FloatArray]:
    """
    Return the free camera and point blocks of the dense (pseudo-)inverse of J̃ᵀJ̃.

    The camera block holds the free camera parameters, then the lever arm when it
    is estimated. The pseudo-inverse drops exactly the ``gauge_dimension``
    smallest eigenvalues.
    """
    dense = dense_problem(
        adjuster, reconstruction, observations, mask, camera_center_priors
    )
    layout = dense.context.layout
    size = dense.system_size
    point_columns = 3 * dense.problem.structure.point_count
    columns = np.concatenate(
        [
            layout.free_positions,
            layout.auxiliary_positions.ravel(),
            size + np.arange(point_columns),
        ]
    )
    jacobian = dense.jacobian[:, columns]
    scales = 1.0 / np.linalg.norm(jacobian, axis=0)
    values, vectors = np.linalg.eigh((jacobian * scales).T @ (jacobian * scales))
    kept = slice(gauge_dimension, None)
    scaled_inverse = (vectors[:, kept] / values[kept]) @ vectors[:, kept].T
    if gauge_dimension > 0:
        # The pseudo-inverse in the unscaled metric: project the scaled inverse.
        null = np.linalg.qr(vectors[:, :gauge_dimension] * scales[:, np.newaxis])[0]
        inverse = scales[:, np.newaxis] * scaled_inverse * scales
        projector = np.eye(len(columns)) - null @ null.T
        inverse = projector @ inverse @ projector
    else:
        inverse = scales[:, np.newaxis] * scaled_inverse * scales
    count = layout.camera_parameter_count + layout.auxiliary_positions.size
    point_count = (len(columns) - count) // 3
    points = np.stack(
        [
            inverse[
                count + 3 * index : count + 3 * index + 3,
                count + 3 * index : count + 3 * index + 3,
            ]
            for index in range(point_count)
        ]
    )
    return inverse[:count, :count], points


class TestCovariances:
    @pytest.mark.parametrize(
        "loss", [TrivialLoss(), CauchyLoss(scale=2.0)], ids=["trivial", "cauchy"]
    )
    def test_matches_the_dense_inverse(self, loss: RobustLoss) -> None:
        """With a fixed gauge, the blocks equal those of the dense inverse of J̃ᵀJ̃."""
        scene = make_scene(image_count=9, point_count=30, seed=7, intrinsic_count=3)
        start = perturbed(scene, seed=8, scale=0.02)
        adjuster = BundleAdjuster(loss=loss)
        camera, points = _dense_inverse(
            adjuster, start, scene.observations, scene.mask, gauge_dimension=0
        )
        covariance = adjuster.covariances(start, scene.observations, scene.mask)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera,
            rtol=1e-7,
            atol=1e-9 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-7, atol=1e-9 * largest_magnitude(points)
        )

    def test_free_gauge_gives_the_pseudo_inverse(self) -> None:
        """Without a fixed gauge, exactly seven directions are removed: the Moore-Penrose inverse."""
        scene = make_scene(image_count=8, point_count=30, seed=9)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[1])
        adjuster = BundleAdjuster()
        camera, points = _dense_inverse(
            adjuster, scene.truth, scene.observations, mask, gauge_dimension=7
        )
        covariance = adjuster.covariances(scene.truth, scene.observations, mask)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera,
            rtol=1e-6,
            atol=1e-8 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-6, atol=1e-8 * largest_magnitude(points)
        )

    def test_partial_gauge(self) -> None:
        """Fixing one pose leaves the scale free: one direction is removed."""
        scene = make_scene(image_count=8, point_count=30, seed=10)
        mask = ParameterMask.create(
            scene.truth, fixed_poses=[0], fixed_intrinsics=[0, 1]
        )
        adjuster = BundleAdjuster()
        camera, points = _dense_inverse(
            adjuster, scene.truth, scene.observations, mask, gauge_dimension=1
        )
        covariance = adjuster.covariances(scene.truth, scene.observations, mask)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera,
            rtol=1e-6,
            atol=1e-8 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-6, atol=1e-8 * largest_magnitude(points)
        )

    def test_blocks_and_fixed_entries(self, scene: Scene) -> None:
        """Fixed parameters have zero covariance; centers are blocks of the poses."""
        covariance = BundleAdjuster().covariances(
            scene.truth, scene.observations, scene.mask
        )
        assert covariance.poses.shape == (8, 6, 6)
        np.testing.assert_array_equal(covariance.poses[:1], 0.0)
        np.testing.assert_array_equal(
            covariance.camera_centers, covariance.poses[:, 3:, 3:]
        )
        fixed = ~scene.mask.intrinsics[1]
        np.testing.assert_array_equal(covariance.intrinsics[1][fixed], 0.0)
        np.testing.assert_array_equal(covariance.intrinsics[1][:, fixed], 0.0)
        assert np.all(np.linalg.eigvalsh(covariance.points) > 0.0)
        assert covariance.variance_factor == 1.0

    def test_matches_monte_carlo(self) -> None:
        """Refining noisy pixels spreads the points as the covariances predict."""
        scene = make_scene(image_count=6, point_count=20, seed=3)
        mask = ParameterMask.fixing_gauge(scene.truth, fixed_intrinsics=[0, 1])
        covariance = BundleAdjuster().covariances(scene.truth, scene.observations, mask)
        generator = np.random.default_rng(4)
        samples: list[FloatArray] = []
        for _ in range(150):
            pixels = scene.observations.pixels + generator.normal(
                0.0, 1.0, scene.observations.pixels.shape
            )
            observations = Observations.isotropic(
                scene.observations.image_indices,
                scene.observations.point_indices,
                pixels,
            )
            result = BundleAdjuster().adjust(scene.truth, observations, mask)
            samples.append(result.reconstruction.points[:4].ravel())
        spread = np.std(np.stack(samples), axis=0)
        predicted = np.sqrt(
            np.diagonal(covariance.points[:4], axis1=1, axis2=2)
        ).ravel()
        np.testing.assert_allclose(spread, predicted, rtol=0.2)

    def test_variance_factor(self) -> None:
        """Pixel errors twice the stated ones give a variance factor near four."""
        scene = make_scene(image_count=6, point_count=30, seed=5)
        mask = ParameterMask.fixing_gauge(scene.truth, fixed_intrinsics=[0, 1])
        generator = np.random.default_rng(6)
        pixels = scene.observations.pixels + generator.normal(
            0.0, 2.0, scene.observations.pixels.shape
        )
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        result = BundleAdjuster().adjust(scene.truth, observations, mask)
        plain = BundleAdjuster().covariances(result.reconstruction, observations, mask)
        scaled = BundleAdjuster().covariances(
            result.reconstruction, observations, mask, use_variance_factor=True
        )
        assert scaled.variance_factor == pytest.approx(4.0, rel=0.2)
        np.testing.assert_allclose(scaled.points, plain.points * scaled.variance_factor)

    def test_variance_factor_counts_the_gauge(self) -> None:
        """A free gauge does not bias the variance factor: its redundancy adds seven."""
        scene = make_scene(image_count=6, point_count=30, seed=5)
        generator = np.random.default_rng(6)
        pixels = scene.observations.pixels + generator.normal(
            0.0, 2.0, scene.observations.pixels.shape
        )
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        fixed = ParameterMask.fixing_gauge(scene.truth, fixed_intrinsics=[0, 1])
        free = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        result = BundleAdjuster().adjust(scene.truth, observations, fixed)
        fixed_factor = (
            BundleAdjuster()
            .covariances(
                result.reconstruction, observations, fixed, use_variance_factor=True
            )
            .variance_factor
        )
        free_factor = (
            BundleAdjuster()
            .covariances(
                result.reconstruction, observations, free, use_variance_factor=True
            )
            .variance_factor
        )
        assert free_factor == pytest.approx(fixed_factor, rel=1e-6)

    def test_undetermined_parameters_raise(self, scene: Scene) -> None:
        """Freeing a parameter the observations cannot fix is an error, not a guess."""
        mask = ParameterMask.fixing_gauge(scene.truth)
        with pytest.raises(np.linalg.LinAlgError, match="not determined"):
            _ = BundleAdjuster().covariances(scene.truth, scene.observations, mask)

    def test_undetermined_points_are_nan(self, scene: Scene) -> None:
        """A point seen by one image has no covariance; a fixed point has zero."""
        keep = np.not_equal(scene.observations.point_indices, 0) | np.equal(
            scene.observations.image_indices, 0
        )
        observations = Observations.isotropic(
            scene.observations.image_indices[keep],
            scene.observations.point_indices[keep],
            scene.observations.pixels[keep],
        )
        mask = ParameterMask.fixing_gauge(
            scene.truth, fixed_intrinsics=[0, 1], fixed_points=[1]
        )
        covariance = BundleAdjuster().covariances(scene.truth, observations, mask)
        assert np.all(np.isnan(covariance.points[:1]))
        np.testing.assert_array_equal(covariance.points[1:2], 0.0)
        assert np.all(np.isfinite(covariance.points[2:]))


class TestCovariancesWithPriors:
    @staticmethod
    def _priors(
        scene: Scene, images: list[int], is_lever_arm_estimated: bool
    ) -> CameraCenterPriors:
        lever_arm = np.array([0.1, -0.2, 0.05])
        measured = antenna_positions(scene.truth, lever_arm)[images]
        return CameraCenterPriors(
            image_indices=np.array(images),
            measurements=PositionMeasurements(
                positions=measured + 0.01,
                covariances=np.array(
                    [[4e-4, 1e-4, 0.0], [1e-4, 9e-4, 0.0], [0.0, 0.0, 2.5e-3]]
                ),
            ),
            lever_arms=lever_arm,
            is_lever_arm_estimated=is_lever_arm_estimated,
            loss=CauchyLoss(scale=2.8),
        )

    @pytest.mark.parametrize(
        "is_lever_arm_estimated", [False, True], ids=["fixed", "estimated"]
    )
    def test_priors_determine_the_gauge(self, is_lever_arm_estimated: bool) -> None:
        """With priors on every image and no fixed gauge, the dense inverse needs no gauge."""
        scene = make_scene(image_count=8, point_count=30, seed=11, target_spread=1.0)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[1])
        priors = self._priors(scene, list(range(8)), is_lever_arm_estimated)
        adjuster = BundleAdjuster()
        camera, points = _dense_inverse(
            adjuster, scene.truth, scene.observations, mask, 0, priors
        )
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=Priors(camera_centers=priors)
        )
        count = len(covariance.camera_parameters)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera[:count, :count],
            rtol=1e-6,
            atol=1e-8 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-6, atol=1e-8 * largest_magnitude(points)
        )
        if is_lever_arm_estimated:
            assert covariance.lever_arm_poses is not None
            pose_count = 6 * scene.truth.image_count
            expected = (
                camera[count:, :pose_count]
                .reshape(3, scene.truth.image_count, 6)
                .transpose(1, 0, 2)
            )
            np.testing.assert_allclose(
                covariance.lever_arm_poses,
                expected[np.newaxis],
                rtol=1e-6,
                atol=1e-8 * largest_magnitude(camera),
            )
            assert covariance.lever_arms is not None
            np.testing.assert_allclose(
                covariance.lever_arms, camera[np.newaxis, count:, count:], rtol=1e-6
            )
        else:
            np.testing.assert_array_equal(covariance.lever_arms, 0.0)

    def test_undetermined_lever_arm_gives_the_minimum_norm(self) -> None:
        """
        Optical axes that meet let the forward lever arm compensate the scale.

        The combined direction is removed like a gauge, and the covariances are
        the pseudo-inverse of the dense normal matrix.
        """
        scene = make_scene(image_count=8, point_count=30, seed=12)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        priors = self._priors(scene, list(range(8)), is_lever_arm_estimated=True)
        adjuster = BundleAdjuster()
        camera, points = _dense_inverse(
            adjuster, scene.truth, scene.observations, mask, 1, priors
        )
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=Priors(camera_centers=priors)
        )
        assert covariance.gauge_dimension == 1
        count = len(covariance.camera_parameters)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera[:count, :count],
            rtol=1e-5,
            atol=1e-7 * largest_magnitude(camera),
        )
        assert covariance.lever_arms is not None
        np.testing.assert_allclose(
            covariance.lever_arms,
            camera[np.newaxis, count:, count:],
            rtol=1e-5,
            atol=1e-7 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-5, atol=1e-7 * largest_magnitude(points)
        )

    def test_antenna_covariance_matches_monte_carlo(self) -> None:
        """
        Poses, lever arm, and their cross-covariance propagate the antenna position.

        The antenna ``C + Rᵀ l`` of an image has the first-order covariance
        ``J Σ Jᵀ`` over (δ, C, l) with ``J = [Rᵀ [l]×, I, Rᵀ]``, which needs the
        cross-covariance of the lever arm with the pose.
        """
        scene = make_scene(image_count=8, point_count=30, seed=11, target_spread=1.0)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        lever_arm = np.array([0.1, -0.2, 0.05])
        antennas = antenna_positions(scene.truth, lever_arm)
        standard_deviation = 0.02

        def priors(positions: FloatArray) -> Priors:
            return Priors(
                camera_centers=CameraCenterPriors(
                    image_indices=np.arange(8),
                    measurements=PositionMeasurements.isotropic(
                        positions, standard_deviation
                    ),
                    lever_arms=lever_arm,
                    is_lever_arm_estimated=True,
                )
            )

        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=priors(antennas)
        )
        assert covariance.lever_arms is not None
        assert covariance.lever_arm_poses is not None
        image = 3
        rotation = scene.truth.extrinsics[image].rotation_matrix
        cross = np.cross(lever_arm, np.eye(3)).T
        jacobian = np.concatenate([rotation.T @ cross, np.eye(3), rotation.T], axis=1)
        joint = np.zeros((9, 9))
        joint[:6, :6] = covariance.poses[image]
        joint[6:, 6:] = covariance.lever_arms[0]
        cross_block = covariance.lever_arm_poses[0:1, image].reshape(3, 6)
        joint[6:, :6] = cross_block
        joint[:6, 6:] = cross_block.T
        predicted = jacobian @ joint @ jacobian.T
        without_cross = joint.copy()
        without_cross[6:, :6] = 0.0
        without_cross[:6, 6:] = 0.0
        generator = np.random.default_rng(5)
        samples: list[FloatArray] = []
        for _ in range(200):
            observations = Observations.isotropic(
                scene.observations.image_indices,
                scene.observations.point_indices,
                scene.observations.pixels
                + generator.normal(0.0, 1.0, scene.observations.pixels.shape),
            )
            measured = antennas + generator.normal(
                0.0, standard_deviation, antennas.shape
            )
            result = adjuster.adjust(scene.truth, observations, mask, priors(measured))
            assert result.lever_arms is not None
            refined = antenna_positions(
                result.reconstruction, result.lever_arms[0:1].reshape(3)
            )
            samples.append(refined[image : image + 1].reshape(3))
        empirical = np.cov(np.stack(samples), rowvar=False)
        np.testing.assert_allclose(
            np.sqrt(np.diagonal(empirical)), np.sqrt(np.diagonal(predicted)), rtol=0.2
        )
        assert not np.allclose(
            predicted, jacobian @ without_cross @ jacobian.T, rtol=0.2
        )

    def test_two_priors_leave_the_rotation_about_their_line(self) -> None:
        """Two camera centers fix all but the rotation about their line: one direction removed."""
        scene = make_scene(image_count=8, point_count=30, seed=12)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        priors = self._priors(scene, [1, 5], is_lever_arm_estimated=False)
        adjuster = BundleAdjuster()
        camera, points = _dense_inverse(
            adjuster, scene.truth, scene.observations, mask, 1, priors
        )
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=Priors(camera_centers=priors)
        )
        np.testing.assert_allclose(
            covariance.camera_parameters,
            camera,
            rtol=1e-5,
            atol=1e-7 * largest_magnitude(camera),
        )
        np.testing.assert_allclose(
            covariance.points, points, rtol=1e-5, atol=1e-7 * largest_magnitude(points)
        )

    def test_variance_factor_counts_the_priors(self) -> None:
        """The factor is Σ ρ'(s) s over observations and priors over 2 O + 3 K − rank."""
        scene = make_scene(image_count=8, point_count=30, seed=13, target_spread=1.0)
        generator = np.random.default_rng(14)
        observations = Observations.isotropic(
            scene.observations.image_indices,
            scene.observations.point_indices,
            scene.observations.pixels
            + generator.normal(0.0, 1.0, (scene.observations.count, 2)),
        )
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        priors = self._priors(scene, list(range(8)), is_lever_arm_estimated=True)
        adjuster = BundleAdjuster()
        result = adjuster.adjust(
            scene.truth, observations, mask, priors=Priors(camera_centers=priors)
        )
        assert result.lever_arms is not None
        covariance = adjuster.covariances(
            result.reconstruction,
            observations,
            mask,
            priors=result.priors,
            use_variance_factor=True,
        )
        residuals = result.residuals
        prior_residuals = result.camera_center_residuals
        assert prior_residuals is not None
        prior_norms = prior_residuals.squared_norms
        weighted = float(np.sum(residuals**2)) + float(
            np.sum(priors.loss.weights(prior_norms) * prior_norms)
        )
        layout = ParameterLayout.from_mask(mask, is_lever_arm_free=np.array([True]))
        rank = layout.camera_unknown_count + 3 * scene.truth.point_count
        redundancy = 2 * observations.count + 3 * priors.count - rank
        assert covariance.variance_factor == pytest.approx(
            weighted / redundancy, rel=1e-6
        )
