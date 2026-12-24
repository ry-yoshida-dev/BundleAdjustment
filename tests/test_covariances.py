"""Tests for BundleAdjuster.covariances."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    Observations,
    ParameterMask,
    Reconstruction,
    RobustLoss,
    TrivialLoss,
)
from bundle_adjustment.solver import ParameterLayout

from .conftest import Scene, largest_magnitude, make_scene, perturbed
from .dense_reference import dense_problem


def _dense_inverse(
    adjuster: BundleAdjuster,
    reconstruction: Reconstruction[RotationMatrix],
    observations: Observations,
    mask: ParameterMask,
    gauge_dimension: int,
) -> tuple[FloatArray, FloatArray]:
    """
    Return the free camera and point blocks of the dense (pseudo-)inverse of J̃ᵀJ̃.

    The pseudo-inverse drops exactly the ``gauge_dimension`` smallest eigenvalues.
    """
    dense = dense_problem(adjuster, reconstruction, observations, mask)
    layout = ParameterLayout.from_mask(mask)
    size = dense.system_size
    point_columns = 3 * dense.problem.structure.point_count
    columns = np.concatenate([layout.free_positions, size + np.arange(point_columns)])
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
    count = layout.camera_parameter_count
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
