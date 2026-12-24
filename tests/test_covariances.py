"""Tests for BundleAdjuster.covariances."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray

from bundle_adjustment import BundleAdjuster, Observations, ParameterMask
from bundle_adjustment.solver import BundleState, ParameterLayout

from .conftest import Scene, make_scene


def _dense_covariance(scene: Scene) -> tuple[FloatArray, int]:
    """Invert JᵀJ of central differences of all residuals in the free parameters."""
    layout = ParameterLayout.from_mask(scene.mask)
    state = BundleState.from_reconstruction(scene.truth)
    camera_count = layout.camera_parameter_count
    free_points = np.flatnonzero(scene.mask.points)

    def residuals(vector: FloatArray) -> FloatArray:
        point_step = np.zeros_like(state.points)
        point_step[free_points] = vector[camera_count:].reshape(-1, 3)
        stepped = state.stepped(layout, vector[:camera_count], point_step)
        assert stepped is not None
        pixels, _ = stepped.project(scene.observations)
        return (pixels - scene.observations.pixels).ravel()

    size = camera_count + 3 * len(free_points)
    columns: list[FloatArray] = []
    for index in range(size):
        offset = np.zeros(size)
        offset[index] = 1e-6
        columns.append((residuals(offset) - residuals(-offset)) / 2e-6)
    jacobian = np.stack(columns, axis=1)
    return np.linalg.inv(jacobian.T @ jacobian), camera_count


class TestCovariances:
    def test_matches_the_dense_inverse(self, scene: Scene) -> None:
        """Eliminating the points gives the blocks of the full inverse normal matrix."""
        dense, camera_count = _dense_covariance(scene)
        covariance = BundleAdjuster().covariances(
            scene.truth, scene.observations, scene.mask
        )
        scale = float(np.linalg.norm(dense.ravel(), ord=np.inf))
        np.testing.assert_allclose(
            covariance.camera_parameters,
            dense[:camera_count, :camera_count],
            atol=1e-5 * scale,
        )
        point_blocks = np.stack(
            [
                dense[
                    camera_count + 3 * index : camera_count + 3 * index + 3,
                    camera_count + 3 * index : camera_count + 3 * index + 3,
                ]
                for index in range(scene.truth.point_count)
            ]
        )
        np.testing.assert_allclose(covariance.points, point_blocks, atol=1e-5 * scale)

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

    def test_free_gauge_still_gives_finite_covariances(self, scene: Scene) -> None:
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        covariance = BundleAdjuster().covariances(scene.truth, scene.observations, mask)
        assert np.all(np.isfinite(covariance.camera_parameters))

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
