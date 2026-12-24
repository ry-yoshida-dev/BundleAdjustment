"""Tests for BundleAdjuster.adjust."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import SingleExtrinsic
from handedness_rotation import SingleHandedRotation
from rotation import Quaternion, RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    Observations,
    ParameterMask,
    Reconstruction,
    TerminationReason,
)

from .conftest import RIGHT, Scene, perturbed


def _intrinsic_parameters(
    reconstruction: Reconstruction[RotationMatrix],
) -> list[FloatArray]:
    return [
        intrinsic.camera_model.parameters for intrinsic in reconstruction.intrinsics
    ]


def _largest_difference(first: FloatArray, second: FloatArray) -> float:
    return float(np.linalg.norm((first - second).ravel(), ord=np.inf))


class TestConvergence:
    def test_recovers_the_truth(self, scene: Scene) -> None:
        """With exact observations and a fixed gauge, the true scene is recovered."""
        start = perturbed(scene, seed=1)
        result = BundleAdjuster().adjust(start, scene.observations, scene.mask)
        assert result.termination_reason.is_converged
        assert result.initial_cost > 1.0
        assert result.final_cost < 1e-12
        assert np.all(result.is_used)
        np.testing.assert_allclose(result.residuals, 0.0, atol=1e-6)
        np.testing.assert_allclose(
            result.reconstruction.points, scene.truth.points, atol=1e-6
        )
        for extrinsic, true_extrinsic in zip(
            result.reconstruction.extrinsics, scene.truth.extrinsics, strict=True
        ):
            np.testing.assert_allclose(
                extrinsic.matrix_3x4, true_extrinsic.matrix_3x4, atol=1e-6
            )
        for parameters, true_parameters in zip(
            _intrinsic_parameters(result.reconstruction),
            _intrinsic_parameters(scene.truth),
            strict=True,
        ):
            np.testing.assert_allclose(
                parameters, true_parameters, rtol=1e-6, atol=1e-6
            )

    def test_fixed_parameters_do_not_move(self, scene: Scene) -> None:
        """Fixed poses, center coordinates, intrinsic parameters, and points keep their values."""
        start = perturbed(scene, seed=2)
        mask = ParameterMask.create(
            start,
            fixed_poses=[0],
            fixed_rotations=[3],
            fixed_center_coordinates={1: [0, 2]},
            fixed_intrinsics=[0],
            fixed_intrinsic_parameters={1: ["cx", "k1"]},
            fixed_points=[5, 7],
        )
        result = BundleAdjuster(max_iterations=5).adjust(
            start, scene.observations, mask
        )
        refined = result.reconstruction
        np.testing.assert_allclose(
            refined.extrinsics[0].matrix_3x4, start.extrinsics[0].matrix_3x4, atol=1e-12
        )
        np.testing.assert_allclose(
            refined.extrinsics[3].rotation_matrix,
            start.extrinsics[3].rotation_matrix,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            refined.extrinsics[1].camera_center[[0, 2]],
            start.extrinsics[1].camera_center[[0, 2]],
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            _intrinsic_parameters(refined)[0], _intrinsic_parameters(start)[0]
        )
        names = refined.intrinsics[1].camera_model.parameter_names()
        for name in ("cx", "k1"):
            index = names.index(name)
            assert (
                _intrinsic_parameters(refined)[1][index]
                == _intrinsic_parameters(start)[1][index]
            )
        np.testing.assert_array_equal(refined.points[[5, 7]], start.points[[5, 7]])
        assert result.final_cost < result.initial_cost

    def test_keeps_rotation_representations(self, scene: Scene) -> None:
        """Extrinsics given as quaternions come back as quaternions."""
        extrinsics = [
            SingleExtrinsic(
                rotation=SingleHandedRotation(
                    rotation=Quaternion.from_rotation(
                        RotationMatrix(value=extrinsic.rotation_matrix)
                    ),
                    coordinate_handedness=RIGHT,
                ),
                translation=extrinsic.translation,
            )
            for extrinsic in perturbed(scene, seed=3).extrinsics
        ]
        start = Reconstruction(
            intrinsics=scene.truth.intrinsics,
            extrinsics=extrinsics,
            intrinsic_indices=scene.truth.intrinsic_indices,
            points=scene.truth.points,
        )
        result = BundleAdjuster().adjust(start, scene.observations, scene.mask)
        assert all(
            isinstance(extrinsic.rotation.rotation, Quaternion)
            for extrinsic in result.reconstruction.extrinsics
        )
        assert result.final_cost < 1e-12

    def test_iteration_limit(self, scene: Scene) -> None:
        result = BundleAdjuster(max_iterations=1).adjust(
            perturbed(scene, seed=4), scene.observations, scene.mask
        )
        assert result.termination_reason is TerminationReason.MAX_ITERATIONS
        assert result.iteration_count == 1
        assert not result.termination_reason.is_converged

    def test_exact_start_stops_at_once(self, scene: Scene) -> None:
        """At the true scene the solver stops within one negligible step."""
        result = BundleAdjuster().adjust(scene.truth, scene.observations, scene.mask)
        assert result.termination_reason.is_converged
        assert result.iteration_count <= 1
        np.testing.assert_allclose(
            result.reconstruction.points, scene.truth.points, atol=1e-12
        )

    def test_gradient_tolerance_is_reached_at_a_minimum(self, scene: Scene) -> None:
        """A loose gradient tolerance stops at the true scene before any step."""
        result = BundleAdjuster(gradient_tolerance=1e-6).adjust(
            scene.truth, scene.observations, scene.mask
        )
        assert result.termination_reason is TerminationReason.GRADIENT_TOLERANCE
        assert result.iteration_count == 0


class TestObservations:
    def test_robust_loss_resists_outliers(self, scene: Scene) -> None:
        """A Cauchy loss recovers the points despite gross errors in some pixels."""
        generator = np.random.default_rng(5)
        pixels = np.array(scene.observations.pixels)
        corrupted = generator.choice(len(pixels), size=len(pixels) // 20, replace=False)
        pixels[corrupted] += generator.uniform(30.0, 60.0, (len(corrupted), 2))
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        start = perturbed(scene, seed=6, scale=0.01)
        plain = BundleAdjuster().adjust(start, observations, scene.mask)
        robust = BundleAdjuster(loss=CauchyLoss(scale=2.0)).adjust(
            start, observations, scene.mask
        )
        plain_error = _largest_difference(
            plain.reconstruction.points, scene.truth.points
        )
        robust_error = _largest_difference(
            robust.reconstruction.points, scene.truth.points
        )
        assert robust_error < 0.01 * plain_error
        assert robust_error < 5e-3

    def test_invalid_observations_are_left_out(self, scene: Scene) -> None:
        """An observation of a point behind its camera takes no part."""
        truth = scene.truth
        behind = truth.extrinsics[0].camera_center * 1.5
        points = np.concatenate([truth.points, behind[np.newaxis]])
        reconstruction = Reconstruction(
            intrinsics=truth.intrinsics,
            extrinsics=truth.extrinsics,
            intrinsic_indices=truth.intrinsic_indices,
            points=points,
        )
        extra = len(points) - 1
        observations = Observations.isotropic(
            np.append(scene.observations.image_indices, 0),
            np.append(scene.observations.point_indices, extra),
            np.concatenate([scene.observations.pixels, [[320.0, 240.0]]]),
        )
        mask = ParameterMask.fixing_gauge(
            reconstruction, fixed_intrinsics=[0, 1], fixed_points=[extra]
        )
        result = BundleAdjuster().adjust(reconstruction, observations, mask)
        expected = np.ones(observations.count, dtype=np.bool_)
        expected[-1] = False
        np.testing.assert_array_equal(result.is_used, expected)
        assert np.all(np.isnan(result.residuals[-1:]))
        assert result.final_cost < 1e-12

    def test_rejects_mismatched_inputs(self, scene: Scene) -> None:
        observations = Observations.isotropic([99], [0], [[0.0, 0.0]])
        with pytest.raises(ValueError, match="image indices"):
            _ = BundleAdjuster().adjust(scene.truth, observations)
        smaller = ParameterMask.create(
            Reconstruction(
                intrinsics=scene.truth.intrinsics,
                extrinsics=scene.truth.extrinsics,
                intrinsic_indices=scene.truth.intrinsic_indices,
                points=scene.truth.points[:3],
            )
        )
        with pytest.raises(ValueError, match="points"):
            _ = BundleAdjuster().adjust(scene.truth, scene.observations, smaller)


class TestSettings:
    @pytest.mark.parametrize(
        "build",
        [
            lambda: BundleAdjuster(max_iterations=0),
            lambda: BundleAdjuster(chunk_entries=0),
            lambda: BundleAdjuster(function_tolerance=-1.0),
            lambda: BundleAdjuster(gradient_tolerance=float("nan")),
            lambda: BundleAdjuster(initial_damping=0.0),
            lambda: BundleAdjuster(relative_step=-1e-6),
        ],
    )
    def test_rejects_invalid_settings(
        self, build: Callable[[], BundleAdjuster]
    ) -> None:
        with pytest.raises(ValueError, match="Invalid"):
            _ = build()

    def test_small_chunks_give_the_same_result(self, scene: Scene) -> None:
        """Bounding the memory per chunk does not change the solution."""
        start = perturbed(scene, seed=7)
        default = BundleAdjuster(max_iterations=3).adjust(
            start, scene.observations, scene.mask
        )
        chunked = BundleAdjuster(max_iterations=3, chunk_entries=1000).adjust(
            start, scene.observations, scene.mask
        )
        np.testing.assert_allclose(
            chunked.reconstruction.points, default.reconstruction.points, atol=1e-10
        )
