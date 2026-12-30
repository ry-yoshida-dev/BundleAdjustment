"""Tests for BundleAdjuster.adjust."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import DerivativeMethod, SingleExtrinsic
from handedness_rotation import SingleHandedRotation
from rotation import Quaternion, RotationMatrix, RotationVectors

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    InvalidObservationPolicy,
    LinearSolver,
    Observations,
    ParameterMask,
    Preconditioner,
    Reconstruction,
    TerminationReason,
)
from bundle_adjustment.solver import ParameterLayout

from .conftest import RIGHT, Scene, make_scene, perturbed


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

    def test_gradient_tolerance_is_relative_to_the_start(self, scene: Scene) -> None:
        """The gradient tolerance stops once the gradient shrinks by its factor."""
        result = BundleAdjuster(
            gradient_tolerance=1e-4, function_tolerance=0.0, parameter_tolerance=0.0
        ).adjust(perturbed(scene, seed=4), scene.observations, scene.mask)
        assert result.termination_reason is TerminationReason.GRADIENT_TOLERANCE
        assert result.iteration_count > 0

    @pytest.mark.parametrize(("seed", "scale"), [(13, 2.0), (28, 1.5)])
    def test_steep_start_does_not_end_at_a_high_cost(
        self, seed: int, scale: float
    ) -> None:
        """A gradient far below that of points beside a camera plane is no convergence yet."""
        scene = make_scene(image_count=4, point_count=15, seed=seed)
        mask = ParameterMask.fixing_gauge(scene.truth, fixed_intrinsics=[0, 1])
        start = perturbed(
            Scene(scene.truth, scene.observations, mask), seed=seed, scale=scale
        )
        adjuster = BundleAdjuster()
        result = adjuster.adjust(start, scene.observations, mask)
        assert result.termination_reason.is_converged
        again = adjuster.adjust(result.reconstruction, scene.observations, mask)
        assert result.final_cost < 1.01 * again.final_cost + 1e-6

    def test_default_tolerances_stop_early(self, scene: Scene) -> None:
        """The Ceres-like defaults converge in a few iterations, not at the limit."""
        result = BundleAdjuster().adjust(
            perturbed(scene, seed=8), scene.observations, scene.mask
        )
        assert result.termination_reason.is_converged
        assert result.iteration_count < 20

    @pytest.mark.parametrize("linear_solver", list(LinearSolver))
    def test_noisy_pixels(self, linear_solver: LinearSolver) -> None:
        """With noise of the stated deviation the final cost is near half the redundancy."""
        scene = make_scene(image_count=10, point_count=60, seed=11)
        generator = np.random.default_rng(12)
        pixels = scene.observations.pixels + generator.normal(
            0.0, 0.5, scene.observations.pixels.shape
        )
        observations = Observations.isotropic(
            scene.observations.image_indices,
            scene.observations.point_indices,
            pixels,
            standard_deviation=0.5,
        )
        result = BundleAdjuster(linear_solver=linear_solver).adjust(
            perturbed(scene, seed=13), observations, scene.mask
        )
        assert result.termination_reason.is_converged
        redundancy = (
            2 * observations.count
            - ParameterLayout.from_mask(scene.mask).camera_parameter_count
            - 3 * scene.truth.point_count
        )
        assert result.final_cost == pytest.approx(0.5 * redundancy, rel=0.15)


class TestLinearSolvers:
    @pytest.mark.parametrize("preconditioner", list(Preconditioner))
    def test_iterative_reaches_the_dense_solution(
        self, scene: Scene, preconditioner: Preconditioner
    ) -> None:
        """Both linear solvers converge to the same minimum."""
        # The default gradient tolerance stops the inexact iterative steps while
        # the points still differ by about 1e-7, an amount that varies with the
        # platform's rounding; a negligible one lets both run to the minimum.
        start = perturbed(scene, seed=14)
        dense = BundleAdjuster(
            function_tolerance=1e-14,
            parameter_tolerance=1e-14,
            gradient_tolerance=1e-20,
        ).adjust(start, scene.observations, scene.mask)
        iterative = BundleAdjuster(
            function_tolerance=1e-14,
            parameter_tolerance=1e-14,
            gradient_tolerance=1e-20,
            linear_solver=LinearSolver.ITERATIVE_SCHUR,
            preconditioner=preconditioner,
        ).adjust(start, scene.observations, scene.mask)
        assert iterative.termination_reason.is_converged
        np.testing.assert_allclose(
            iterative.reconstruction.points, dense.reconstruction.points, atol=1e-10
        )

    def test_central_differences_reach_the_same_minimum(self, scene: Scene) -> None:
        start = perturbed(scene, seed=15)
        analytic = BundleAdjuster().adjust(start, scene.observations, scene.mask)
        numeric = BundleAdjuster(
            derivative_method=DerivativeMethod.CENTRAL_DIFFERENCE
        ).adjust(start, scene.observations, scene.mask)
        np.testing.assert_allclose(
            numeric.reconstruction.points, analytic.reconstruction.points, atol=1e-6
        )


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

    @staticmethod
    def _crossing_scene(
        scene: Scene,
    ) -> tuple[Reconstruction[RotationMatrix], Observations, ParameterMask]:
        """
        Return a start where one point lies in front of image 0 and the truth behind it.

        Seven images see the point at its true position behind image 0 and pull
        it there along image 0's optical axis, which makes image 0's observation
        invalid midway.
        """
        truth = scene.truth
        camera = truth.extrinsics[0]
        axis = cast(FloatArray, camera.rotation_matrix[2])
        behind = camera.camera_center - 0.3 * axis
        front = camera.camera_center + 0.3 * axis
        start = perturbed(scene, seed=1, scale=0.02)
        reconstruction = Reconstruction(
            intrinsics=start.intrinsics,
            extrinsics=start.extrinsics,
            intrinsic_indices=start.intrinsic_indices,
            points=np.concatenate([start.points, front[np.newaxis]]),
        )
        extra = truth.point_count
        images = np.arange(1, truth.image_count)
        pixels = [
            truth.camera(image).project(behind[np.newaxis]).pixels
            for image in range(1, truth.image_count)
        ]
        pixels.append(reconstruction.camera(0).project(front[np.newaxis]).pixels)
        observations = Observations.isotropic(
            np.concatenate([scene.observations.image_indices, images, [0]]),
            np.concatenate(
                [scene.observations.point_indices, np.full(len(images) + 1, extra)]
            ),
            np.concatenate([scene.observations.pixels, np.concatenate(pixels)]),
        )
        mask = replace(scene.mask, points=np.ones(extra + 1, dtype=np.bool_))
        return reconstruction, observations, mask

    def test_crossing_a_camera_plane_does_not_stall(self, scene: Scene) -> None:
        """The observation that becomes invalid is deactivated and the rest converges."""
        start, observations, mask = self._crossing_scene(scene)
        result = BundleAdjuster().adjust(start, observations, mask)
        expected = np.zeros(observations.count, dtype=np.bool_)
        expected[-1] = True
        np.testing.assert_array_equal(result.is_deactivated, expected)
        np.testing.assert_array_equal(result.is_used, ~expected)
        assert result.termination_reason.is_converged
        assert result.final_cost < 1e-10
        np.testing.assert_allclose(
            result.reconstruction.points[:-1], scene.truth.points, atol=1e-6
        )
        assert np.all(np.isnan(result.residuals[-1:]))

    def test_rejecting_steps_stalls(self, scene: Scene) -> None:
        """Rejecting every step that invalidates an observation stops short of the truth."""
        start, observations, mask = self._crossing_scene(scene)
        result = BundleAdjuster(
            invalid_observation_policy=InvalidObservationPolicy.REJECT_STEP
        ).adjust(start, observations, mask)
        assert not np.any(result.is_deactivated)
        assert result.final_cost > 1.0

    def test_steps_that_lose_observations_are_no_convergence(self) -> None:
        """Steps shortened until no observation is lost do not end as converged."""
        scene = make_scene(image_count=4, point_count=15, seed=39)
        mask = ParameterMask.fixing_gauge(scene.truth, fixed_intrinsics=[0, 1])
        start = perturbed(
            Scene(scene.truth, scene.observations, mask), seed=39, scale=1.0
        )
        pixels = scene.observations.pixels.copy()
        pixels[::7] += 150.0
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        result = BundleAdjuster(
            invalid_observation_policy=InvalidObservationPolicy.REJECT_STEP
        ).adjust(start, observations, mask)
        assert result.termination_reason is TerminationReason.NO_PROGRESS
        freed = BundleAdjuster().adjust(result.reconstruction, observations, mask)
        assert np.any(freed.is_deactivated)

    @staticmethod
    def _resection(
        rotation_vector: list[float], center: list[float]
    ) -> tuple[Reconstruction[RotationMatrix], Observations, ParameterMask]:
        """Return a scene whose third camera, turned and moved, is the only free part."""
        scene = make_scene(image_count=3, point_count=8, seed=0, intrinsic_count=1)
        truth = scene.truth
        turn = cast(
            FloatArray,
            RotationVectors(value=np.array([rotation_vector])).rotation_matrix[0],
        )
        rotation = turn @ truth.extrinsics[2].rotation_matrix
        translation = -(rotation @ np.array(center))
        start = Reconstruction(
            intrinsics=truth.intrinsics,
            extrinsics=[
                *truth.extrinsics[:2],
                SingleExtrinsic.from_matrix(
                    np.concatenate([rotation, translation[:, np.newaxis]], axis=1),
                    RotationMatrix,
                    RIGHT,
                ),
            ],
            intrinsic_indices=truth.intrinsic_indices,
            points=truth.points,
        )
        is_third = np.equal(scene.observations.image_indices, 2)
        observations = Observations.isotropic(
            scene.observations.image_indices[is_third],
            scene.observations.point_indices[is_third],
            scene.observations.pixels[is_third],
        )
        mask = ParameterMask.create(
            truth, fixed_poses=[0, 1], fixed_intrinsics=[0], fixed_points=range(8)
        )
        return start, observations, mask

    def test_step_that_loses_every_observation_is_not_convergence(self) -> None:
        """A step that turns the camera away from all points does not end the adjustment."""
        start, observations, mask = self._resection([0.3, 0.2, -2.3], [-0.4, -1.6, 1.4])
        result = BundleAdjuster().adjust(start, observations, mask)
        assert np.all(result.is_used)
        assert result.termination_reason.is_converged
        assert result.final_cost < 1e-6

    def test_start_without_valid_observations_is_reported(self) -> None:
        """A camera that looks away from every point is not reported as converged."""
        start, observations, mask = self._resection([0.0, 3.1, 0.0], [-2.1, -3.7, 4.2])
        result = BundleAdjuster().adjust(start, observations, mask)
        assert not np.any(result.is_used)
        assert result.termination_reason is TerminationReason.NO_VALID_OBSERVATIONS
        assert not result.termination_reason.is_converged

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
            lambda: BundleAdjuster(max_linear_iterations=0),
            lambda: BundleAdjuster(forcing_tolerance=1.0),
            lambda: BundleAdjuster(min_gain_ratio=-0.1),
            lambda: BundleAdjuster(max_deactivated_fraction=0.0),
            lambda: BundleAdjuster(gauge_rank_tolerance=0.0),
            lambda: BundleAdjuster(covariance_rank_tolerance=float("inf")),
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
