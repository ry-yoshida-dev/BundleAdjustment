"""Tests for weighted, fixed, and check control points."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    CauchyLoss,
    CheckPointParameters,
    ControlPointRole,
    ControlPoints,
    LinearSolver,
    Observations,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    RobustLoss,
    TrivialLoss,
)
from bundle_adjustment.solver import (
    BundleState,
    ObservationWorldRays,
    ParameterLayout,
    ReducedCameraSystem,
)

from .conftest import (
    FIXED_DISTORTION,
    Scene,
    camera_centers,
    largest_magnitude,
    make_scene,
    perturbed,
    transformed,
)
from .dense_reference import DenseProblem, dense_problem

FIXED_PARAMETERS = {0: ["skew"], 1: list(FIXED_DISTORTION)}
CONTROL = ControlPointRole.CONTROL
FIXED = ControlPointRole.FIXED
CHECK = ControlPointRole.CHECK


def _control_points(
    truth: Reconstruction[RotationMatrix],
    indices: list[int],
    roles: list[ControlPointRole],
    standard_deviation: float = 0.005,
    loss: RobustLoss | None = None,
    offsets: FloatArray | None = None,
) -> ControlPoints:
    """Return control points measured at the true positions, plus optional offsets."""
    positions = truth.points[indices] + (0.0 if offsets is None else offsets)
    return ControlPoints(
        point_indices=np.array(indices),
        measurements=PositionMeasurements.isotropic(positions, standard_deviation),
        roles=roles,
        loss=TrivialLoss() if loss is None else loss,
    )


def _free_mask(scene: Scene) -> ParameterMask:
    return ParameterMask.create(
        scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
    )


def _moved_start(scene: Scene) -> Reconstruction[RotationMatrix]:
    return transformed(
        perturbed(scene, seed=1, scale=0.03),
        np.array([-0.06, 0.04, 0.09]),
        0.9,
        np.array([-0.2, 0.5, 0.1]),
    )


def _control_problem(loss: RobustLoss) -> DenseProblem:
    """Return a disturbed problem with weighted control points, one on a fixed point."""
    scene = make_scene(image_count=9, point_count=30, seed=2, intrinsic_count=3)
    start = perturbed(scene, seed=3, scale=0.2)
    mask = ParameterMask.create(
        start,
        fixed_poses=[0],
        fixed_intrinsic_parameters={0: ["skew"], 1: list(FIXED_DISTORTION)},
        fixed_points=[5],
    )
    generator = np.random.default_rng(4)
    control_points = ControlPoints(
        point_indices=np.array([3, 5, 9, 17, 22]),
        measurements=PositionMeasurements(
            positions=scene.truth.points[[3, 5, 9, 17, 22]]
            + generator.normal(0.0, 0.1, (5, 3)),
            covariances=np.array(
                [[0.01, 0.002, 0.0], [0.002, 0.02, 0.001], [0.0, 0.001, 0.015]]
            ),
        ),
        roles=[CONTROL] * 5,
        loss=loss,
    )
    adjuster = BundleAdjuster(loss=CauchyLoss(scale=2.0))
    return dense_problem(
        adjuster, start, scene.observations, mask, control_points=control_points
    )


@pytest.mark.parametrize(
    "loss", [TrivialLoss(), CauchyLoss(scale=1.0)], ids=["trivial", "cauchy"]
)
class TestLinearization:
    def test_gradient_matches_finite_differences(self, loss: RobustLoss) -> None:
        dense = _control_problem(loss)
        equations = dense.problem.equations
        size = dense.system_size
        unknowns = size + 3 * dense.problem.structure.point_count
        step = 1e-6
        numeric = np.zeros(unknowns)
        for index in range(unknowns):
            offset = np.zeros(unknowns)
            offset[index] = step
            numeric[index] = (
                dense.cost(offset[:size], offset[size:])
                - dense.cost(-offset[:size], -offset[size:])
            ) / (2.0 * step)
        analytic = -np.concatenate(
            [equations.camera_gradient, equations.point_gradients.ravel()]
        )
        np.testing.assert_allclose(
            analytic, numeric, rtol=1e-5, atol=1e-6 * largest_magnitude(numeric)
        )
        np.testing.assert_allclose(-dense.gradient, analytic, rtol=1e-10, atol=1e-9)

    def test_point_blocks_enter_before_elimination(self, loss: RobustLoss) -> None:
        """The reduced system, right side, and back-substitution match dense elimination."""
        dense = _control_problem(loss)
        damping = 1e-3
        schur, right_side = dense.schur_complement(damping)
        system = ReducedCameraSystem.damped(dense.problem.equations, damping)
        formed = np.zeros((dense.system_size, dense.system_size))
        system.write_upper(formed)
        upper = np.triu(formed)
        scale = largest_magnitude(schur)
        np.testing.assert_allclose(
            upper + np.triu(upper, 1).T, schur, rtol=1e-9, atol=1e-11 * scale
        )
        np.testing.assert_allclose(
            system.reduced_gradient(), right_side, rtol=1e-9, atol=1e-11 * scale
        )
        step = np.linalg.solve(schur, right_side)
        full = np.linalg.solve(dense.damped_matrix(damping), dense.gradient)
        np.testing.assert_allclose(
            system.point_steps(step).ravel(),
            full[dense.system_size :],
            rtol=1e-7,
            atol=1e-9 * largest_magnitude(full),
        )

    def test_model_decrease_matches_dense_model(self, loss: RobustLoss) -> None:
        dense = _control_problem(loss)
        equations = dense.problem.equations
        generator = np.random.default_rng(1)
        camera_step = generator.normal(0.0, 1e-3, dense.system_size)
        camera_step[dense.is_pinned] = 0.0
        point_steps = generator.normal(
            0.0, 1e-3, (dense.problem.structure.point_count, 3)
        )
        product = dense.jacobian @ np.concatenate([camera_step, point_steps.ravel()])
        expected = float(-dense.residuals @ product - 0.5 * product @ product)
        actual = float(
            np.sum(equations.model_decreases(camera_step, point_steps))
        ) + equations.prior_model_decrease(camera_step, point_steps)
        assert actual == pytest.approx(expected, rel=1e-9)


class TestAdjustment:
    def test_weighted_control_points_fix_the_gauge(self, scene: Scene) -> None:
        """Four exact control points not on one plane place the scene: the truth is recovered."""
        control_points = _control_points(scene.truth, [0, 7, 13, 25], [CONTROL] * 4)
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(control_points=control_points),
        )
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        assert largest_magnitude(residuals.differences) < 1e-6
        assert result.camera_center_residuals is None

    def test_fixed_control_points_are_held(self, scene: Scene) -> None:
        """Fixed control points sit exactly at their measured positions."""
        offsets = np.array([[0.002, 0.0, 0.0], [0.0, -0.002, 0.0], [0.0, 0.0, 0.002]])
        control_points = _control_points(
            scene.truth, [2, 11, 30], [FIXED] * 3, offsets=offsets
        )
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(control_points=control_points),
        )
        np.testing.assert_array_equal(
            result.reconstruction.points[[2, 11, 30]],
            control_points.measurements.positions,
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        np.testing.assert_array_equal(residuals.differences, 0.0)
        assert (
            largest_magnitude(
                camera_centers(result.reconstruction) - camera_centers(scene.truth)
            )
            < 0.05
        )

    def test_check_points_are_excluded_and_triangulated(self, scene: Scene) -> None:
        """Check points influence nothing and are reported against their measurements."""
        offset = np.array([[0.01, -0.02, 0.03]])
        control = _control_points(scene.truth, [0, 7, 13, 25], [CONTROL] * 4)
        checked = ControlPoints(
            point_indices=np.array([0, 7, 13, 25, 31]),
            measurements=PositionMeasurements.isotropic(
                np.concatenate(
                    [control.measurements.positions, scene.truth.points[[31]] + offset]
                ),
                0.005,
            ),
            roles=[CONTROL] * 4 + [CHECK],
        )
        adjuster = BundleAdjuster(function_tolerance=1e-14, parameter_tolerance=1e-14)
        start = _moved_start(scene)
        mask = _free_mask(scene)
        result = adjuster.adjust(
            start, scene.observations, mask, Priors(control_points=checked)
        )
        is_check = np.equal(scene.observations.point_indices, 31)
        assert not np.any(result.is_used[is_check])
        residuals = result.control_point_residuals
        assert residuals is not None
        np.testing.assert_allclose(residuals.differences[4:], -offset, atol=1e-6)
        np.testing.assert_allclose(residuals.whitened[4:], -offset / 0.005, atol=1e-3)
        np.testing.assert_allclose(
            result.reconstruction.points[31:32], scene.truth.points[31:32], atol=1e-6
        )
        assert largest_magnitude(result.residuals[is_check]) < 1e-5
        reference = adjuster.adjust(
            start,
            _without_point(scene.observations, 31),
            mask,
            Priors(control_points=control),
        )
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(reference.reconstruction),
            atol=1e-12,
        )

    def test_check_point_seen_once_is_not_reported(self, scene: Scene) -> None:
        observations = scene.observations
        is_kept = np.not_equal(observations.point_indices, 31) | np.equal(
            observations.image_indices, 0
        )
        single = Observations(
            image_indices=observations.image_indices[is_kept],
            point_indices=observations.point_indices[is_kept],
            pixels=observations.pixels[is_kept],
        )
        control_points = _control_points(
            scene.truth, [0, 7, 13, 25, 31], [CONTROL] * 4 + [CHECK]
        )
        result = BundleAdjuster().adjust(
            scene.truth,
            single,
            _free_mask(scene),
            Priors(control_points=control_points),
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        assert np.all(np.isnan(residuals.differences[4:]))
        assert np.all(np.isfinite(residuals.differences[:4]))
        assert np.all(np.isfinite(residuals.root_mean_square))

    def test_unobserved_check_point_is_not_reported(self, scene: Scene) -> None:
        """A check point without observations is left as it was and reported as NaN."""
        observations = _without_point(scene.observations, 31)
        control_points = _control_points(scene.truth, [31], [CHECK])
        for solver in LinearSolver:
            result = BundleAdjuster(linear_solver=solver).adjust(
                scene.truth,
                observations,
                scene.mask,
                Priors(control_points=control_points),
            )
            residuals = result.control_point_residuals
            assert residuals is not None
            assert np.all(np.isnan(residuals.differences))
            np.testing.assert_array_equal(
                result.reconstruction.points[31:32], scene.truth.points[31:32]
            )

    def test_robust_loss_resists_a_misidentified_marker(self, scene: Scene) -> None:
        offsets = np.zeros((5, 3))
        offsets[2] = [0.5, -0.4, 0.3]
        errors: list[float] = []
        for loss in (TrivialLoss(), CauchyLoss(scale=2.8)):
            control_points = _control_points(
                scene.truth,
                [0, 7, 13, 25, 33],
                [CONTROL] * 5,
                loss=loss,
                offsets=offsets,
            )
            result = BundleAdjuster().adjust(
                _moved_start(scene),
                scene.observations,
                _free_mask(scene),
                Priors(control_points=control_points),
            )
            errors.append(
                largest_magnitude(
                    camera_centers(result.reconstruction) - camera_centers(scene.truth)
                )
            )
        assert errors[1] < 1e-3 < errors[0]

    def test_linear_solvers_agree(self, scene: Scene) -> None:
        generator = np.random.default_rng(6)
        noisy = Observations.isotropic(
            scene.observations.image_indices,
            scene.observations.point_indices,
            scene.observations.pixels
            + generator.normal(0.0, 0.5, (scene.observations.count, 2)),
            standard_deviation=0.5,
        )
        control_points = _control_points(
            scene.truth,
            [0, 7, 13, 25, 33],
            [CONTROL, CONTROL, FIXED, CONTROL, CHECK],
            offsets=generator.normal(0.0, 0.005, (5, 3)),
        )
        results = [
            BundleAdjuster(
                linear_solver=solver,
                forcing_tolerance=1e-3,
                function_tolerance=1e-14,
                parameter_tolerance=1e-14,
                gradient_tolerance=1e-14,
                max_iterations=200,
            ).adjust(
                _moved_start(scene),
                noisy,
                _free_mask(scene),
                Priors(control_points=control_points),
            )
            for solver in LinearSolver
        ]
        dense, iterative = results
        assert iterative.final_cost == pytest.approx(dense.final_cost, rel=1e-8)
        np.testing.assert_allclose(
            camera_centers(iterative.reconstruction),
            camera_centers(dense.reconstruction),
            atol=1e-6,
        )
        assert dense.control_point_residuals is not None
        assert iterative.control_point_residuals is not None
        np.testing.assert_allclose(
            iterative.control_point_residuals.differences,
            dense.control_point_residuals.differences,
            atol=1e-6,
        )


class TestCheckPointTriangulation:
    """Check points start from their rays through the refined cameras and are screened."""

    @staticmethod
    def _georeferenced(
        scene: Scene,
        start: Reconstruction[RotationMatrix],
        parameters: CheckPointParameters | None = None,
        observations: Observations | None = None,
    ) -> FloatArray:
        """Return the check point differences after georeferencing ``start`` by all cameras."""
        priors = Priors(
            camera_centers=CameraCenterPriors(
                image_indices=np.arange(scene.truth.image_count),
                measurements=PositionMeasurements.isotropic(
                    camera_centers(scene.truth), 0.01
                ),
            ),
            control_points=_control_points(scene.truth, [5, 6, 7], [CHECK] * 3),
        )
        adjuster = BundleAdjuster(
            check_point_parameters=(
                CheckPointParameters() if parameters is None else parameters
            )
        )
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        result = adjuster.adjust(
            start,
            scene.observations if observations is None else observations,
            mask,
            priors,
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        return residuals.differences

    def test_scene_moved_far_by_the_priors(self) -> None:
        """The input check points lie far from the rays once the priors move the scene."""
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        start = transformed(scene.truth, np.zeros(3), 1.0, np.array([10.0, 0.0, 0.0]))
        differences = self._georeferenced(scene, start)
        np.testing.assert_allclose(differences, 0.0, atol=1e-6)

    def test_rejects_a_small_triangulation_angle(self) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        observations = scene.observations
        angles = ObservationWorldRays.largest_angles(
            scene.truth.points,
            camera_centers(scene.truth)[observations.image_indices],
            observations.point_indices,
            scene.truth.point_count,
        )
        threshold = float(np.mean(angles[[6, 7]]))
        assert angles[5] < threshold < float(np.pi)
        strict = CheckPointParameters(min_triangulation_angle=threshold)
        differences = self._georeferenced(scene, scene.truth, strict)
        np.testing.assert_array_equal(
            np.isnan(differences[:, 0]), angles[[5, 6, 7]] < threshold
        )

    def test_rejects_a_large_reprojection_error(self) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        observations = scene.observations
        pixels = np.array(observations.pixels)
        pixels[np.flatnonzero(np.equal(observations.point_indices, 6))[0]] += 40.0
        misplaced = Observations(
            image_indices=observations.image_indices,
            point_indices=observations.point_indices,
            pixels=pixels,
        )
        differences = self._georeferenced(scene, scene.truth, None, misplaced)
        assert np.all(np.isfinite(differences[[0, 2]]))
        assert np.all(np.isnan(differences[1:2]))
        lenient = CheckPointParameters(max_reprojection_error=1e6)
        lenient_differences = self._georeferenced(
            scene, scene.truth, lenient, misplaced
        )
        assert np.all(np.isfinite(lenient_differences))

    def test_rejects_too_few_views(self) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        views = int(np.max(np.bincount(scene.observations.point_indices)))
        strict = CheckPointParameters(min_view_count=views + 1)
        assert np.all(np.isnan(self._georeferenced(scene, scene.truth, strict)))

    def test_linear_triangulation_is_exact(self, scene: Scene) -> None:
        observations = scene.observations
        state = BundleState.from_reconstruction(scene.truth)
        rays = ObservationWorldRays.unproject(
            state, observations.image_indices, observations.pixels
        )
        points, is_determined = rays.midpoints(
            observations.point_indices, scene.truth.point_count
        )
        assert np.all(is_determined)
        np.testing.assert_allclose(points, scene.truth.points, atol=1e-9)

    def test_parallel_rays_are_undetermined(self) -> None:
        directions = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        rays = ObservationWorldRays(
            origins=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]),
            directions=directions,
            is_valid=np.array([True, True, False]),
        )
        _, is_determined = rays.midpoints(np.array([0, 0, 0]), 1)
        assert not np.any(is_determined)

    def test_largest_angles(self) -> None:
        angles = ObservationWorldRays.largest_angles(
            np.zeros((2, 3)),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1, 0, 0]]),
            np.array([0, 0, 0, 1]),
            2,
        )
        np.testing.assert_allclose(angles, [0.75 * np.pi, 0.0])

    def test_rejects_invalid_parameters(self) -> None:
        with pytest.raises(ValueError, match="view count"):
            _ = CheckPointParameters(min_view_count=1)
        with pytest.raises(ValueError, match="triangulation angle"):
            _ = CheckPointParameters(min_triangulation_angle=-0.1)
        with pytest.raises(ValueError, match="reprojection error"):
            _ = CheckPointParameters(max_reprojection_error=0.0)


class TestCovariances:
    def test_matches_the_dense_inverse_without_a_gauge(self) -> None:
        """Control points enter V before elimination; covariances match the dense inverse."""
        scene = make_scene(image_count=8, point_count=30, seed=21)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[1])
        control_points = _control_points(
            scene.truth,
            [1, 4, 9, 16, 27],
            [CONTROL, CONTROL, CONTROL, FIXED, CHECK],
            standard_deviation=0.01,
            loss=CauchyLoss(scale=2.8),
            offsets=np.full((5, 3), 0.004),
        )
        adjuster = BundleAdjuster()
        priors = Priors(control_points=control_points)
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=priors
        )
        fixed_mask = ParameterMask(
            rotations=mask.rotations,
            centers=mask.centers,
            intrinsics=mask.intrinsics,
            points=np.isin(np.arange(scene.truth.point_count), [16, 27], invert=True),
        )
        is_check = np.equal(scene.observations.point_indices, 27)
        observations = Observations.isotropic(
            scene.observations.image_indices[~is_check],
            scene.observations.point_indices[~is_check],
            scene.observations.pixels[~is_check],
        )
        moved = scene.truth.points.copy()
        moved[16] = control_points.measurements.positions[3]
        start = Reconstruction(
            intrinsics=scene.truth.intrinsics,
            extrinsics=scene.truth.extrinsics,
            intrinsic_indices=scene.truth.intrinsic_indices,
            points=moved,
        )
        dense = dense_problem(
            adjuster, start, observations, fixed_mask, control_points=control_points
        )
        layout = ParameterLayout.from_mask(fixed_mask)
        point_count = dense.problem.structure.point_count
        columns = np.concatenate(
            [layout.free_positions, dense.system_size + np.arange(3 * point_count)]
        )
        jacobian = dense.jacobian[:, columns]
        inverse = np.linalg.inv(jacobian.T @ jacobian)
        count = layout.camera_parameter_count
        np.testing.assert_allclose(
            covariance.camera_parameters,
            inverse[:count, :count],
            rtol=1e-6,
            atol=1e-8 * largest_magnitude(inverse[:count, :count]),
        )
        eliminated = dense.problem.structure.points
        expected_points = np.stack(
            [
                inverse[count + 3 * index : count + 3 * index + 3][
                    :, count + 3 * index : count + 3 * index + 3
                ]
                for index in range(point_count)
            ]
        )
        np.testing.assert_allclose(
            covariance.points[eliminated], expected_points, rtol=1e-6, atol=1e-12
        )
        np.testing.assert_array_equal(covariance.points[16:17], 0.0)
        # The check point, triangulated from its own observations with the
        # cameras of covariance Σ_c fixed: V⁻¹ + V⁻¹ Wᵀ Σ_c W V⁻¹.
        check_mask = ParameterMask(
            rotations=mask.rotations,
            centers=mask.centers,
            intrinsics=mask.intrinsics,
            points=np.equal(np.arange(scene.truth.point_count), 27),
        )
        check_observations = Observations.isotropic(
            scene.observations.image_indices[is_check],
            scene.observations.point_indices[is_check],
            scene.observations.pixels[is_check],
        )
        check = dense_problem(adjuster, start, check_observations, check_mask)
        camera_jacobian = check.jacobian[:, layout.free_positions]
        point_jacobian = check.jacobian[:, check.system_size :]
        inverse_point = np.linalg.inv(point_jacobian.T @ point_jacobian)
        transfer = inverse_point @ point_jacobian.T @ camera_jacobian
        expected_check = inverse_point + transfer @ inverse[:count, :count] @ transfer.T
        np.testing.assert_allclose(
            covariance.points[27:28],
            expected_check[np.newaxis],
            rtol=1e-6,
            atol=1e-9 * largest_magnitude(expected_check),
        )

    def test_check_points_match_monte_carlo(self) -> None:
        """
        Triangulated check points spread as predicted, and their residuals whiten.

        The residual of a check point against its measurement has the
        covariance of the measurement plus the predicted one, so its Mahalanobis
        distance under their sum follows χ² with three degrees of freedom.
        """
        scene = make_scene(image_count=8, point_count=30, seed=21)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        indices = [1, 4, 9, 16, 27]
        roles = [CONTROL, CONTROL, CONTROL, CONTROL, CHECK]
        deviation = 0.01
        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth,
            scene.observations,
            mask,
            priors=Priors(
                control_points=_control_points(scene.truth, indices, roles, deviation)
            ),
        )
        predicted = covariance.points[27:28]
        assert np.all(np.isfinite(predicted))
        combined = np.linalg.inv(predicted + deviation**2 * np.eye(3))
        generator = np.random.default_rng(3)
        positions: list[FloatArray] = []
        distances: list[float] = []
        for _ in range(150):
            observations = Observations.isotropic(
                scene.observations.image_indices,
                scene.observations.point_indices,
                scene.observations.pixels
                + generator.normal(0.0, 1.0, scene.observations.pixels.shape),
            )
            offsets = generator.normal(0.0, deviation, (5, 3))
            result = adjuster.adjust(
                scene.truth,
                observations,
                mask,
                Priors(
                    control_points=_control_points(
                        scene.truth, indices, roles, deviation, offsets=offsets
                    )
                ),
            )
            positions.append(result.reconstruction.points[27:28])
            residuals = result.control_point_residuals
            assert residuals is not None
            difference = residuals.differences[4:5, :, np.newaxis]
            distances.append(float(np.sum(difference * (combined @ difference))))
        spread = np.std(np.concatenate(positions), axis=0)
        np.testing.assert_allclose(
            spread, np.sqrt(np.diagonal(predicted, axis1=1, axis2=2)).ravel(), rtol=0.2
        )
        assert float(np.mean(distances)) == pytest.approx(3.0, abs=0.6)

    def test_variance_factor_counts_the_control_points(self) -> None:
        """
        The factor counts control points on observed points, not on unobserved free ones.

        A control point on a free point without observations adds three equations
        and three unknowns, so it changes neither sum.
        """
        scene = make_scene(image_count=8, point_count=30, seed=22)
        generator = np.random.default_rng(23)
        is_kept = np.not_equal(scene.observations.point_indices, 29)
        observations = Observations.isotropic(
            scene.observations.image_indices[is_kept],
            scene.observations.point_indices[is_kept],
            scene.observations.pixels[is_kept]
            + generator.normal(0.0, 1.0, (np.count_nonzero(is_kept), 2)),
        )
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        control_points = _control_points(
            scene.truth,
            [0, 7, 13, 25, 29],
            [CONTROL] * 5,
            standard_deviation=0.01,
            offsets=generator.normal(0.0, 0.01, (5, 3)),
        )
        priors = Priors(control_points=control_points)
        adjuster = BundleAdjuster()
        result = adjuster.adjust(scene.truth, observations, mask, priors)
        covariance = adjuster.covariances(
            result.reconstruction,
            observations,
            mask,
            use_variance_factor=True,
            priors=priors,
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        weighted = float(np.sum(result.residuals**2)) + float(
            np.sum(residuals.squared_norms[:4])
        )
        layout = ParameterLayout.from_mask(mask)
        rank = layout.camera_unknown_count + 3 * 29
        redundancy = 2 * observations.count + 3 * 4 - rank
        assert covariance.variance_factor == pytest.approx(
            weighted / redundancy, rel=1e-6
        )

    def test_unobserved_control_point_takes_its_measurement(self, scene: Scene) -> None:
        """Only its measurement knows a free point without observations."""
        observations = _without_point(scene.observations, 29)
        offsets = np.zeros((5, 3))
        offsets[4] = [0.3, -0.2, 0.1]
        control_points = _control_points(
            scene.truth, [0, 7, 13, 25, 29], [CONTROL] * 5, offsets=offsets
        )
        priors = Priors(control_points=control_points)
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        result = adjuster.adjust(scene.truth, observations, mask, priors)
        np.testing.assert_array_equal(
            result.reconstruction.points[29:30],
            control_points.measurements.positions[4:5],
        )
        residuals = result.control_point_residuals
        assert residuals is not None
        np.testing.assert_array_equal(residuals.differences[4:5], 0.0)
        covariance = adjuster.covariances(
            result.reconstruction, observations, mask, priors=priors
        )
        np.testing.assert_allclose(
            covariance.points[29:30], control_points.measurements.covariances[4:5]
        )

    def test_control_point_seen_only_invalidly_takes_its_measurement(
        self, scene: Scene
    ) -> None:
        """
        A point seen once, from behind its camera at the start, is placed by its measurement.

        Its observation then projects validly and refines it; at the stale start,
        where it never reached its measurement, it gets no covariance.
        """
        observations = scene.observations
        is_kept = ~(
            np.equal(observations.point_indices, 5)
            & np.not_equal(observations.image_indices, 0)
        )
        once = Observations.isotropic(
            observations.image_indices[is_kept],
            observations.point_indices[is_kept],
            observations.pixels[is_kept],
        )
        center = camera_centers(scene.truth)[0:1]
        points = scene.truth.points.copy()
        points[5:6] = 2.0 * center - points[5:6]
        start = Reconstruction(
            intrinsics=scene.truth.intrinsics,
            extrinsics=scene.truth.extrinsics,
            intrinsic_indices=scene.truth.intrinsic_indices,
            points=points,
        )
        control_points = _control_points(
            scene.truth, [5, 0, 1, 4], [CONTROL] * 4, standard_deviation=0.01
        )
        priors = Priors(control_points=control_points)
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        result = adjuster.adjust(start, once, mask, priors)
        is_seen = np.equal(once.point_indices, 5)
        assert np.all(result.is_used[is_seen])
        np.testing.assert_allclose(
            result.reconstruction.points[5:6], scene.truth.points[5:6], atol=1e-6
        )
        covariance = adjuster.covariances(
            result.reconstruction, once, mask, priors=priors
        )
        variances = np.diagonal(covariance.points[5:6], axis1=1, axis2=2)
        assert np.all(np.isfinite(variances))
        assert float(np.sum(variances)) < 3.0 * 0.01**2
        stale = adjuster.covariances(start, once, mask, priors=priors)
        assert np.all(np.isnan(stale.points[5:6]))


class TestValidation:
    def test_roles(self) -> None:
        assert [role.is_weighted for role in ControlPointRole] == [True, False, False]
        assert [role.is_fixed for role in ControlPointRole] == [False, True, False]
        assert [role.is_excluded for role in ControlPointRole] == [False, False, True]

    def test_rejects_invalid_control_points(self) -> None:
        measurements = PositionMeasurements.isotropic(np.zeros((2, 3)), 1.0)
        with pytest.raises(ValueError, match="distinct"):
            _ = ControlPoints(
                point_indices=np.array([1, 1]),
                measurements=measurements,
                roles=[CONTROL, CONTROL],
            )
        with pytest.raises(ValueError, match="roles"):
            _ = ControlPoints(
                point_indices=np.array([1, 2]), measurements=measurements, roles=[CHECK]
            )
        with pytest.raises(ValueError, match="shape"):
            _ = ControlPoints(
                point_indices=np.array([1]), measurements=measurements, roles=[CHECK]
            )

    def test_adjust_rejects_missing_points(self, scene: Scene) -> None:
        control_points = ControlPoints(
            point_indices=np.array([scene.truth.point_count]),
            measurements=PositionMeasurements.isotropic(np.zeros((1, 3)), 1.0),
            roles=[CONTROL],
        )
        with pytest.raises(ValueError, match="control point indices"):
            _ = BundleAdjuster().adjust(
                scene.truth,
                scene.observations,
                scene.mask,
                Priors(control_points=control_points),
            )


def _without_point(observations: Observations, point: int) -> Observations:
    is_kept = np.not_equal(observations.point_indices, point)
    return Observations(
        image_indices=observations.image_indices[is_kept],
        point_indices=observations.point_indices[is_kept],
        pixels=observations.pixels[is_kept],
        covariances=observations.covariances[is_kept],
    )
