"""Tests for scale bars, distances between points whose endpoints are estimated in the system."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    ControlPointRole,
    ControlPoints,
    LinearSolver,
    Observations,
    ParameterMask,
    PositionMeasurements,
    Preconditioner,
    Priors,
    Reconstruction,
    RobustLoss,
    ScaleBars,
    TrivialLoss,
)
from bundle_adjustment.solver import PointElimination
from bundle_adjustment.solver.batched import integers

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
BAR_POINTS = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [1, 8]], dtype=np.int64)


def _lengths(points: FloatArray, bars: IntegerArray) -> FloatArray:
    lengths: FloatArray = np.linalg.norm(
        points[bars[:, 0]] - points[bars[:, 1]], axis=1
    )
    return lengths


def _scale_bars(
    truth: Reconstruction[RotationMatrix],
    deviation: float = 0.001,
    loss: RobustLoss | None = None,
) -> ScaleBars:
    return ScaleBars.uniform(
        BAR_POINTS, _lengths(truth.points, BAR_POINTS), deviation, loss
    )


def _bar_problem(loss: RobustLoss) -> tuple[DenseProblem, ScaleBars]:
    """
    Return a disturbed scene with scale bars and its dense problem.

    Point 7 is fixed, so one bar has a single free endpoint, and point 8 has a
    weighted control point, which then lies on a system point.
    """
    scene = make_scene(image_count=9, point_count=30, seed=2, intrinsic_count=3)
    start = perturbed(scene, seed=3, scale=0.2)
    mask = ParameterMask.create(
        start,
        fixed_poses=[4],
        fixed_rotations=[2],
        fixed_intrinsic_parameters=FIXED_PARAMETERS,
        fixed_points=[7],
    )
    bars = ScaleBars(
        point_indices=BAR_POINTS,
        distances=_lengths(scene.truth.points, BAR_POINTS) * 1.1,
        standard_deviations=np.array([0.01, 0.02, 0.01, 0.03, 0.02]),
        loss=loss,
    )
    control_points = ControlPoints(
        point_indices=np.array([8, 12]),
        measurements=PositionMeasurements.isotropic(
            scene.truth.points[[8, 12]] + 0.1, 0.05
        ),
        roles=[ControlPointRole.CONTROL, ControlPointRole.CONTROL],
        loss=loss,
    )
    adjuster = BundleAdjuster(loss=CauchyLoss(scale=2.0))
    dense = dense_problem(
        adjuster,
        start,
        scene.observations,
        mask,
        control_points=control_points,
        scale_bars=bars,
    )
    return dense, bars


@pytest.mark.parametrize(
    "loss", [TrivialLoss(), CauchyLoss(scale=1.0)], ids=["trivial", "cauchy"]
)
class TestLinearization:
    def test_layout_estimates_the_free_endpoints_in_the_system(
        self, loss: RobustLoss
    ) -> None:
        dense, _ = _bar_problem(loss)
        layout = dense.context.layout
        np.testing.assert_array_equal(layout.system_points, [0, 1, 2, 3, 4, 5, 6, 8])
        assert not np.any(np.isin(dense.problem.structure.points, layout.system_points))
        assert 7 in dense.problem.structure.fixed_points

    def test_gradient_matches_finite_differences(self, loss: RobustLoss) -> None:
        dense, _ = _bar_problem(loss)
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

    def test_reduced_system_matches_dense_elimination(self, loss: RobustLoss) -> None:
        dense, _ = _bar_problem(loss)
        damping = 1e-3
        schur, right_side = dense.schur_complement(damping)
        elimination = PointElimination.damped(dense.problem.equations, damping)
        formed = np.zeros((dense.system_size, dense.system_size))
        elimination.write_upper(formed)
        upper = np.triu(formed)
        symmetric = upper + np.triu(upper, 1).T
        scale = largest_magnitude(schur)
        np.testing.assert_allclose(symmetric, schur, rtol=1e-9, atol=1e-11 * scale)
        np.testing.assert_allclose(
            elimination.reduced_gradient(), right_side, rtol=1e-9, atol=1e-11 * scale
        )
        vector = np.random.default_rng(0).normal(size=dense.system_size)
        np.testing.assert_allclose(
            elimination.multiply(vector), schur @ vector, rtol=1e-9, atol=1e-9 * scale
        )
        for group, blocks in zip(
            dense.problem.structure.groups,
            elimination.diagonal_blocks(is_schur_complement=True),
            strict=True,
        ):
            rows = group.positions[:, :, np.newaxis]
            columns = group.positions[:, np.newaxis, :]
            np.testing.assert_allclose(
                blocks, schur[rows, columns], rtol=1e-9, atol=1e-11 * scale
            )

    def test_model_decrease_matches_dense_model(self, loss: RobustLoss) -> None:
        dense, _ = _bar_problem(loss)
        equations = dense.problem.equations
        generator = np.random.default_rng(1)
        camera_step = generator.normal(0.0, 1e-3, dense.system_size)
        camera_step[dense.is_pinned] = 0.0
        point_steps = generator.normal(
            0.0, 1e-3, (dense.problem.structure.point_count, 3)
        )
        step = np.concatenate([camera_step, point_steps.ravel()])
        product = dense.jacobian @ step
        expected = float(-dense.residuals @ product - 0.5 * product @ product)
        actual = float(
            np.sum(equations.model_decreases(camera_step, point_steps))
        ) + equations.prior_model_decrease(camera_step, point_steps)
        assert actual == pytest.approx(expected, rel=1e-9)


def test_bar_jacobians_match_finite_differences() -> None:
    dense, bars = _bar_problem(TrivialLoss())
    context = dense.context
    size = dense.system_size
    rows = dense.problem.equations.prior_rows[-1]
    step = 1e-6

    def errors(camera_step: FloatArray) -> FloatArray:
        stepped = dense.state.stepped(
            context.layout, camera_step, np.zeros_like(dense.state.points)
        )
        assert stepped is not None
        return context.evaluate_priors(stepped).scale_bars.errors.ravel()

    numeric = np.stack(
        [
            (errors(step * unit) - errors(-step * unit)) / (2.0 * step)
            for unit in np.eye(size)
        ],
        axis=1,
    )
    analytic = np.zeros((bars.count, size))
    positions = context.layout.auxiliary_positions
    for entry, (row, block) in enumerate(
        zip(integers(rows.auxiliary_rows), integers(rows.auxiliary_blocks), strict=True)
    ):
        analytic[row, positions[block]] += rows.auxiliary_jacobians[entry, 0]
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-8)


def _scale_free_mask(scene: Scene) -> ParameterMask:
    """Fix the pose of image 0, which leaves only the scale of the gauge free."""
    return ParameterMask.create(
        scene.truth, fixed_poses=[0], fixed_intrinsic_parameters=FIXED_PARAMETERS
    )


class TestAdjustment:
    def test_bars_alone_fix_only_the_scale(self, scene: Scene) -> None:
        start = transformed(perturbed(scene, seed=4), np.zeros(3), 1.3, np.zeros(3))
        mask = ParameterMask.create(
            scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
        )
        result = BundleAdjuster().adjust(
            start, scene.observations, mask, Priors(scale_bars=_scale_bars(scene.truth))
        )
        assert result.gauge_dimension == 6
        np.testing.assert_allclose(
            _lengths(result.reconstruction.points, BAR_POINTS),
            _lengths(scene.truth.points, BAR_POINTS),
            atol=1e-7,
        )
        others = np.array([[10, 20], [30, 39]], dtype=np.int64)
        np.testing.assert_allclose(
            _lengths(result.reconstruction.points, others),
            _lengths(scene.truth.points, others),
            rtol=1e-7,
        )
        residuals = result.scale_bar_residuals
        assert residuals is not None
        assert residuals.differences.shape == (len(BAR_POINTS), 1)
        np.testing.assert_allclose(residuals.differences, 0.0, atol=1e-7)

    def test_bars_recover_the_truth_with_a_fixed_pose(self, scene: Scene) -> None:
        start = perturbed(scene, seed=5, scale=0.05)
        result = BundleAdjuster().adjust(
            start,
            scene.observations,
            _scale_free_mask(scene),
            Priors(scale_bars=_scale_bars(scene.truth)),
        )
        assert result.gauge_dimension == 0
        np.testing.assert_allclose(
            result.reconstruction.points, scene.truth.points, atol=1e-6
        )
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )

    @pytest.mark.parametrize("preconditioner", list(Preconditioner))
    def test_iterative_solver_matches_dense_solver(
        self, scene: Scene, preconditioner: Preconditioner
    ) -> None:
        start = perturbed(scene, seed=6, scale=0.05)
        priors = Priors(scale_bars=_scale_bars(scene.truth))
        dense = BundleAdjuster().adjust(
            start, scene.observations, _scale_free_mask(scene), priors
        )
        iterative = BundleAdjuster(
            linear_solver=LinearSolver.ITERATIVE_SCHUR,
            preconditioner=preconditioner,
            forcing_tolerance=1e-6,
        ).adjust(start, scene.observations, _scale_free_mask(scene), priors)
        np.testing.assert_allclose(
            iterative.reconstruction.points, dense.reconstruction.points, atol=1e-6
        )

    def test_robust_loss_resists_a_wrong_bar(self, scene: Scene) -> None:
        start = perturbed(scene, seed=7, scale=0.02)
        distances = _lengths(scene.truth.points, BAR_POINTS)
        distances[1] *= 1.5
        priors = Priors(
            scale_bars=ScaleBars.uniform(
                BAR_POINTS, distances, 0.001, CauchyLoss(scale=1.0)
            )
        )
        result = BundleAdjuster().adjust(
            start, scene.observations, _scale_free_mask(scene), priors
        )
        np.testing.assert_allclose(
            result.reconstruction.points, scene.truth.points, atol=1e-3
        )


class TestCovariances:
    def test_system_points_match_the_dense_inverse(self, scene: Scene) -> None:
        mask = _scale_free_mask(scene)
        bars = _scale_bars(scene.truth)
        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=Priors(scale_bars=bars)
        )
        dense = dense_problem(
            adjuster, scene.truth, scene.observations, mask, scale_bars=bars
        )
        is_unknown = np.ones(len(dense.normal_matrix), dtype=np.bool_)
        is_unknown[: dense.system_size] = ~dense.is_pinned
        inverse = np.zeros_like(dense.normal_matrix)
        inverse[np.ix_(is_unknown, is_unknown)] = np.linalg.inv(
            dense.normal_matrix[np.ix_(is_unknown, is_unknown)]
        )
        layout = dense.context.layout
        system_positions = layout.auxiliary_positions[layout.system_point_blocks]
        for index, point in enumerate(integers(layout.system_points)):
            positions = system_positions[index : index + 1].ravel()
            expected = inverse[np.ix_(positions, positions)]
            np.testing.assert_allclose(
                covariance.points[point : point + 1],
                expected[np.newaxis],
                rtol=1e-6,
                atol=1e-9 * largest_magnitude(expected),
            )
        eliminated = dense.problem.structure.points
        for index, point in enumerate(integers(eliminated[:5])):
            columns = dense.system_size + 3 * index + np.arange(3)
            np.testing.assert_allclose(
                covariance.points[point : point + 1],
                inverse[np.ix_(columns, columns)][np.newaxis],
                rtol=1e-6,
                atol=1e-12,
            )

    def test_unobserved_endpoint_is_undetermined(self, scene: Scene) -> None:
        """An endpoint without observations takes up its bar, which is left out."""
        observations = scene.observations
        is_kept = np.not_equal(observations.point_indices, 2)
        without = Observations.isotropic(
            observations.image_indices[is_kept],
            observations.point_indices[is_kept],
            observations.pixels[is_kept],
        )
        mask = _scale_free_mask(scene)
        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth,
            without,
            mask,
            priors=Priors(scale_bars=_scale_bars(scene.truth)),
        )
        assert np.all(np.isnan(covariance.points[2:3]))
        others = ScaleBars.uniform(
            np.delete(BAR_POINTS, 1, axis=0),
            np.delete(_lengths(scene.truth.points, BAR_POINTS), 1),
            0.001,
        )
        expected = adjuster.covariances(
            scene.truth, without, mask, priors=Priors(scale_bars=others)
        )
        np.testing.assert_allclose(covariance.points[3:], expected.points[3:])
        np.testing.assert_allclose(covariance.poses, expected.poses)

    def test_covariances_match_monte_carlo(self) -> None:
        """Noisy pixels and bar lengths spread the scale and the endpoints as predicted."""
        scene = make_scene(image_count=8, point_count=30, seed=11, target_spread=1.0)
        mask = ParameterMask.create(
            scene.truth, fixed_poses=[0], fixed_intrinsics=[0, 1]
        )
        deviation = 0.002
        distances = _lengths(scene.truth.points, BAR_POINTS)

        def priors(measured: FloatArray) -> Priors:
            return Priors(scale_bars=ScaleBars.uniform(BAR_POINTS, measured, deviation))

        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=priors(distances)
        )
        generator = np.random.default_rng(7)
        samples: list[FloatArray] = []
        # Points 7 and 8 are endpoints, estimated in the system; 9 is eliminated.
        for _ in range(150):
            observations = Observations.isotropic(
                scene.observations.image_indices,
                scene.observations.point_indices,
                scene.observations.pixels
                + generator.normal(0.0, 1.0, scene.observations.pixels.shape),
            )
            result = adjuster.adjust(
                scene.truth,
                observations,
                mask,
                priors(distances + generator.normal(0.0, deviation, len(distances))),
            )
            samples.append(
                np.concatenate(
                    [
                        result.reconstruction.points[7:10].ravel(),
                        camera_centers(result.reconstruction)[5],
                    ]
                )
            )
        spread = np.std(np.stack(samples), axis=0)
        predicted = np.sqrt(
            np.concatenate(
                [
                    np.diagonal(covariance.points[7:10], axis1=1, axis2=2).ravel(),
                    np.diagonal(
                        covariance.camera_centers[5:6], axis1=1, axis2=2
                    ).ravel(),
                ]
            )
        )
        np.testing.assert_allclose(spread, predicted, rtol=0.2)


class TestValidation:
    def test_rejects_invalid_bars(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            _ = ScaleBars(
                point_indices=np.array([0, 1]),
                distances=np.array([1.0]),
                standard_deviations=np.array([0.1]),
            )
        with pytest.raises(ValueError, match="must differ"):
            _ = ScaleBars(
                point_indices=np.array([[2, 2]]),
                distances=np.array([1.0]),
                standard_deviations=np.array([0.1]),
            )
        with pytest.raises(ValueError, match="distances"):
            _ = ScaleBars(
                point_indices=np.array([[0, 1]]),
                distances=np.array([0.0]),
                standard_deviations=np.array([0.1]),
            )
        with pytest.raises(ValueError, match="standard deviations"):
            _ = ScaleBars(
                point_indices=np.array([[0, 1]]),
                distances=np.array([1.0]),
                standard_deviations=np.array([0.1, 0.2]),
            )
        with pytest.raises(ValueError, match="integers"):
            _ = ScaleBars(
                point_indices=np.array([[0.0, 1.0]]),
                distances=np.array([1.0]),
                standard_deviations=np.array([0.1]),
            )

    def test_adjust_rejects_missing_points_and_check_points(self, scene: Scene) -> None:
        bars = ScaleBars(
            point_indices=np.array([[0, scene.truth.point_count]]),
            distances=np.array([1.0]),
            standard_deviations=np.array([0.1]),
        )
        with pytest.raises(ValueError, match="scale bar point indices"):
            _ = BundleAdjuster().adjust(
                scene.truth, scene.observations, scene.mask, Priors(scale_bars=bars)
            )
        priors = Priors(
            scale_bars=_scale_bars(scene.truth),
            control_points=ControlPoints(
                point_indices=np.array([3]),
                measurements=PositionMeasurements.isotropic(
                    scene.truth.points[[3]], 0.01
                ),
                roles=[ControlPointRole.CHECK],
            ),
        )
        with pytest.raises(ValueError, match="check point"):
            _ = BundleAdjuster().adjust(
                scene.truth, scene.observations, scene.mask, priors
            )
