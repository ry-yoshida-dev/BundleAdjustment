"""Tests for camera center priors with fixed and estimated lever arms."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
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
    TerminationReason,
    TrivialLoss,
)
from bundle_adjustment.solver import PointElimination
from bundle_adjustment.solver.schur_solvers import DenseSchurSolver

from .conftest import (
    FIXED_DISTORTION,
    Scene,
    antenna_positions,
    camera_centers,
    largest_magnitude,
    make_scene,
    perturbed,
    transformed,
)
from .dense_reference import DenseProblem, dense_problem

LEVER_ARM = np.array([0.12, -0.3, 0.05])
SECOND_LEVER_ARM = np.array([-0.2, 0.1, -0.15])
FIXED_PARAMETERS = {0: ["skew"], 1: list(FIXED_DISTORTION)}


def _priors(
    truth: Reconstruction[RotationMatrix],
    standard_deviation: float = 0.01,
    is_lever_arm_estimated: bool = False,
    loss: RobustLoss | None = None,
    images: IntegerArray | None = None,
) -> CameraCenterPriors:
    """Return exact priors of the antenna positions of some or all images."""
    indices = np.arange(truth.image_count) if images is None else images
    return CameraCenterPriors(
        image_indices=indices,
        measurements=PositionMeasurements.isotropic(
            antenna_positions(truth, LEVER_ARM)[indices], standard_deviation
        ),
        lever_arms=np.zeros(3) if is_lever_arm_estimated else LEVER_ARM,
        is_lever_arm_estimated=is_lever_arm_estimated,
        loss=TrivialLoss() if loss is None else loss,
    )


def _free_mask(scene: Scene) -> ParameterMask:
    """Return a mask that fixes no gauge, only the unused camera model parameters."""
    return ParameterMask.create(
        scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
    )


def _moved_start(scene: Scene) -> Reconstruction[RotationMatrix]:
    """Return the disturbed scene, also moved by a similarity the priors must undo."""
    return transformed(
        perturbed(scene, seed=1, scale=0.03),
        np.array([0.05, -0.08, 0.1]),
        1.15,
        np.array([0.4, -0.3, 0.2]),
    )


def _prior_problem(
    loss: RobustLoss, is_lever_arm_estimated: bool
) -> tuple[DenseProblem, CameraCenterPriors]:
    """
    Return a disturbed problem with priors on some images and mixed fixed parameters.

    One prior image has a fixed rotation and one a fixed pose, so their prior rows
    have pinned or no pose columns.
    """
    scene = make_scene(image_count=9, point_count=30, seed=2, intrinsic_count=3)
    start = perturbed(scene, seed=3, scale=0.2)
    mask = ParameterMask.create(
        start,
        fixed_poses=[4],
        fixed_rotations=[2],
        fixed_center_coordinates={6: [1]},
        fixed_intrinsic_parameters={0: ["skew"], 1: list(FIXED_DISTORTION)},
        fixed_points=[5],
    )
    truth_antennas = antenna_positions(scene.truth, LEVER_ARM)
    images = np.array([0, 2, 2, 4, 6, 7])
    generator = np.random.default_rng(4)
    priors = CameraCenterPriors(
        image_indices=images,
        lever_arm_indices=np.array([0, 1, 0, 1, 1, 0]),
        bias_indices=np.array([-1, 0, 0, 1, -1, 1]),
        biases=np.array([[0.1, -0.1, 0.05], [-0.05, 0.2, 0.0]]),
        measurements=PositionMeasurements(
            positions=truth_antennas[images] + generator.normal(0.0, 0.3, (6, 3)),
            covariances=np.array(
                [[0.04, 0.01, 0.0], [0.01, 0.09, -0.02], [0.0, -0.02, 0.05]]
            ),
        ),
        lever_arms=np.stack([LEVER_ARM + 0.1, LEVER_ARM - 0.2]),
        is_lever_arm_estimated=is_lever_arm_estimated,
        loss=loss,
    )
    adjuster = BundleAdjuster(loss=CauchyLoss(scale=2.0))
    return dense_problem(adjuster, start, scene.observations, mask, priors), priors


PRIOR_LOSSES: list[RobustLoss] = [TrivialLoss(), CauchyLoss(scale=1.0)]


@pytest.mark.parametrize(
    "is_lever_arm_estimated", [False, True], ids=["fixed", "estimated"]
)
@pytest.mark.parametrize("loss", PRIOR_LOSSES, ids=["trivial", "cauchy"])
class TestLinearization:
    def test_gradient_matches_finite_differences(
        self, loss: RobustLoss, is_lever_arm_estimated: bool
    ) -> None:
        """The gradient of observations and priors is that of the total robust cost."""
        dense, _ = _prior_problem(loss, is_lever_arm_estimated)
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

    def test_reduced_system_matches_dense_elimination(
        self, loss: RobustLoss, is_lever_arm_estimated: bool
    ) -> None:
        """The formed, implicit, and diagonal-block Schur complements include the priors."""
        dense, _ = _prior_problem(loss, is_lever_arm_estimated)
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
        groups = dense.problem.structure.groups
        for group, blocks in zip(
            groups, elimination.diagonal_blocks(is_schur_complement=True), strict=True
        ):
            rows = group.positions[:, :, np.newaxis]
            columns = group.positions[:, np.newaxis, :]
            np.testing.assert_allclose(
                blocks, schur[rows, columns], rtol=1e-9, atol=1e-11 * scale
            )

    def test_model_decrease_matches_dense_model(
        self, loss: RobustLoss, is_lever_arm_estimated: bool
    ) -> None:
        """The linear model of observations and priors is ``−ẽᵀJ̃h − |J̃h|²/2``."""
        dense, _ = _prior_problem(loss, is_lever_arm_estimated)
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

    def test_dense_step_solves_the_damped_system(
        self, loss: RobustLoss, is_lever_arm_estimated: bool
    ) -> None:
        dense, _ = _prior_problem(loss, is_lever_arm_estimated)
        schur, right_side = dense.schur_complement(1e-4)
        elimination = PointElimination.damped(dense.problem.equations, 1e-4)
        step = DenseSchurSolver.create(dense.system_size).solve(elimination)
        assert step is not None
        expected = np.linalg.solve(schur, right_side)
        np.testing.assert_allclose(
            step, expected, rtol=1e-7, atol=1e-9 * largest_magnitude(expected)
        )


@pytest.mark.parametrize(
    "is_lever_arm_estimated", [False, True], ids=["fixed", "estimated"]
)
def test_prior_jacobians_match_finite_differences(is_lever_arm_estimated: bool) -> None:
    """Without a robust correction, J̃ of the priors is the derivative of L r."""
    dense, priors = _prior_problem(TrivialLoss(), is_lever_arm_estimated)
    context = dense.context
    size = dense.system_size
    prior_rows = slice(len(dense.residuals) - 3 * priors.count, None)
    step = 1e-6

    def errors(camera_step: FloatArray) -> FloatArray:
        full_steps = np.zeros_like(dense.state.points)
        stepped = dense.state.stepped(context.layout, camera_step, full_steps)
        assert stepped is not None
        return context.evaluate_priors(stepped).camera_centers.errors.ravel()

    numeric = np.stack(
        [
            (errors(step * unit) - errors(-step * unit)) / (2.0 * step)
            for unit in np.eye(size)
        ],
        axis=1,
    )
    np.testing.assert_allclose(
        dense.jacobian[prior_rows, :size], numeric, rtol=1e-6, atol=1e-7
    )


class TestAdjustment:
    def test_known_lever_arm_recovers_the_truth_without_a_gauge(
        self, scene: Scene
    ) -> None:
        """Exact priors on all images fix the similarity: the truth itself is recovered."""
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(camera_centers=_priors(scene.truth)),
        )
        assert result.termination_reason is not TerminationReason.NO_PROGRESS
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result.reconstruction.points, scene.truth.points, atol=1e-6
        )
        assert result.lever_arms is not None
        np.testing.assert_array_equal(result.lever_arms, LEVER_ARM[np.newaxis])
        residuals = result.camera_center_residuals
        assert residuals is not None
        assert largest_magnitude(residuals.differences) < 1e-6

    def test_estimated_lever_arm_is_recovered(self) -> None:
        """
        Cameras facing all around, with optical axes that do not meet, determine the lever arm.

        Were all axes to meet in one point at one distance, the forward component
        of the lever arm would be indistinguishable from the scale of the scene.
        """
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(camera_centers=_priors(scene.truth, is_lever_arm_estimated=True)),
        )
        assert result.lever_arms is not None
        np.testing.assert_allclose(result.lever_arms, LEVER_ARM[np.newaxis], atol=1e-6)
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )

    def test_lever_arm_per_sensor_is_recovered(self) -> None:
        """Two payloads with their own offsets from the antenna, both estimated."""
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        lever_arms = np.stack([LEVER_ARM, SECOND_LEVER_ARM])
        sensors = np.arange(8) % 2
        antennas = np.where(
            np.equal(sensors, 0)[:, np.newaxis],
            antenna_positions(scene.truth, LEVER_ARM),
            antenna_positions(scene.truth, SECOND_LEVER_ARM),
        )
        priors = CameraCenterPriors(
            image_indices=np.arange(8),
            measurements=PositionMeasurements.isotropic(antennas, 0.01),
            lever_arms=np.zeros((2, 3)),
            lever_arm_indices=sensors,
            is_lever_arm_estimated=True,
        )
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(camera_centers=priors),
        )
        np.testing.assert_array_equal(result.is_lever_arm_determined, [True, True])
        assert result.lever_arms is not None
        np.testing.assert_allclose(result.lever_arms, lever_arms, atol=1e-6)
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )

    def test_fixed_and_estimated_lever_arms_mix(self) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        lever_arms = np.stack([LEVER_ARM, SECOND_LEVER_ARM])
        sensors = np.arange(8) % 2
        antennas = np.where(
            np.equal(sensors, 0)[:, np.newaxis],
            antenna_positions(scene.truth, LEVER_ARM),
            antenna_positions(scene.truth, SECOND_LEVER_ARM),
        )
        priors = CameraCenterPriors(
            image_indices=np.arange(8),
            measurements=PositionMeasurements.isotropic(antennas, 0.01),
            lever_arms=np.stack([LEVER_ARM, np.zeros(3)]),
            lever_arm_indices=sensors,
            is_lever_arm_estimated=np.array([False, True]),
        )
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        result = adjuster.adjust(
            _moved_start(scene), scene.observations, mask, Priors(camera_centers=priors)
        )
        assert result.lever_arms is not None
        np.testing.assert_array_equal(result.lever_arms[:1], lever_arms[:1])
        np.testing.assert_allclose(result.lever_arms[1:], lever_arms[1:], atol=1e-6)
        covariance = adjuster.covariances(
            result.reconstruction, scene.observations, mask, priors=result.priors
        )
        assert covariance.lever_arms is not None
        np.testing.assert_array_equal(covariance.lever_arms[:1], 0.0)
        assert np.all(np.linalg.eigvalsh(covariance.lever_arms[1:]) > 0.0)

    @staticmethod
    def _biased_priors(
        scene: Scene, bias_indices: IntegerArray, bias: FloatArray
    ) -> CameraCenterPriors:
        """Return exact priors shifted by ``bias`` where the flight index is not −1."""
        antennas = antenna_positions(scene.truth, LEVER_ARM)
        shifted = antennas + np.greater_equal(bias_indices, 0)[:, np.newaxis] * bias
        return CameraCenterPriors(
            image_indices=np.arange(scene.truth.image_count),
            measurements=PositionMeasurements.isotropic(shifted, 0.01),
            lever_arms=LEVER_ARM,
            bias_indices=bias_indices,
        )

    def test_flight_bias_is_recovered_against_an_unbiased_flight(self) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        bias = np.array([0.3, -0.2, 0.1])
        flights = np.where(np.arange(8) < 4, -1, 0)
        result = BundleAdjuster().adjust(
            _moved_start(scene),
            scene.observations,
            _free_mask(scene),
            Priors(camera_centers=self._biased_priors(scene, flights, bias)),
        )
        np.testing.assert_array_equal(result.is_bias_determined, [True])
        assert result.biases is not None
        np.testing.assert_allclose(result.biases, bias[np.newaxis], atol=1e-6)
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )

    def test_bias_of_every_prior_is_undetermined_without_control_points(
        self,
    ) -> None:
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        priors = self._biased_priors(
            scene, np.zeros(8, dtype=np.int64), np.array([0.3, -0.2, 0.1])
        )
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        result = adjuster.adjust(
            scene.truth, scene.observations, mask, Priors(camera_centers=priors)
        )
        assert result.gauge_dimension == 3
        np.testing.assert_array_equal(result.is_bias_determined, [False])
        control_points = ControlPoints(
            point_indices=np.array([0, 7, 13]),
            measurements=PositionMeasurements.isotropic(
                scene.truth.points[[0, 7, 13]], 0.01
            ),
            roles=[ControlPointRole.CONTROL] * 3,
        )
        controlled = adjuster.adjust(
            scene.truth,
            scene.observations,
            mask,
            Priors(camera_centers=priors, control_points=control_points),
        )
        assert controlled.gauge_dimension == 0
        np.testing.assert_array_equal(controlled.is_bias_determined, [True])
        assert controlled.biases is not None
        np.testing.assert_allclose(controlled.biases, [[0.3, -0.2, 0.1]], atol=1e-6)
        covariance = adjuster.covariances(
            controlled.reconstruction,
            scene.observations,
            mask,
            priors=controlled.priors,
        )
        assert covariance.biases is not None
        assert np.all(np.linalg.eigvalsh(covariance.biases) > 0.0)

    def test_residuals_are_metric_and_whitened(self, scene: Scene) -> None:
        """Reported residuals are ``C + Rᵀ l − C̄`` and their whitening by the covariance."""
        generator = np.random.default_rng(5)
        truth = scene.truth
        measured = antenna_positions(truth, LEVER_ARM) + generator.normal(
            0.0, 0.02, (truth.image_count, 3)
        )
        deviations = np.array([0.02, 0.03, 0.05])
        priors = CameraCenterPriors(
            image_indices=np.arange(truth.image_count),
            measurements=PositionMeasurements.per_axis(measured, deviations),
            lever_arms=LEVER_ARM,
        )
        result = BundleAdjuster().adjust(
            truth, scene.observations, _free_mask(scene), Priors(camera_centers=priors)
        )
        residuals = result.camera_center_residuals
        assert residuals is not None
        expected = antenna_positions(result.reconstruction, LEVER_ARM) - measured
        np.testing.assert_allclose(residuals.differences, expected, atol=1e-12)
        np.testing.assert_allclose(residuals.whitened, expected / deviations, atol=1e-9)
        np.testing.assert_allclose(
            residuals.squared_norms, np.sum((expected / deviations) ** 2, axis=1)
        )
        np.testing.assert_allclose(
            residuals.root_mean_square, np.sqrt(np.mean(expected**2, axis=0))
        )

    def test_robust_loss_resists_a_wrong_fix(self, scene: Scene) -> None:
        """A Cauchy loss keeps a fix 3 m off from dragging the scene, unlike least squares."""
        truth = scene.truth
        measured = antenna_positions(truth, LEVER_ARM)
        measured[3] += np.array([3.0, -2.0, 1.0])
        errors: list[float] = []
        for loss in (TrivialLoss(), CauchyLoss(scale=2.8)):
            priors = CameraCenterPriors(
                image_indices=np.arange(truth.image_count),
                measurements=PositionMeasurements.isotropic(measured, 0.01),
                lever_arms=LEVER_ARM,
                loss=loss,
            )
            result = BundleAdjuster().adjust(
                _moved_start(scene),
                scene.observations,
                _free_mask(scene),
                Priors(camera_centers=priors),
            )
            errors.append(
                largest_magnitude(
                    camera_centers(result.reconstruction) - camera_centers(truth)
                )
            )
        assert errors[1] < 1e-3 < errors[0]

    @pytest.mark.parametrize("preconditioner", list(Preconditioner))
    def test_linear_solvers_agree(self, preconditioner: Preconditioner) -> None:
        """Dense and iterative steps reach the same minimum of noisy observations and priors."""
        scene = make_scene(image_count=8, point_count=40, seed=0, target_spread=1.0)
        generator = np.random.default_rng(6)
        noisy = Observations.isotropic(
            scene.observations.image_indices,
            scene.observations.point_indices,
            scene.observations.pixels
            + generator.normal(0.0, 0.5, (scene.observations.count, 2)),
            standard_deviation=0.5,
        )
        truth = scene.truth
        priors = CameraCenterPriors(
            image_indices=np.arange(truth.image_count),
            measurements=PositionMeasurements.isotropic(
                antenna_positions(truth, LEVER_ARM)
                + generator.normal(0.0, 0.05, (truth.image_count, 3)),
                0.05,
            ),
            is_lever_arm_estimated=True,
            loss=CauchyLoss(scale=2.8),
        )
        results = [
            BundleAdjuster(
                linear_solver=solver,
                preconditioner=preconditioner,
                forcing_tolerance=1e-3,
                function_tolerance=1e-14,
                parameter_tolerance=1e-14,
                gradient_tolerance=1e-14,
                max_iterations=200,
            ).adjust(
                _moved_start(scene),
                noisy,
                _free_mask(scene),
                Priors(camera_centers=priors),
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
        assert dense.lever_arms is not None and iterative.lever_arms is not None
        np.testing.assert_allclose(iterative.lever_arms, dense.lever_arms, atol=1e-6)

    def test_without_priors_nothing_is_reported(self, scene: Scene) -> None:
        result = BundleAdjuster().adjust(scene.truth, scene.observations, scene.mask)
        assert result.lever_arms is None
        assert result.biases is None
        assert result.camera_center_residuals is None
        covariance = BundleAdjuster().covariances(
            scene.truth, scene.observations, scene.mask
        )
        assert covariance.lever_arms is None and covariance.lever_arm_poses is None
        assert covariance.biases is None and covariance.bias_poses is None

    def test_biases_default_to_empty(self, scene: Scene) -> None:
        priors = _priors(scene.truth)
        assert priors.bias_count == 0
        assert priors.biases.shape == (0, 3)


class TestDegenerateInputs:
    def test_no_priors_behave_as_none(self, scene: Scene) -> None:
        empty = CameraCenterPriors(
            image_indices=np.zeros(0, dtype=np.int64),
            measurements=PositionMeasurements(positions=np.zeros((0, 3))),
        )
        adjuster = BundleAdjuster()
        start = perturbed(scene, seed=2)
        with_empty = adjuster.adjust(
            start, scene.observations, scene.mask, Priors(camera_centers=empty)
        )
        without = adjuster.adjust(start, scene.observations, scene.mask)
        np.testing.assert_array_equal(
            camera_centers(with_empty.reconstruction),
            camera_centers(without.reconstruction),
        )
        assert with_empty.final_cost == without.final_cost
        residuals = with_empty.camera_center_residuals
        assert residuals is not None
        assert residuals.count == 0
        assert np.all(np.isnan(residuals.root_mean_square))

    def test_undetermined_lever_arm_is_reported(self, scene: Scene) -> None:
        """
        When all optical axes meet at one distance, the forward lever arm is the scale.

        The adjustment converges to one of a family of solutions, reports the
        combined direction as gauge freedom, and the covariances are those of
        the minimum-norm solution.
        """
        priors = Priors(
            camera_centers=_priors(scene.truth, is_lever_arm_estimated=True)
        )
        adjuster = BundleAdjuster()
        mask = _free_mask(scene)
        result = adjuster.adjust(scene.truth, scene.observations, mask, priors)
        assert result.termination_reason is not TerminationReason.NO_PROGRESS
        assert result.gauge_dimension == 1
        assert not result.is_lever_arm_determined
        covariance = adjuster.covariances(
            result.reconstruction, scene.observations, mask, priors=result.priors
        )
        assert covariance.gauge_dimension == 1
        assert covariance.lever_arms is not None
        assert np.all(np.isfinite(covariance.lever_arms))

    def test_determined_lever_arm_is_reported(self) -> None:
        scene = make_scene(image_count=8, point_count=30, seed=3, target_spread=1.0)
        priors = Priors(
            camera_centers=_priors(scene.truth, is_lever_arm_estimated=True)
        )
        result = BundleAdjuster().adjust(
            scene.truth, scene.observations, _free_mask(scene), priors
        )
        assert result.gauge_dimension == 0
        assert result.is_lever_arm_determined

    def test_gauge_tolerances_are_settings(self) -> None:
        """A rank tolerance near one counts the weakest directions as free."""
        scene = make_scene(image_count=8, point_count=30, seed=3, target_spread=1.0)
        priors = Priors(
            camera_centers=_priors(scene.truth, is_lever_arm_estimated=True)
        )
        result = BundleAdjuster(
            gauge_rank_tolerance=0.9, gauge_determined_tolerance=1.0
        ).adjust(scene.truth, scene.observations, _free_mask(scene), priors)
        assert result.gauge_dimension > 0
        assert result.is_lever_arm_determined


class TestValidation:
    def test_measurements_reject_invalid_input(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            _ = PositionMeasurements(positions=np.zeros((3, 2)))
        with pytest.raises(ValueError, match="finite"):
            _ = PositionMeasurements(positions=np.full((1, 3), np.nan))
        with pytest.raises(ValueError, match="positive definite"):
            _ = PositionMeasurements(
                positions=np.zeros((2, 3)), covariances=np.diag([1.0, 0.0, 1.0])
            )
        with pytest.raises(ValueError, match="symmetric"):
            _ = PositionMeasurements(
                positions=np.zeros((1, 3)),
                covariances=np.array(
                    [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                ),
            )
        with pytest.raises(ValueError, match="standard deviations"):
            _ = PositionMeasurements.per_axis(np.zeros((2, 3)), np.ones(2))
        with pytest.raises(ValueError, match="standard deviations"):
            _ = PositionMeasurements.isotropic(np.zeros((2, 3)), 0.0)

    def test_measurements_broadcast_covariances(self) -> None:
        measurements = PositionMeasurements.per_axis(
            np.zeros((2, 3)), np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        )
        np.testing.assert_allclose(
            measurements.covariances,
            [np.diag([1.0, 4.0, 9.0]), np.diag([16.0, 25.0, 36.0])],
        )
        np.testing.assert_allclose(
            measurements.whitening_matrices,
            [np.diag([1.0, 0.5, 1.0 / 3.0]), np.diag([0.25, 0.2, 1.0 / 6.0])],
        )
        assert not measurements.positions.flags.writeable

    def test_priors_reject_invalid_input(self) -> None:
        measurements = PositionMeasurements.isotropic(np.zeros((2, 3)), 1.0)
        with pytest.raises(ValueError, match="shape"):
            _ = CameraCenterPriors(
                image_indices=np.array([0]), measurements=measurements
            )
        with pytest.raises(ValueError, match="negative"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, -1]), measurements=measurements
            )
        with pytest.raises(ValueError, match="lever arm"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                lever_arms=np.zeros(2),
            )
        with pytest.raises(ValueError, match="less than 2"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                lever_arms=np.zeros((2, 3)),
                lever_arm_indices=np.array([0, 2]),
            )
        with pytest.raises(ValueError, match="every flight"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                bias_indices=np.array([0, 2]),
            )
        with pytest.raises(ValueError, match="biases"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                bias_indices=np.array([0, 0]),
                biases=np.zeros((2, 3)),
            )
        with pytest.raises(ValueError, match="bias indices"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                bias_indices=np.array([0, -2]),
            )
        with pytest.raises(ValueError, match="must have a prior"):
            _ = CameraCenterPriors(
                image_indices=np.array([0, 1]),
                measurements=measurements,
                lever_arms=np.zeros((2, 3)),
                is_lever_arm_estimated=True,
            )

    def test_adjust_rejects_missing_images(self, scene: Scene) -> None:
        priors = CameraCenterPriors(
            image_indices=np.array([0, scene.truth.image_count]),
            measurements=PositionMeasurements.isotropic(np.zeros((2, 3)), 1.0),
        )
        with pytest.raises(ValueError, match="prior image indices"):
            _ = BundleAdjuster().adjust(
                scene.truth,
                scene.observations,
                scene.mask,
                Priors(camera_centers=priors),
            )
