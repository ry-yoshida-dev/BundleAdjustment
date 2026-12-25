"""Tests for camera orientation priors, such as IMU attitudes."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from rotation import ExponentialMap, RotationMatrix, RotationVectors

from bundle_adjustment import (
    BundleAdjuster,
    CameraCenterPriors,
    CameraOrientationPriors,
    CauchyLoss,
    Observations,
    OrientationFrame,
    ParameterMask,
    PositionMeasurements,
    Priors,
    Reconstruction,
    RobustLoss,
    TrivialLoss,
)
from bundle_adjustment.solver import PointElimination

from .conftest import (
    FIXED_DISTORTION,
    Scene,
    camera_centers,
    largest_magnitude,
    make_scene,
    perturbed,
)
from .dense_reference import DenseProblem, dense_problem

FIXED_PARAMETERS = {0: ["skew"], 1: list(FIXED_DISTORTION)}
FRAME_IDS = ["camera", "world"]


def _rotations(reconstruction: Reconstruction[RotationMatrix]) -> FloatArray:
    return np.stack(
        [extrinsic.rotation_matrix for extrinsic in reconstruction.extrinsics]
    )


def _orientation_priors(
    truth: Reconstruction[RotationMatrix],
    frame: OrientationFrame,
    images: list[int],
    noise: float = 0.0,
    seed: int = 0,
    loss: RobustLoss | None = None,
) -> CameraOrientationPriors:
    """Return priors of the true orientations, rotated by errors of size ``noise``."""
    generator = np.random.default_rng(seed)
    errors = RotationVectors(
        value=generator.normal(0.0, noise, (len(images), 3))
    ).rotation_matrix
    return CameraOrientationPriors(
        image_indices=np.array(images),
        rotations=errors @ _rotations(truth)[images],
        covariances=np.array(
            [[4e-4, 1e-4, 0.0], [1e-4, 9e-4, 0.0], [0.0, 0.0, 2.5e-3]]
        ),
        frame=frame,
        loss=TrivialLoss() if loss is None else loss,
    )


def _free_mask(scene: Scene) -> ParameterMask:
    return ParameterMask.create(
        scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
    )


def _orientation_problem(
    frame: OrientationFrame, loss: RobustLoss
) -> tuple[DenseProblem, CameraOrientationPriors]:
    """
    Return a disturbed scene with large orientation errors and its dense problem.

    One prior image has a fixed rotation and one a fixed pose, so their prior rows
    have pinned or no pose columns.
    """
    scene = make_scene(image_count=9, point_count=30, seed=2, intrinsic_count=3)
    start = perturbed(scene, seed=3, scale=0.2)
    mask = ParameterMask.create(
        start,
        fixed_poses=[4],
        fixed_rotations=[2],
        fixed_intrinsic_parameters=FIXED_PARAMETERS,
    )
    priors = _orientation_priors(
        scene.truth, frame, [0, 2, 2, 4, 6, 7], noise=0.5, seed=4, loss=loss
    )
    adjuster = BundleAdjuster(loss=CauchyLoss(scale=2.0))
    dense = dense_problem(
        adjuster, start, scene.observations, mask, orientation_priors=priors
    )
    return dense, priors


@pytest.mark.parametrize("frame", list(OrientationFrame), ids=FRAME_IDS)
@pytest.mark.parametrize(
    "loss", [TrivialLoss(), CauchyLoss(scale=1.0)], ids=["trivial", "cauchy"]
)
class TestLinearization:
    def test_gradient_matches_finite_differences(
        self, frame: OrientationFrame, loss: RobustLoss
    ) -> None:
        dense, _ = _orientation_problem(frame, loss)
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
        self, frame: OrientationFrame, loss: RobustLoss
    ) -> None:
        dense, _ = _orientation_problem(frame, loss)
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
        self, frame: OrientationFrame, loss: RobustLoss
    ) -> None:
        dense, _ = _orientation_problem(frame, loss)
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


@pytest.mark.parametrize("frame", list(OrientationFrame), ids=FRAME_IDS)
def test_prior_jacobians_match_finite_differences(frame: OrientationFrame) -> None:
    """At errors of half a radian, J̃ of the priors is the derivative of L r."""
    dense, priors = _orientation_problem(frame, TrivialLoss())
    context = dense.context
    size = dense.system_size
    prior_rows = slice(len(dense.residuals) - 3 * priors.count, None)
    step = 1e-6

    def errors(camera_step: FloatArray) -> FloatArray:
        stepped = dense.state.stepped(
            context.layout, camera_step, np.zeros_like(dense.state.points)
        )
        assert stepped is not None
        return context.evaluate_priors(stepped).orientations.errors.ravel()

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


def test_frames() -> None:
    measured = RotationVectors(value=np.array([[0.3, -0.2, 0.5]])).rotation_matrix
    np.testing.assert_array_equal(
        OrientationFrame.CAMERA.frame_rotations(measured), np.eye(3)[np.newaxis]
    )
    np.testing.assert_array_equal(
        OrientationFrame.WORLD.frame_rotations(measured),
        np.swapaxes(measured, -1, -2),
    )


class TestAdjustment:
    def test_orientations_fix_the_rotation_of_the_gauge(self, scene: Scene) -> None:
        priors = Priors(
            camera_orientations=_orientation_priors(
                scene.truth, OrientationFrame.CAMERA, list(range(8))
            )
        )
        result = BundleAdjuster().adjust(
            scene.truth, scene.observations, _free_mask(scene), priors
        )
        assert result.gauge_dimension == 4
        residuals = result.camera_orientation_residuals
        assert residuals is not None
        np.testing.assert_allclose(residuals.differences, 0.0, atol=1e-8)

    @pytest.mark.parametrize("frame", list(OrientationFrame), ids=FRAME_IDS)
    def test_orientations_complete_two_camera_centers(
        self, frame: OrientationFrame
    ) -> None:
        """Two camera centers leave the rotation about their line, which orientations fix."""
        scene = make_scene(image_count=8, point_count=40, seed=5)
        start = perturbed(scene, seed=6, scale=0.05)
        priors = Priors(
            camera_centers=CameraCenterPriors(
                image_indices=np.array([1, 5]),
                measurements=PositionMeasurements.isotropic(
                    camera_centers(scene.truth)[[1, 5]], 0.001
                ),
            ),
            camera_orientations=_orientation_priors(scene.truth, frame, [0, 3]),
        )
        mask = ParameterMask.create(
            scene.truth, fixed_intrinsic_parameters=FIXED_PARAMETERS
        )
        result = BundleAdjuster().adjust(start, scene.observations, mask, priors)
        assert result.gauge_dimension == 0
        np.testing.assert_allclose(
            camera_centers(result.reconstruction),
            camera_centers(scene.truth),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            _rotations(result.reconstruction), _rotations(scene.truth), atol=1e-6
        )

    def test_covariances_match_monte_carlo(self) -> None:
        """Noisy pixels, fixes, and attitudes spread the rotations as predicted."""
        scene = make_scene(image_count=8, point_count=30, seed=11, target_spread=1.0)
        mask = ParameterMask.create(scene.truth, fixed_intrinsics=[0, 1])
        standard_deviations = np.array([0.002, 0.003, 0.004])
        centers = camera_centers(scene.truth)
        rotations = _rotations(scene.truth)

        def priors(measured_centers: FloatArray, measured: FloatArray) -> Priors:
            return Priors(
                camera_centers=CameraCenterPriors(
                    image_indices=np.arange(8),
                    measurements=PositionMeasurements.isotropic(measured_centers, 0.05),
                ),
                camera_orientations=CameraOrientationPriors.per_axis(
                    np.arange(8), measured, standard_deviations, OrientationFrame.WORLD
                ),
            )

        adjuster = BundleAdjuster()
        covariance = adjuster.covariances(
            scene.truth, scene.observations, mask, priors=priors(centers, rotations)
        )
        generator = np.random.default_rng(7)
        samples: list[FloatArray] = []
        for _ in range(150):
            observations = Observations.isotropic(
                scene.observations.image_indices,
                scene.observations.point_indices,
                scene.observations.pixels
                + generator.normal(0.0, 1.0, scene.observations.pixels.shape),
            )
            world_errors = generator.normal(0.0, 1.0, (8, 3)) * standard_deviations
            # A world-frame error w rotates R̄ to R̄ exp(−[w]×) on the world side.
            measured = rotations @ ExponentialMap.to_matrices(-world_errors)
            result = adjuster.adjust(
                scene.truth,
                observations,
                mask,
                priors(centers + generator.normal(0.0, 0.05, (8, 3)), measured),
            )
            refined = _rotations(result.reconstruction)
            samples.append(
                ExponentialMap.from_matrices(refined @ np.swapaxes(rotations, 1, 2))[
                    :3
                ].ravel()
            )
        spread = np.std(np.stack(samples), axis=0)
        predicted = np.sqrt(
            np.diagonal(covariance.poses[:3, :3, :3], axis1=1, axis2=2)
        ).ravel()
        np.testing.assert_allclose(spread, predicted, rtol=0.2)

    def test_robust_loss_resists_a_wrong_attitude(self, scene: Scene) -> None:
        start = perturbed(scene, seed=8, scale=0.02)
        wrong = _orientation_priors(
            scene.truth, OrientationFrame.CAMERA, list(range(8))
        )
        rotations = np.array(wrong.rotations)
        rotations[2] = (
            RotationVectors(value=np.array([[0.0, 0.0, 0.5]])).rotation_matrix[0]
            @ rotations[2]
        )
        priors = Priors(
            camera_centers=CameraCenterPriors(
                image_indices=np.arange(8),
                measurements=PositionMeasurements.isotropic(
                    camera_centers(scene.truth), 0.001
                ),
            ),
            camera_orientations=CameraOrientationPriors(
                image_indices=wrong.image_indices,
                rotations=rotations,
                covariances=wrong.covariances,
                loss=CauchyLoss(scale=2.8),
            ),
        )
        result = BundleAdjuster().adjust(
            start, scene.observations, _free_mask(scene), priors
        )
        np.testing.assert_allclose(
            _rotations(result.reconstruction), _rotations(scene.truth), atol=1e-3
        )


class TestValidation:
    def test_rejects_invalid_priors(self) -> None:
        rotations = np.stack([np.eye(3), np.eye(3)])
        with pytest.raises(ValueError, match="shape"):
            _ = CameraOrientationPriors(
                image_indices=np.array([0]), rotations=rotations, covariances=np.eye(3)
            )
        with pytest.raises(ValueError, match="orthogonal"):
            _ = CameraOrientationPriors(
                image_indices=np.array([0, 1]),
                rotations=2.0 * rotations,
                covariances=np.eye(3),
            )
        with pytest.raises(ValueError, match="determinant"):
            _ = CameraOrientationPriors(
                image_indices=np.array([0, 1]),
                rotations=-rotations,
                covariances=np.eye(3),
            )
        with pytest.raises(ValueError, match="positive definite"):
            _ = CameraOrientationPriors(
                image_indices=np.array([0, 1]),
                rotations=rotations,
                covariances=-np.eye(3),
            )

    def test_adjust_rejects_missing_images(self, scene: Scene) -> None:
        priors = CameraOrientationPriors(
            image_indices=np.array([scene.truth.image_count]),
            rotations=np.eye(3)[np.newaxis],
            covariances=np.eye(3),
        )
        with pytest.raises(ValueError, match="orientation prior image indices"):
            _ = BundleAdjuster().adjust(
                scene.truth,
                scene.observations,
                scene.mask,
                Priors(camera_orientations=priors),
            )
