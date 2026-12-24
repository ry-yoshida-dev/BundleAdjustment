"""Tests for tied intrinsic parameters, against the untied problem with columns summed."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from array_type import BoolArray, FloatArray
from camera_parameter import CameraModel, SingleIntrinsic
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    IntrinsicTie,
    LinearSolver,
    Observations,
    ParameterMask,
    Reconstruction,
    RobustLoss,
    TrivialLoss,
)
from bundle_adjustment.solver import IntrinsicParameterization, ParameterLayout
from bundle_adjustment.solver.batched import integers

from .conftest import FIXED_DISTORTION, Scene, largest_magnitude, make_scene, perturbed
from .dense_reference import dense_problem

SHARED_FOCAL = {0: [("fx", "fy")], 2: [("fx", "fy")]}


def _tied_scene(seed: int, image_count: int = 9, point_count: int = 30) -> Scene:
    """Return a scene of three intrinsics whose pinholes 0 and 2 share fx = fy."""
    scene = make_scene(image_count, point_count, seed, intrinsic_count=3)
    intrinsics = [
        _with_shared_focal(intrinsic) if index != 1 else intrinsic
        for index, intrinsic in enumerate(scene.truth.intrinsics)
    ]
    truth = replace(scene.truth, intrinsics=intrinsics)
    pixels = np.concatenate(
        [
            truth.camera(index).project(truth.points).pixels
            for index in range(truth.image_count)
        ]
    )
    observations = Observations.isotropic(
        scene.observations.image_indices, scene.observations.point_indices, pixels
    )
    mask = ParameterMask.fixing_gauge(
        truth,
        fixed_intrinsic_parameters={
            0: ["skew"],
            1: list(FIXED_DISTORTION),
            2: ["skew"],
        },
        tied_intrinsic_parameters=SHARED_FOCAL,
    )
    return Scene(truth=truth, observations=observations, mask=mask)


def _with_shared_focal(
    intrinsic: SingleIntrinsic[CameraModel],
) -> SingleIntrinsic[CameraModel]:
    parameters = np.array(intrinsic.camera_model.parameters)
    parameters[1] = parameters[0]
    return intrinsic.with_camera_model(
        intrinsic.camera_model.with_parameters(parameters)
    )


def _tied_start(scene: Scene, seed: int) -> Reconstruction[RotationMatrix]:
    """Return the scene disturbed, with the tied focal lengths disturbed together."""
    start = perturbed(scene, seed=seed, scale=0.03)
    intrinsics = [
        _with_shared_focal(intrinsic) if index != 1 else intrinsic
        for index, intrinsic in enumerate(start.intrinsics)
    ]
    return replace(start, intrinsics=intrinsics)


def _untied(mask: ParameterMask) -> ParameterMask:
    return replace(mask, intrinsic_ties=())


def _tie_matrix(tied: ParameterMask) -> FloatArray:
    """
    Return T mapping the tied reduced system to the untied one, ``J_tied = J_untied T``.

    Both systems enumerate the free camera parameters in the same public order, so the
    i-th free parameter maps the untied position to the tied one.
    """
    tied_layout = ParameterLayout.from_mask(tied)
    untied_layout = ParameterLayout.from_mask(_untied(tied))
    matrix = np.zeros((untied_layout.system_size, tied_layout.system_size))
    matrix[untied_layout.free_positions, tied_layout.free_positions] = 1.0
    return matrix


class TestIntrinsicParameterization:
    def test_columns_without_ties_are_the_free_parameters_in_order(self) -> None:
        free = np.array([True, False, True, True, False, True])
        parameterization = IntrinsicParameterization.create(free, ())
        np.testing.assert_array_equal(parameterization.columns, [0, -1, 1, 2, -1, 3])
        derivatives = np.arange(24.0).reshape(2, 2, 6)
        np.testing.assert_array_equal(
            parameterization.reduce(derivatives), derivatives[..., free]
        )

    def test_ties_share_a_column_and_sum_their_derivatives(self) -> None:
        free = np.array([True, True, True, True, True, True, False])
        ties = [(1, 3, 5), (2, 4)]
        parameterization = IntrinsicParameterization.create(free, ties)
        np.testing.assert_array_equal(parameterization.columns, [0, 1, 2, 1, 2, 1, -1])
        assert parameterization.width == 3
        generator = np.random.default_rng(0)
        derivatives = generator.normal(size=(5, 2, 7))
        tie_matrix = np.zeros((7, 3))
        tie_matrix[np.flatnonzero(free), parameterization.columns[free]] = 1.0
        np.testing.assert_allclose(
            parameterization.reduce(derivatives),
            derivatives @ tie_matrix,
            rtol=1e-15,
            atol=1e-15,
        )

    def test_all_fixed_parameters_give_an_empty_block(self) -> None:
        parameterization = IntrinsicParameterization.create(
            np.zeros(4, dtype=np.bool_), [(0, 1)]
        )
        assert parameterization.width == 0
        assert parameterization.reduce(np.ones((3, 2, 4))).shape == (3, 2, 0)


class TestLayout:
    def test_tied_parameters_share_one_system_position(self) -> None:
        scene = _tied_scene(seed=0)
        layout = ParameterLayout.from_mask(scene.mask)
        untied = ParameterLayout.from_mask(_untied(scene.mask))
        assert layout.intrinsic_widths == (3, 6, 3)
        assert untied.intrinsic_widths == (4, 6, 4)
        positions = layout.intrinsic_parameter_positions(0)
        assert positions[0] == positions[1]
        assert len(set(integers(positions))) == 3
        assert layout.camera_parameter_count == untied.camera_parameter_count
        assert layout.camera_unknown_count == untied.camera_unknown_count - 2
        vector = np.arange(layout.system_size, dtype=np.float64)
        step = layout.intrinsic_step(vector, 0)
        assert step[0] == step[1] == vector[positions[0]]
        assert step[4] == 0.0


class TestLinearization:
    @pytest.mark.parametrize(
        "loss", [TrivialLoss(), CauchyLoss(scale=2.0)], ids=["trivial", "cauchy"]
    )
    def test_jacobian_is_the_untied_one_with_tied_columns_summed(
        self, loss: RobustLoss
    ) -> None:
        scene = _tied_scene(seed=1)
        start = _tied_start(scene, seed=2)
        adjuster = BundleAdjuster(loss=loss)
        tied = dense_problem(adjuster, start, scene.observations, scene.mask)
        untied = dense_problem(adjuster, start, scene.observations, _untied(scene.mask))
        tie_matrix = _tie_matrix(scene.mask)
        size = untied.system_size
        np.testing.assert_allclose(
            tied.jacobian[:, : tied.system_size],
            untied.jacobian[:, :size] @ tie_matrix,
            rtol=1e-13,
            atol=1e-13 * largest_magnitude(untied.jacobian),
        )
        np.testing.assert_array_equal(
            tied.jacobian[:, tied.system_size :], untied.jacobian[:, size:]
        )
        np.testing.assert_array_equal(tied.residuals, untied.residuals)


class TestAdjustment:
    @pytest.mark.parametrize(
        "linear_solver",
        [LinearSolver.DENSE_SCHUR, LinearSolver.ITERATIVE_SCHUR],
        ids=["dense", "iterative"],
    )
    def test_recovers_the_truth_with_equal_focal_lengths(
        self, linear_solver: LinearSolver
    ) -> None:
        scene = _tied_scene(seed=3)
        start = _tied_start(scene, seed=4)
        result = BundleAdjuster(linear_solver=linear_solver).adjust(
            start, scene.observations, scene.mask
        )
        assert result.termination_reason.is_converged
        assert result.final_cost < 1e-9
        for index in (0, 2):
            parameters = result.reconstruction.intrinsics[index].camera_model.parameters
            assert parameters[0] == parameters[1]
            np.testing.assert_allclose(
                parameters,
                scene.truth.intrinsics[index].camera_model.parameters,
                rtol=1e-6,
            )

    def test_noisy_solution_is_stationary_for_the_tied_unknowns(self) -> None:
        """At the tied minimum, the gradient along fx + fy vanishes, not along fx - fy."""
        scene = _tied_scene(seed=5)
        generator = np.random.default_rng(6)
        pixels = scene.observations.pixels + generator.normal(
            0.0, 1.0, scene.observations.pixels.shape
        )
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        adjuster = BundleAdjuster(function_tolerance=1e-14, parameter_tolerance=1e-14)
        result = adjuster.adjust(scene.truth, observations, scene.mask)
        untied = dense_problem(
            adjuster, result.reconstruction, observations, _untied(scene.mask)
        )
        gradient = untied.jacobian.T @ untied.residuals
        layout = ParameterLayout.from_mask(_untied(scene.mask))
        scale = largest_magnitude(np.abs(untied.jacobian).T @ np.abs(untied.residuals))
        for index in (0, 2):
            focal = cast(
                list[float],
                gradient[layout.intrinsic_positions(index)[:2]].tolist(),
            )
            assert abs(focal[0] + focal[1]) < 1e-9 * scale
            assert abs(focal[0] - focal[1]) > 1e3 * abs(focal[0] + focal[1])
        intrinsics = result.reconstruction.intrinsics
        assert all(
            intrinsics[index].camera_model.parameters[0]
            == intrinsics[index].camera_model.parameters[1]
            for index in (0, 2)
        )


class TestCovariances:
    def test_match_the_dense_inverse_of_the_tied_system(self) -> None:
        scene = _tied_scene(seed=7)
        start = _tied_start(scene, seed=8)
        adjuster = BundleAdjuster()
        dense = dense_problem(adjuster, start, scene.observations, scene.mask)
        layout = ParameterLayout.from_mask(scene.mask)
        unknowns = np.flatnonzero(~layout.is_pinned)
        size = dense.system_size
        columns = np.concatenate(
            [unknowns, size + np.arange(3 * dense.problem.structure.point_count)]
        )
        jacobian = dense.jacobian[:, columns]
        inverse = np.linalg.inv(jacobian.T @ jacobian)
        expansion = np.searchsorted(unknowns, layout.free_positions)
        expected = inverse[np.ix_(expansion, expansion)]
        covariance = adjuster.covariances(start, scene.observations, scene.mask)
        np.testing.assert_allclose(
            covariance.camera_parameters,
            expected,
            rtol=1e-7,
            atol=1e-9 * largest_magnitude(expected),
        )
        for index in (0, 2):
            intrinsic: FloatArray = covariance.intrinsics[index]
            block: FloatArray = intrinsic[:2, :2]
            np.testing.assert_array_equal(block, np.broadcast_to(block[:1, :1], (2, 2)))
            np.testing.assert_array_equal(intrinsic[:1], intrinsic[1:2])
            assert np.all(block > 0.0)

    def test_variance_factor_counts_tied_parameters_once(self) -> None:
        scene = _tied_scene(seed=9)
        generator = np.random.default_rng(10)
        pixels = scene.observations.pixels + generator.normal(
            0.0, 2.0, scene.observations.pixels.shape
        )
        observations = Observations.isotropic(
            scene.observations.image_indices, scene.observations.point_indices, pixels
        )
        adjuster = BundleAdjuster()
        result = adjuster.adjust(scene.truth, observations, scene.mask)
        covariance = adjuster.covariances(
            result.reconstruction, observations, scene.mask, use_variance_factor=True
        )
        layout = ParameterLayout.from_mask(scene.mask)
        rank = layout.camera_unknown_count + 3 * result.reconstruction.point_count
        redundancy = 2 * observations.count - rank
        residuals: FloatArray = result.residuals
        expected = float(np.sum(residuals * residuals)) / redundancy
        assert covariance.variance_factor == pytest.approx(expected, rel=1e-9)


class TestMask:
    def test_create_ties_by_name(self) -> None:
        scene = _tied_scene(seed=0)
        assert tuple(scene.mask.intrinsic_ties) == (
            IntrinsicTie(intrinsic=0, parameters=(0, 1)),
            IntrinsicTie(intrinsic=2, parameters=(0, 1)),
        )
        assert scene.mask.ties_of(2) == ((0, 1),)
        assert scene.mask.ties_of(1) == ()

    def test_tie_validation(self) -> None:
        with pytest.raises(ValueError, match="two distinct"):
            _ = IntrinsicTie(intrinsic=0, parameters=(1,))
        with pytest.raises(ValueError, match="two distinct"):
            _ = IntrinsicTie(intrinsic=0, parameters=(1, 1))
        with pytest.raises(ValueError, match="non-negative"):
            _ = IntrinsicTie(intrinsic=0, parameters=(-1, 2))
        with pytest.raises(ValueError, match="non-negative"):
            _ = IntrinsicTie(intrinsic=-1, parameters=(0, 1))
        assert IntrinsicTie(intrinsic=0, parameters=(3, 1)).parameters == (1, 3)

    def test_mask_rejects_invalid_ties(self) -> None:
        scene = _tied_scene(seed=0)
        intrinsics: list[BoolArray] = list(scene.mask.intrinsics)
        with pytest.raises(ValueError, match="intrinsic 3"):
            _ = replace(scene.mask, intrinsic_ties=[IntrinsicTie(3, (0, 1))])
        with pytest.raises(ValueError, match="must lie in"):
            _ = replace(scene.mask, intrinsic_ties=[IntrinsicTie(0, (0, 5))])
        with pytest.raises(ValueError, match="overlap"):
            _ = replace(
                scene.mask,
                intrinsic_ties=[IntrinsicTie(0, (0, 1)), IntrinsicTie(0, (1, 2))],
            )
        with pytest.raises(ValueError, match="all free or all fixed"):
            _ = replace(scene.mask, intrinsic_ties=[IntrinsicTie(0, (0, 4))])
        with pytest.raises(ValueError, match="all free or all fixed"):
            _ = ParameterMask.create(
                scene.truth,
                fixed_intrinsic_parameters={0: ["fy"]},
                tied_intrinsic_parameters={0: [("fx", "fy")]},
            )
        with pytest.raises(ValueError, match="parameter name"):
            _ = ParameterMask.create(
                scene.truth, tied_intrinsic_parameters={0: [("fx", "k1")]}
            )
        with pytest.raises(ValueError, match="tied intrinsics"):
            _ = ParameterMask.create(
                scene.truth, tied_intrinsic_parameters={5: [("fx", "fy")]}
            )
        all_fixed = replace(
            scene.mask,
            intrinsics=[np.zeros_like(intrinsics[0]), *intrinsics[1:]],
            intrinsic_ties=[IntrinsicTie(0, (0, 1))],
        )
        all_fixed.validate_for(scene.truth)

    def test_unequal_tied_values_are_rejected(self) -> None:
        scene = make_scene(image_count=6, point_count=10, seed=0, intrinsic_count=3)
        mask = ParameterMask.create(
            scene.truth, tied_intrinsic_parameters={2: [("fx", "fy")]}
        )
        with pytest.raises(ValueError, match="must be equal"):
            mask.validate_for(scene.truth)
        with pytest.raises(ValueError, match="must be equal"):
            _ = BundleAdjuster().adjust(scene.truth, scene.observations, mask)
