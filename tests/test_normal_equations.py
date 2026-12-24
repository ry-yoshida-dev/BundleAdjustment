"""Tests for the blockwise normal equations and the point elimination."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast, override

import numpy as np
import pytest
from array_type import FloatArray, IntegerArray

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    HuberLoss,
    ParameterMask,
    RobustLoss,
)
from bundle_adjustment.solver import PointElimination

from .conftest import Scene, largest_magnitude, make_scene, perturbed
from .dense_reference import DenseProblem, dense_problem


@dataclass(frozen=True)
class QuadraticGrowthLoss(RobustLoss):
    """ρ(s) = s + s² / 20: convex, so the corrector's ρ'' term applies."""

    @override
    def costs(self, squared_norms: FloatArray) -> FloatArray:
        return squared_norms + squared_norms**2 / 20.0

    @override
    def weights(self, squared_norms: FloatArray) -> FloatArray:
        return 1.0 + squared_norms / 10.0

    @override
    def second_derivatives(self, squared_norms: FloatArray) -> FloatArray:
        return np.full_like(squared_norms, 0.1)


LOSSES: list[RobustLoss] = [
    BundleAdjuster().loss,
    HuberLoss(scale=1.0),
    CauchyLoss(scale=2.0),
    QuadraticGrowthLoss(),
]


def _relative_error(actual: FloatArray, expected: FloatArray) -> float:
    return largest_magnitude(actual - expected) / largest_magnitude(expected)


def _three_camera_problem(
    loss: RobustLoss, chunk_entries: int = 4_000_000
) -> DenseProblem:
    """
    Return a disturbed scene of three intrinsics with mixed fixed parameters.

    Two pinhole intrinsics share a block width; one image has a fixed rotation
    and one a fixed center coordinate, which pins entries of their pose blocks;
    two points are fixed.
    """
    scene = make_scene(image_count=9, point_count=30, seed=2, intrinsic_count=3)
    start = perturbed(scene, seed=3, scale=0.2)
    mask = ParameterMask.create(
        start,
        fixed_poses=[0],
        fixed_rotations=[4],
        fixed_center_coordinates={1: [2], 5: [0, 1]},
        fixed_intrinsic_parameters={
            0: ["skew"],
            1: ["skew", "p1", "k3"],
            2: ["skew", "cy"],
        },
        fixed_points=[3, 11],
    )
    adjuster = BundleAdjuster(loss=loss, chunk_entries=chunk_entries)
    return dense_problem(adjuster, start, scene.observations, mask)


@pytest.mark.parametrize("loss", LOSSES, ids=[type(loss).__name__ for loss in LOSSES])
class TestPointElimination:
    def test_reduced_system_matches_dense_elimination(self, loss: RobustLoss) -> None:
        """The blockwise Schur complement equals the dense one to rounding."""
        dense = _three_camera_problem(loss)
        expected, expected_right = dense.schur_complement(1e-3)
        elimination = PointElimination.damped(dense.problem.equations, 1e-3)
        upper = np.zeros_like(expected)
        elimination.write_upper(upper)
        formed = np.triu(upper) + np.triu(upper, 1).T
        assert _relative_error(formed, expected) < 1e-12
        assert _relative_error(elimination.reduced_gradient(), expected_right) < 1e-12

    def test_implicit_product_matches(self, loss: RobustLoss) -> None:
        dense = _three_camera_problem(loss)
        expected, _ = dense.schur_complement(1e-2)
        elimination = PointElimination.damped(dense.problem.equations, 1e-2)
        vector = np.random.default_rng(0).standard_normal(dense.system_size)
        assert _relative_error(elimination.multiply(vector), expected @ vector) < 1e-12

    def test_diagonal_blocks(self, loss: RobustLoss) -> None:
        """Blocks of S and of the damped U match their dense counterparts."""
        dense = _three_camera_problem(loss)
        schur, _ = dense.schur_complement(1e-3)
        size = dense.system_size
        camera = dense.damped_matrix(1e-3)[:size, :size]
        elimination = PointElimination.damped(dense.problem.equations, 1e-3)
        groups = dense.problem.structure.groups
        for is_schur, reference in ((True, schur), (False, camera)):
            for group, blocks in zip(
                groups, elimination.diagonal_blocks(is_schur), strict=True
            ):
                for index in range(group.block_count):
                    positions = cast(IntegerArray, group.positions[index])
                    np.testing.assert_allclose(
                        blocks[index : index + 1],
                        reference[np.ix_(positions, positions)][np.newaxis],
                        atol=1e-12 * largest_magnitude(reference),
                    )

    def test_point_steps_solve_the_full_system(self, loss: RobustLoss) -> None:
        """Back-substitution gives the step of the full damped system."""
        dense = _three_camera_problem(loss)
        size = dense.system_size
        full = np.linalg.solve(dense.damped_matrix(1e-3), dense.gradient)
        elimination = PointElimination.damped(dense.problem.equations, 1e-3)
        schur, right_side = dense.schur_complement(1e-3)
        camera_step = np.linalg.solve(schur, right_side)
        points = elimination.point_steps(camera_step).ravel()
        assert _relative_error(camera_step, full[:size]) < 1e-9
        assert _relative_error(points, full[size:]) < 1e-9

    def test_model_decrease(self, loss: RobustLoss) -> None:
        """Row decreases sum to gᵀh − hᵀ J̃ᵀJ̃ h / 2 for any step."""
        dense = _three_camera_problem(loss)
        size = dense.system_size
        generator = np.random.default_rng(1)
        equations = dense.problem.equations
        camera_step = generator.standard_normal(size) * 1e-3
        camera_step[dense.is_pinned] = 0.0
        point_steps = generator.standard_normal(
            (dense.problem.structure.point_count, 3)
        )
        step = np.concatenate([camera_step, point_steps.ravel()])
        expected = dense.gradient @ step - 0.5 * step @ dense.normal_matrix @ step
        decrease = float(np.sum(equations.model_decreases(camera_step, point_steps)))
        assert decrease == pytest.approx(expected, rel=1e-10)


class TestCorrector:
    def test_gradient_is_exact(self) -> None:
        """J̃ᵀ ẽ is the gradient ρ' Jᵀ e of the robust cost, with or without ρ''."""
        for loss in LOSSES:
            robust = _three_camera_problem(loss)
            plain = _three_camera_problem(BundleAdjuster().loss)
            rows = 2 * plain.problem.structure.row_count
            errors = plain.residuals
            squared = errors[0:rows:2] ** 2 + errors[1:rows:2] ** 2
            weights = np.repeat(loss.weights(squared), 2)
            expected = -plain.jacobian.T @ (weights * errors)
            np.testing.assert_allclose(
                robust.gradient,
                expected,
                rtol=1e-10,
                atol=1e-10 * largest_magnitude(expected),
            )

    def test_normal_matrix_includes_the_second_derivative(self) -> None:
        """With ρ'' > 0, J̃ᵀ J̃ = Σ ρ' JᵀJ + 2 ρ'' (Jᵀe)(eᵀJ)."""
        loss = QuadraticGrowthLoss()
        robust = _three_camera_problem(loss)
        plain = _three_camera_problem(BundleAdjuster().loss)
        expected = np.zeros_like(robust.normal_matrix)
        for row in range(plain.problem.structure.row_count):
            jacobian = plain.jacobian[2 * row : 2 * row + 2]
            error = plain.residuals[2 * row : 2 * row + 2]
            squared = np.array([error @ error])
            gradient = jacobian.T @ error
            expected += float(np.sum(loss.weights(squared))) * jacobian.T @ jacobian
            expected += (
                2.0
                * float(np.sum(loss.second_derivatives(squared)))
                * np.outer(gradient, gradient)
            )
        assert _relative_error(robust.normal_matrix, expected) < 1e-12


def test_chunks_do_not_change_the_system() -> None:
    """Bounding the entries per chunk sums the same blocks."""
    loss = CauchyLoss(scale=2.0)
    default = _three_camera_problem(loss)
    chunked = _three_camera_problem(loss, chunk_entries=200)
    first = PointElimination.damped(default.problem.equations, 1e-3)
    second = PointElimination.damped(chunked.problem.equations, 1e-3)
    size = default.system_size
    upper, chunked_upper = np.zeros((size, size)), np.zeros((size, size))
    first.write_upper(upper)
    second.write_upper(chunked_upper)
    np.testing.assert_allclose(
        chunked_upper, upper, rtol=1e-13, atol=1e-13 * largest_magnitude(upper)
    )


def test_fixed_points_are_not_eliminated(scene: Scene) -> None:
    mask = replace(scene.mask, points=np.arange(scene.truth.point_count) % 4 != 0)
    dense = dense_problem(BundleAdjuster(), scene.truth, scene.observations, mask)
    structure = dense.problem.structure
    np.testing.assert_array_equal(structure.points, np.flatnonzero(mask.points))
    assert (
        structure.eliminated_count
        == int(np.count_nonzero(mask.points)) * scene.truth.image_count
    )
