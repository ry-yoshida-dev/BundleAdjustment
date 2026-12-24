"""Tests for the solvers of the reduced camera system."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray

from bundle_adjustment import BundleAdjuster, CauchyLoss, LinearSolver, Preconditioner
from bundle_adjustment.solver import PointElimination
from bundle_adjustment.solver.schur_solvers import (
    DenseSchurSolver,
    IterativeSchurSolver,
)

from .conftest import largest_magnitude, make_scene, perturbed
from .dense_reference import DenseProblem, dense_problem


def _problem() -> DenseProblem:
    scene = make_scene(image_count=10, point_count=40, seed=4, intrinsic_count=3)
    start = perturbed(scene, seed=5, scale=0.1)
    return dense_problem(
        BundleAdjuster(loss=CauchyLoss(scale=3.0)),
        start,
        scene.observations,
        scene.mask,
    )


@pytest.mark.parametrize("damping", [1e-1, 1e-4, 1e-8])
def test_dense_solves_the_reduced_system(damping: float) -> None:
    dense = _problem()
    schur, right_side = dense.schur_complement(damping)
    expected = np.linalg.solve(schur, right_side)
    elimination = PointElimination.damped(dense.problem.equations, damping)
    step = DenseSchurSolver.create(dense.system_size).solve(elimination)
    assert step is not None
    np.testing.assert_allclose(
        step, expected, rtol=1e-8, atol=1e-10 * largest_magnitude(expected)
    )
    np.testing.assert_array_equal(step[dense.is_pinned], 0.0)


@pytest.mark.parametrize("preconditioner", list(Preconditioner))
@pytest.mark.parametrize("damping", [1e-1, 1e-4])
def test_iterative_agrees_with_dense(
    preconditioner: Preconditioner, damping: float
) -> None:
    """
    With a tight forcing tolerance the conjugate gradients reach the direct step.

    The quadratic model agrees to rounding; the step itself as far as the model's
    curvature resolves it.
    """
    dense = _problem()
    elimination = PointElimination.damped(dense.problem.equations, damping)
    direct = DenseSchurSolver.create(dense.system_size).solve(elimination)
    iterative = IterativeSchurSolver(preconditioner, 1e-14, 2000).solve(elimination)
    assert direct is not None and iterative is not None
    schur, right_side = dense.schur_complement(damping)

    def model(step: FloatArray) -> float:
        return float(0.5 * step @ schur @ step - right_side @ step)

    assert model(iterative) == pytest.approx(model(direct), rel=1e-10)
    np.testing.assert_allclose(
        iterative, direct, rtol=1e-3, atol=1e-4 * largest_magnitude(direct)
    )


def test_loose_forcing_tolerance_stops_early() -> None:
    """The inexact step still decreases the quadratic model."""
    dense = _problem()
    elimination = PointElimination.damped(dense.problem.equations, 1e-4)
    loose = IterativeSchurSolver(Preconditioner.SCHUR_JACOBI, 0.5, 500).solve(
        elimination
    )
    assert loose is not None
    schur, right_side = dense.schur_complement(1e-4)
    assert 0.5 * loose @ schur @ loose - right_side @ loose < 0.0


def test_the_enum_selects_the_solver() -> None:
    assert LinearSolver.DENSE_SCHUR.is_reduced_system_formed
    assert LinearSolver.DENSE_SCHUR.is_exact
    assert not LinearSolver.ITERATIVE_SCHUR.is_reduced_system_formed
    assert Preconditioner.SCHUR_JACOBI.is_schur_complement_block
    assert not Preconditioner.BLOCK_JACOBI.is_schur_complement_block
