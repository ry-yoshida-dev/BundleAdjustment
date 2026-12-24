from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray

from ...preconditioner import Preconditioner
from ..block_diagonal_preconditioner import BlockDiagonalPreconditioner
from ..point_elimination import PointElimination
from ..schur_solver import SchurSolver


@dataclass(frozen=True)
class IterativeSchurSolver(SchurSolver):
    """
    Solves the reduced camera system by preconditioned conjugate gradients.

    S is applied implicitly, through the camera blocks and the couplings of the
    items, so neither S nor any product of two observations is formed. The
    iteration stops by the quadratic-model test of Nash and Sofer that Ceres's
    conjugate gradients use: when ``i · (Q_i − Q_{i−1}) / Q_i < η`` for
    ``Q(x) = xᵀ S x / 2 − rᵀ x``, which gives an inexact Newton step whose
    accuracy follows the forcing tolerance η.

    Parameters
    ----------
    preconditioner : Preconditioner
        Blocks of the block-diagonal preconditioner.
    forcing_tolerance : float
        Forcing tolerance η in (0, 1).
    max_iterations : int
        Most conjugate gradient iterations per step.
    """

    preconditioner: Preconditioner
    forcing_tolerance: float
    max_iterations: int

    @override
    def solve(self, elimination: PointElimination) -> FloatArray | None:
        right_side = elimination.reduced_gradient()
        solution = np.zeros_like(right_side)
        if not np.any(right_side):
            return solution
        preconditioner = BlockDiagonalPreconditioner.create(
            self.preconditioner, elimination
        )
        if preconditioner is None:
            return None
        residual = np.array(right_side)
        preconditioned = preconditioner.apply(residual)
        direction = np.array(preconditioned)
        product_norm = float(residual @ preconditioned)
        model = 0.0
        for iteration in range(1, self.max_iterations + 1):
            image = elimination.multiply(direction)
            curvature = float(direction @ image)
            if curvature <= 0.0:
                return None if iteration == 1 else solution
            step = product_norm / curvature
            solution += step * direction
            residual -= step * image
            next_model = -0.5 * float(solution @ (right_side + residual))
            if next_model >= 0.0 or (
                iteration * (next_model - model) / next_model < self.forcing_tolerance
            ):
                break
            model = next_model
            preconditioned = preconditioner.apply(residual)
            next_norm = float(residual @ preconditioned)
            direction = preconditioned + (next_norm / product_norm) * direction
            product_norm = next_norm
        return solution
