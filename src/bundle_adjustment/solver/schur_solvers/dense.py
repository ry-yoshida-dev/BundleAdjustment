from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import FloatArray
from scipy.linalg.lapack import dpotrf, dpotrs

from ..point_elimination import PointElimination
from ..schur_solver import SchurSolver

type Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@dataclass(frozen=True)
class DenseSchurSolver(SchurSolver):
    """
    Forms the reduced camera system densely and solves it by one Cholesky factorization.

    The system is written once per step into a buffer allocated once per
    adjustment, and LAPACK factorizes it in place, so the memory is one C × C
    matrix and the time one factorization, ``C³ / 3`` flops.

    Parameters
    ----------
    buffer : FloatArray
        C-ordered matrix with shape (C, C) for the system and its factor.
    """

    buffer: FloatArray

    @classmethod
    def create(cls, size: int) -> DenseSchurSolver:
        """Allocate the buffer for a system of ``size`` parameters."""
        return cls(buffer=np.zeros((size, size), dtype=np.float64))

    @override
    def solve(self, elimination: PointElimination) -> FloatArray | None:
        right_side = elimination.reduced_gradient()
        if elimination.size == 0:
            return right_side
        elimination.write_upper(self.buffer)
        # The upper triangle of the C-ordered buffer is the lower one of its
        # Fortran-ordered transpose, which LAPACK factorizes without a copy.
        factor, info = dpotrf(
            cast(Matrix, self.buffer.T), lower=1, clean=0, overwrite_a=1
        )
        if info != 0:
            return None
        step, info = dpotrs(factor, cast(Matrix, right_side[:, np.newaxis]), lower=1)
        if info != 0:
            return None
        return np.asarray(step[:, 0], dtype=np.float64)
