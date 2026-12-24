from __future__ import annotations

from enum import Enum


class LinearSolver(Enum):
    """
    How each Levenberg-Marquardt step solves the normal equations.

    Both eliminate the points first, which leaves the reduced camera system
    ``S Δc = r`` with the Schur complement ``S = U − W V⁻¹ Wᵀ`` of the point
    blocks; they differ in how that system is solved.

    Attributes
    ----------
    DENSE_SCHUR : LinearSolver
        Forms S as a dense matrix from the block pairs of covisible parameters and
        solves it by one in-place Cholesky factorization. Exact, and the fastest
        while the free camera parameters C number a few thousand: memory grows with
        C² and time with C³ (about 6 · images + intrinsic parameters). The default,
        and the choice for local bundle adjustment.
    ITERATIVE_SCHUR : LinearSolver
        Solves S by preconditioned conjugate gradients, applying S implicitly per
        observation without forming it, and stops at the inexact-Newton tolerance
        ``forcing_tolerance``. Memory and time per iteration grow linearly with the
        observations, so it scales to global bundle adjustment of thousands of
        images, at the price of inexact steps and more iterations on weakly
        connected scenes.
    """

    DENSE_SCHUR = "dense_schur"
    ITERATIVE_SCHUR = "iterative_schur"

    @property
    def is_reduced_system_formed(self) -> bool:
        """
        Whether the solver forms the reduced camera system explicitly.

        Returns
        -------
        bool
            ``True`` only for ``DENSE_SCHUR``, whose memory grows with C².
        """
        match self:
            case LinearSolver.DENSE_SCHUR:
                return True
            case LinearSolver.ITERATIVE_SCHUR:
                return False

    @property
    def is_exact(self) -> bool:
        """
        Whether each step solves the damped normal equations to rounding.

        Returns
        -------
        bool
            ``False`` only for ``ITERATIVE_SCHUR``, which stops at a tolerance.
        """
        return self.is_reduced_system_formed
