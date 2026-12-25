from __future__ import annotations

from enum import Enum


class Preconditioner(Enum):
    """
    Block-diagonal preconditioner of the conjugate gradients of ``ITERATIVE_SCHUR``.

    Both invert one block per image pose (6 × 6), one per intrinsic (its free
    parameters), and one 3 × 3 block per auxiliary parameter: estimated lever
    arms, flight biases, and the endpoints of scale bars. They differ in the
    matrix the blocks come from.

    Attributes
    ----------
    BLOCK_JACOBI : Preconditioner
        Blocks of the damped camera matrix U, before the points are eliminated.
        Free once the normal equations exist, but blind to the coupling through
        the points, so the conjugate gradients take more iterations.
    SCHUR_JACOBI : Preconditioner
        Blocks of the damped Schur complement S itself, which subtract each
        observation's own coupling through its point. Costs one extra pass over the
        observations per step and usually saves many iterations. The default.
    """

    BLOCK_JACOBI = "block_jacobi"
    SCHUR_JACOBI = "schur_jacobi"

    @property
    def is_schur_complement_block(self) -> bool:
        """
        Whether the blocks come from the Schur complement rather than from U.

        Returns
        -------
        bool
            ``True`` only for ``SCHUR_JACOBI``.
        """
        match self:
            case Preconditioner.BLOCK_JACOBI:
                return False
            case Preconditioner.SCHUR_JACOBI:
                return True
