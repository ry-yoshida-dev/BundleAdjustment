from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from ..preconditioner import Preconditioner
from .batched import apply, transposed
from .block_group import BlockGroup
from .point_elimination import PointElimination


@dataclass(frozen=True)
class BlockDiagonalPreconditioner:
    """
    Inverse of the diagonal blocks of the reduced camera system or of U.

    Parameters
    ----------
    groups : tuple[BlockGroup, ...]
        Block groups of the system.
    inverse_blocks : tuple[FloatArray, ...]
        Inverse of each diagonal block of each group, with shape (n_g, w_g, w_g).
    """

    groups: tuple[BlockGroup, ...]
    inverse_blocks: tuple[FloatArray, ...]

    @classmethod
    def create(
        cls, kind: Preconditioner, elimination: PointElimination
    ) -> BlockDiagonalPreconditioner | None:
        """
        Invert the blocks ``kind`` selects, or return None if one is not positive definite.

        Parameters
        ----------
        kind : Preconditioner
            Which matrix the blocks come from.
        elimination : PointElimination
            Damped system with the points eliminated.
        """
        inverses: list[FloatArray] = []
        for blocks in elimination.diagonal_blocks(kind.is_schur_complement_block):
            values, vectors = np.linalg.eigh(blocks)
            if np.any(values <= 0.0):
                return None
            inverses.append((vectors / values[:, np.newaxis, :]) @ transposed(vectors))
        return cls(
            groups=elimination.equations.structure.groups,
            inverse_blocks=tuple(inverses),
        )

    def apply(self, vector: FloatArray) -> FloatArray:
        """Return the preconditioned vector, with the shape of ``vector``."""
        result = np.empty_like(vector)
        for group, inverse in zip(self.groups, self.inverse_blocks, strict=True):
            result[group.positions] = apply(inverse, vector[group.positions])
        return result
