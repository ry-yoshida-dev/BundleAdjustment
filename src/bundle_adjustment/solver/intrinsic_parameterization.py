from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .batched import integers


@dataclass(frozen=True)
class IntrinsicParameterization:
    """
    Columns of one intrinsic's block in the reduced camera system.

    The camera model parameters p of the intrinsic move as ``p = p₀ + T θ`` for the
    block's unknowns θ, where T is the 0/1 matrix with ``T[i, c] = 1`` when parameter
    i belongs to column c. A free parameter has a column of its own unless it is tied,
    in which case it shares the column of its tie; a fixed parameter has none. The
    block's Jacobian is then ``J T``, the tied parameters' Jacobian columns summed,
    and the covariance of p is ``T Σ_θ Tᵀ``, in which tied parameters are perfectly
    correlated. Columns follow the parameter order of their first member, so without
    ties they are the free parameters in order.

    Parameters
    ----------
    columns : IntegerArray
        Column of each camera model parameter in the block, −1 for fixed ones, with
        shape (P,).
    """

    columns: IntegerArray

    @classmethod
    def create(
        cls, free: BoolArray, ties: Sequence[tuple[int, ...]]
    ) -> IntrinsicParameterization:
        """
        Create the columns of one intrinsic, numbering its unknowns.

        Parameters
        ----------
        free : BoolArray
            Whether each camera model parameter is free, with shape (P,).
        ties : Sequence[tuple[int, ...]]
            Disjoint, sorted groups of parameters refined as one unknown, each all
            free or all fixed.
        """
        leaders = np.arange(len(free), dtype=np.int64)
        for tie in ties:
            leaders[list(tie)] = tie[0]
        is_leading: BoolArray = np.logical_and(
            free, np.equal(leaders, np.arange(len(free)))
        )
        leader_columns: IntegerArray = np.cumsum(is_leading, dtype=np.int64) - 1
        return cls(columns=np.where(free, leader_columns[leaders], -1).astype(np.int64))

    @cached_property
    def is_free(self) -> BoolArray:
        """Return whether each camera model parameter is free, with shape (P,)."""
        return self.columns >= 0

    @property
    def parameter_count(self) -> int:
        """Return the number P of camera model parameters."""
        return len(self.columns)

    @cached_property
    def width(self) -> int:
        """Return the number of unknowns, the block width."""
        return int(np.max(self.columns, initial=-1)) + 1

    @cached_property
    def _leaders(self) -> IntegerArray:
        """Return the first parameter of each column, with shape (width,)."""
        free = np.flatnonzero(self.is_free)
        _, first = np.unique(self.columns[free], return_index=True)
        return free[first]

    @cached_property
    def _follower_levels(self) -> tuple[tuple[IntegerArray, IntegerArray], ...]:
        """
        Return the tied parameters after the first of each column, in levels.

        Level k holds the (k + 1)-th further member of every tie that has one, as
        parameters and their columns, so the columns within a level are distinct and
        one vectorized addition per level sums every tie.
        """
        is_follower: BoolArray = self.is_free.copy()
        is_follower[self._leaders] = False
        followers: IntegerArray = np.flatnonzero(is_follower)
        follower_columns: IntegerArray = self.columns[followers]
        ranks = np.array(
            [
                np.count_nonzero(np.equal(follower_columns[:position], column))
                for position, column in enumerate(integers(follower_columns))
            ],
            dtype=np.int64,
        )
        return tuple(
            (followers[ranks == rank], follower_columns[ranks == rank])
            for rank in range(int(np.max(ranks, initial=-1)) + 1)
        )

    def reduce(self, derivatives: FloatArray) -> FloatArray:
        """
        Return the Jacobian of the block's unknowns, ``J T``.

        Parameters
        ----------
        derivatives : FloatArray
            Derivatives with respect to every camera model parameter, with shape
            (..., P).

        Returns
        -------
        FloatArray
            Derivatives with respect to each unknown, the sum over its parameters,
            with shape (..., width).
        """
        reduced = derivatives[..., self._leaders]
        for parameters, columns in self._follower_levels:
            reduced[..., columns] += derivatives[..., parameters]
        return reduced
