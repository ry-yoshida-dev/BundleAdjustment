from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import scipy.sparse as sparse
from array_type import FloatArray, IntegerArray


@dataclass(frozen=True)
class KeyedSum:
    """
    Sums of the rows of arrays that share a key, for keys fixed in advance.

    The keys are stored as a sparse matrix of ones, one row per key, so each sum is
    one sparse-dense product in compiled code: faster than ``np.add.at``,
    ``np.bincount`` per entry, and ``np.add.reduceat``, and exact. Rows sorted by
    key make the product stream through memory.

    Parameters
    ----------
    matrix : sparse.csr_array
        Ones at (key, row), with shape (count, rows).
    """

    matrix: sparse.csr_array[np.float64, tuple[int, int]]

    @classmethod
    def from_keys(cls, keys: IntegerArray, count: int) -> KeyedSum:
        """
        Create the sums of rows by ``keys``.

        Parameters
        ----------
        keys : IntegerArray
            Key in [0, count) of each row, with shape (R,).
        count : int
            Number of keys.
        """
        rows = len(keys)
        return cls(
            matrix=sparse.csr_array(
                (
                    np.ones(rows, dtype=np.float64),
                    (keys.astype(np.int64), np.arange(rows, dtype=np.int64)),
                ),
                shape=(count, rows),
            )
        )

    @property
    def count(self) -> int:
        """Return the number of keys."""
        return int(self.matrix.shape[0])

    def apply(self, values: FloatArray) -> FloatArray:
        """
        Return the sums of the rows of ``values`` by key.

        Parameters
        ----------
        values : FloatArray
            Values with shape (R, ...).

        Returns
        -------
        FloatArray
            Sums with shape (count, ...), zero for keys without rows.
        """
        tail = cast(tuple[int, ...], values.shape[1:])
        flat = np.ascontiguousarray(values).reshape(len(values), math.prod(tail))
        return (self.matrix @ flat).reshape(self.count, *tail)
