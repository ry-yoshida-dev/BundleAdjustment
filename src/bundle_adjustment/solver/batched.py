"""Batched linear algebra with typed results, for stacks of small matrices."""

from __future__ import annotations

from typing import cast

import numpy as np
from array_type import FloatArray, IntegerArray


def transposed(matrices: FloatArray) -> FloatArray:
    """Swap the last two axes."""
    return np.swapaxes(matrices, -1, -2)


def apply(matrices: FloatArray, vectors: FloatArray) -> FloatArray:
    """Return ``matrices @ vectors`` for vectors along the last axis: (..., i, j), (..., j) -> (..., i)."""
    return (matrices @ vectors[..., np.newaxis])[..., 0]


def gram(first: FloatArray, second: FloatArray) -> FloatArray:
    """Return ``first.T @ second`` for each matrix: (..., k, i), (..., k, j) -> (..., i, j)."""
    return transposed(first) @ second


def accumulate(indices: IntegerArray, values: FloatArray, size: int) -> FloatArray:
    """Sum ``values`` into a vector of length ``size`` at ``indices`` of the same shape."""
    return cast(
        FloatArray,
        np.bincount(indices.ravel(), weights=values.ravel(), minlength=size),
    )


def last_axis_length(array: FloatArray | IntegerArray) -> int:
    """Return the length of the last axis."""
    return cast(int, array.shape[-1])
