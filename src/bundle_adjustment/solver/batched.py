"""Batched linear algebra and conversions with typed results, for stacks of small matrices."""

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


def integers(array: IntegerArray) -> list[int]:
    """Return the entries of an integer array as Python integers."""
    return cast(list[int], array.tolist())


def last_axis_length(array: FloatArray | IntegerArray) -> int:
    """Return the length of the last axis."""
    return cast(int, array.shape[-1])
