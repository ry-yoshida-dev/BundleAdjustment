"""Tests for the precomputed sums of the solver."""

from __future__ import annotations

import numpy as np

from bundle_adjustment.solver.keyed_sum import KeyedSum
from bundle_adjustment.solver.pair_product_sum import PairProductSum


def test_keyed_sum_matches_add_at() -> None:
    generator = np.random.default_rng(0)
    keys = generator.integers(0, 7, 50)
    values = generator.standard_normal((50, 2, 3))
    expected = np.zeros((9, 2, 3))
    np.add.at(expected, keys, values)
    np.testing.assert_allclose(KeyedSum.from_keys(keys, 9).apply(values), expected)


def test_keyed_sum_of_nothing() -> None:
    assert KeyedSum.from_keys(np.zeros(0, dtype=np.int64), 3).apply(
        np.zeros((0, 4))
    ).shape == (3, 4)


def test_pair_product_sum_in_chunks() -> None:
    """Chunks of any length sum the same products."""
    generator = np.random.default_rng(1)
    left = generator.standard_normal((10, 2, 3))
    right = generator.standard_normal((12, 4, 3))
    first = generator.integers(0, 10, 40)
    second = generator.integers(0, 12, 40)
    keys = generator.integers(0, 6, 40)
    expected = np.zeros((6, 2, 4))
    np.add.at(expected, keys, left[first] @ np.swapaxes(right[second], 1, 2))
    for length in (1, 7, 100):
        output = np.zeros((6, 2, 4))
        PairProductSum.from_pairs(first, second, keys, 6, length).accumulate(
            output, left, right, 1.0
        )
        np.testing.assert_allclose(output, expected)
