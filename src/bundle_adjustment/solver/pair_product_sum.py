from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray

from .batched import integers
from .keyed_sum import KeyedSum


@dataclass(frozen=True)
class PairProductSum:
    """
    Sums of ``left[first] @ right[second]ᵀ`` over pairs of rows, by key of the pair.

    The pairs are sorted by key once, so each chunk of at most ``chunk_length``
    pairs covers a contiguous range of keys and sums into it without temporaries
    of the full output: memory stays bounded by the chunk.

    Parameters
    ----------
    first, second : IntegerArray
        Rows of the left and right factors of each pair, sorted by key, (Q,).
    key_count : int
        Number of keys.
    chunk_bounds : tuple[int, ...]
        Pair positions where the chunks start, then Q.
    chunk_first_keys : tuple[int, ...]
        First key of each chunk.
    chunk_sums : tuple[KeyedSum, ...]
        Sum of each chunk's products by key, relative to its first key.
    """

    first: IntegerArray
    second: IntegerArray
    key_count: int
    chunk_bounds: tuple[int, ...]
    chunk_first_keys: tuple[int, ...]
    chunk_sums: tuple[KeyedSum, ...]

    @classmethod
    def from_pairs(
        cls,
        first: IntegerArray,
        second: IntegerArray,
        keys: IntegerArray,
        key_count: int,
        chunk_length: int,
    ) -> PairProductSum:
        """
        Sort the pairs by key and prepare the sums of their chunks.

        Parameters
        ----------
        first, second : IntegerArray
            Rows of the left and right factors of each pair, with shape (Q,).
        keys : IntegerArray
            Key of each pair in [0, key_count), with shape (Q,).
        key_count : int
            Number of keys.
        chunk_length : int
            Most pairs whose products exist at once.
        """
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        count = len(order)
        starts = list(range(0, count, max(chunk_length, 1)))
        bounds = [*starts, count]
        first_keys = integers(sorted_keys[starts])
        last_keys = integers(sorted_keys[[stop - 1 for stop in bounds[1:]]])
        sums = tuple(
            KeyedSum.from_keys(
                sorted_keys[start:stop] - first_key, last_key - first_key + 1
            )
            for start, stop, first_key, last_key in zip(
                starts, bounds[1:], first_keys, last_keys, strict=True
            )
        )
        return cls(
            first=first[order],
            second=second[order],
            key_count=key_count,
            chunk_bounds=tuple(bounds),
            chunk_first_keys=tuple(first_keys),
            chunk_sums=sums,
        )

    @property
    def pair_count(self) -> int:
        """Return the number of pairs Q."""
        return len(self.first)

    def chunks(self) -> Iterator[tuple[slice, int, KeyedSum]]:
        """Yield the pair range, first key, and sum of each chunk."""
        for index, chunk_sum in enumerate(self.chunk_sums):
            part = slice(self.chunk_bounds[index], self.chunk_bounds[index + 1])
            yield part, self.chunk_first_keys[index], chunk_sum

    def accumulate(
        self, output: FloatArray, left: FloatArray, right: FloatArray, scale: float
    ) -> None:
        """
        Add ``scale · Σ left[first] @ right[second]ᵀ`` of each key to ``output``.

        Parameters
        ----------
        output : FloatArray
            Sums with shape (key_count, a, b), updated in place.
        left : FloatArray
            Left factors with shape (L, a, d).
        right : FloatArray
            Right factors with shape (R, b, d).
        scale : float
            Factor of the sums.
        """
        for part, first_key, chunk_sum in self.chunks():
            products = left[self.first[part]] @ np.swapaxes(
                right[self.second[part]], 1, 2
            )
            output[first_key : first_key + chunk_sum.count] += scale * chunk_sum.apply(
                products
            )
