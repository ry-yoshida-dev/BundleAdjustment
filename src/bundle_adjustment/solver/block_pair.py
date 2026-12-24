from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import IntegerArray

from .block_group import BlockGroup
from .keyed_sum import KeyedSum
from .pair_product_sum import PairProductSum


@dataclass(frozen=True)
class BlockPair:
    """
    Nonzero blocks between two block groups in the camera matrix and the Schur complement.

    For groups g ≤ h, a block (b, c) of the camera matrix U is nonzero where one
    observation touches both b and c, and a block of the reduction ``W V⁻¹ Wᵀ``
    where one eliminated point has items at both. Within one group only pairs
    b ≤ c are kept, so the upper triangle of the symmetric system is formed once.
    The sparsity is fixed for an adjustment, so all of this is found once.

    Parameters
    ----------
    first_group, second_group : int
        Indices g ≤ h of the groups.
    normal_first_blocks, normal_second_blocks : IntegerArray
        Blocks (b, c) of the nonzero blocks of U, with shape (B_U,).
    normal : PairProductSum
        Pairs of slots of one observation, keyed by block of U.
    normal_first_sum, normal_second_sum : KeyedSum
        Sums of the blocks of U by first and by second block.
    first_blocks, second_blocks : IntegerArray
        Blocks (b, c) of the nonzero blocks of the reduced system, with shape (B,);
        empty when it is not formed.
    normal_in_reduced : IntegerArray
        Block of the reduced system of each block of U, with shape (B_U,).
    reduction : PairProductSum
        Pairs of items of one point, keyed by block of the reduced system; empty
        when it is not formed.
    """

    first_group: int
    second_group: int
    normal_first_blocks: IntegerArray
    normal_second_blocks: IntegerArray
    normal: PairProductSum
    normal_first_sum: KeyedSum
    normal_second_sum: KeyedSum
    first_blocks: IntegerArray
    second_blocks: IntegerArray
    normal_in_reduced: IntegerArray
    reduction: PairProductSum

    @classmethod
    def create(
        cls,
        groups: tuple[BlockGroup, ...],
        first_group: int,
        second_group: int,
        point_count: int,
        chunk_entries: int,
        is_reduced_system_formed: bool,
    ) -> BlockPair:
        """
        Find the nonzero blocks between two groups.

        Parameters
        ----------
        groups : tuple[BlockGroup, ...]
            All block groups.
        first_group, second_group : int
            Indices g ≤ h of the two groups.
        point_count : int
            Number of eliminated points.
        chunk_entries : int
            Most matrix entries computed at once.
        is_reduced_system_formed : bool
            Whether to prepare the blocks of the reduced system.
        """
        first = groups[first_group]
        second = groups[second_group]
        second_count = max(second.block_count, 1)
        chunk_length = chunk_entries // max(
            first.width * second.width, 3 * (first.width + second.width)
        )
        normal_first, normal_second = cls._slot_pairs(first, second)
        normal_keys = (
            first.slot_blocks[normal_first] * second_count
            + second.slot_blocks[normal_second]
        )
        unique_normal, normal_ids = np.unique(normal_keys, return_inverse=True)
        normal = PairProductSum.from_pairs(
            normal_first, normal_second, normal_ids, len(unique_normal), chunk_length
        )
        normal_first_blocks = unique_normal // second_count
        normal_second_blocks = unique_normal % second_count
        empty = np.zeros(0, dtype=np.int64)
        reduced_keys = empty
        normal_in_reduced: IntegerArray = empty
        reduction = PairProductSum.from_pairs(empty, empty, empty, 0, chunk_length)
        if is_reduced_system_formed:
            item_first, item_second = cls._item_pairs(first, second, point_count)
            item_keys = (
                first.item_blocks[item_first] * second_count
                + second.item_blocks[item_second]
            )
            reduced_keys = np.union1d(unique_normal, item_keys)
            reduction = PairProductSum.from_pairs(
                item_first,
                item_second,
                np.searchsorted(reduced_keys, item_keys),
                len(reduced_keys),
                chunk_length,
            )
            normal_in_reduced = cast(
                IntegerArray, np.searchsorted(reduced_keys, unique_normal)
            )
        return cls(
            first_group=first_group,
            second_group=second_group,
            normal_first_blocks=normal_first_blocks,
            normal_second_blocks=normal_second_blocks,
            normal=normal,
            normal_first_sum=KeyedSum.from_keys(normal_first_blocks, first.block_count),
            normal_second_sum=KeyedSum.from_keys(
                normal_second_blocks, second.block_count
            ),
            first_blocks=reduced_keys // second_count,
            second_blocks=reduced_keys % second_count,
            normal_in_reduced=normal_in_reduced,
            reduction=reduction,
        )

    @property
    def is_diagonal(self) -> bool:
        """Return whether both groups are the same."""
        return self.first_group == self.second_group

    @staticmethod
    def _slot_pairs(
        first: BlockGroup, second: BlockGroup
    ) -> tuple[IntegerArray, IntegerArray]:
        """Return the pairs of slots of one observation in the two groups."""
        if first is second:
            slots = np.arange(len(first.slot_rows), dtype=np.int64)
            return slots, slots
        second_slots = second.row_slots[first.slot_rows]
        has_both = second_slots >= 0
        return np.flatnonzero(has_both), second_slots[has_both]

    @staticmethod
    def _item_pairs(
        first: BlockGroup, second: BlockGroup, point_count: int
    ) -> tuple[IntegerArray, IntegerArray]:
        """
        Return the pairs of items of one point in the two groups.

        Within one group the pairs are i ≤ j, whose blocks then increase.
        """
        second_counts = np.bincount(second.item_points, minlength=point_count)
        second_starts = np.cumsum(second_counts) - second_counts
        points = first.item_points
        if first is second:
            local = np.arange(first.item_count) - second_starts[points]
            partners = second_counts[points] - local
            starts = np.arange(first.item_count)
        else:
            partners = second_counts[points]
            starts = second_starts[points]
        total = int(np.sum(partners))
        firsts = np.repeat(np.arange(first.item_count, dtype=np.int64), partners)
        offsets = np.arange(total) - np.repeat(np.cumsum(partners) - partners, partners)
        seconds = np.repeat(starts, partners) + offsets
        return firsts, seconds.astype(np.int64)
