from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import IntegerArray

from .keyed_sum import KeyedSum


@dataclass(frozen=True)
class BlockGroup:
    """
    Camera parameter blocks of one width, and where the observations touch them.

    A slot is an observation that depends on a block of the group: each posed
    image's observations for the pose group, each intrinsic's observations for its
    width group. An item is a pair of an eliminated point and a block that slots
    of that point touch, the unit of the point's coupling ``F = Σ Aᵀ B`` with the
    block. Items are sorted by point, then block, so the items of each point are
    contiguous and their blocks increase.

    Parameters
    ----------
    width : int
        Number of parameters w of each block.
    offsets : IntegerArray
        System position of each block's first parameter, with shape (n,).
    slot_rows : IntegerArray
        Structure row of each slot, with shape (S,).
    slot_blocks : IntegerArray
        Block of each slot, with shape (S,).
    row_slots : IntegerArray
        Slot of each structure row, −1 for rows without one, with shape (V,).
    eliminated_slots : IntegerArray
        Slots whose rows observe an eliminated point, with shape (S_e,).
    item_points : IntegerArray
        Eliminated point of each item, with shape (I,).
    item_blocks : IntegerArray
        Block of each item, with shape (I,).
    is_item_per_slot : bool
        Whether each eliminated slot is its own item, in order.
    slot_item_sum : KeyedSum
        Sum of eliminated slots by item.
    slot_block_sum : KeyedSum
        Sum of all slots by block.
    item_block_sum : KeyedSum
        Sum of items by block.
    item_point_sum : KeyedSum
        Sum of items by eliminated point.
    """

    width: int
    offsets: IntegerArray
    slot_rows: IntegerArray
    slot_blocks: IntegerArray
    row_slots: IntegerArray
    eliminated_slots: IntegerArray
    item_points: IntegerArray
    item_blocks: IntegerArray
    is_item_per_slot: bool
    slot_item_sum: KeyedSum
    slot_block_sum: KeyedSum
    item_block_sum: KeyedSum
    item_point_sum: KeyedSum

    @classmethod
    def create(
        cls,
        width: int,
        offsets: IntegerArray,
        slot_rows: IntegerArray,
        slot_blocks: IntegerArray,
        row_points: IntegerArray,
        row_count: int,
        eliminated_count: int,
        point_count: int,
    ) -> BlockGroup:
        """
        Find the items of the slots and prepare the sums between them.

        Parameters
        ----------
        width : int
            Number of parameters of each block.
        offsets : IntegerArray
            System position of each block's first parameter, with shape (n,).
        slot_rows : IntegerArray
            Structure row of each slot, with shape (S,).
        slot_blocks : IntegerArray
            Block of each slot, with shape (S,).
        row_points : IntegerArray
            Eliminated point of each of the first ``eliminated_count`` rows.
        row_count : int
            Number of structure rows V.
        eliminated_count : int
            Number of rows that observe an eliminated point; they come first.
        point_count : int
            Number of eliminated points.
        """
        block_count = len(offsets)
        row_slots = np.full(row_count, -1, dtype=np.int64)
        row_slots[slot_rows] = np.arange(len(slot_rows))
        eliminated_slots = np.flatnonzero(slot_rows < eliminated_count)
        item_keys = (
            row_points[slot_rows[eliminated_slots]] * block_count
            + slot_blocks[eliminated_slots]
        )
        unique_keys, slot_items = np.unique(item_keys, return_inverse=True)
        is_item_per_slot = len(unique_keys) == len(item_keys) and bool(
            np.all(np.diff(item_keys) > 0)
        )
        item_points = unique_keys // max(block_count, 1)
        item_blocks = unique_keys % max(block_count, 1)
        return cls(
            width=width,
            offsets=offsets,
            slot_rows=slot_rows,
            slot_blocks=slot_blocks,
            row_slots=row_slots,
            eliminated_slots=eliminated_slots,
            item_points=item_points,
            item_blocks=item_blocks,
            is_item_per_slot=is_item_per_slot,
            slot_item_sum=KeyedSum.from_keys(slot_items, len(unique_keys)),
            slot_block_sum=KeyedSum.from_keys(slot_blocks, block_count),
            item_block_sum=KeyedSum.from_keys(item_blocks, block_count),
            item_point_sum=KeyedSum.from_keys(item_points, point_count),
        )

    @property
    def block_count(self) -> int:
        """Return the number of blocks n."""
        return len(self.offsets)

    @property
    def item_count(self) -> int:
        """Return the number of items I."""
        return len(self.item_points)

    @cached_property
    def positions(self) -> IntegerArray:
        """Return the system positions of each block's parameters, with shape (n, w)."""
        return self.offsets[:, np.newaxis] + np.arange(self.width)
