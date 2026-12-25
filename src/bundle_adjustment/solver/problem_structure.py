from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray

from ..observations import Observations
from .block_group import BlockGroup
from .block_pair import BlockPair
from .keyed_sum import KeyedSum
from .parameter_layout import (
    AUXILIARY_BLOCK_WIDTH,
    POSE_PARAMETER_COUNT,
    ParameterLayout,
)


@dataclass(frozen=True)
class ProblemStructure:
    """
    Sparsity of the normal equations of the active observations, found once.

    The active observations become structure rows: those of eliminated points
    first, sorted by point and then image, so that each point's rows are
    contiguous, then those of system points and fixed points, which are not
    eliminated. The rows of a system point touch its auxiliary block. Every sum of the solver is
    prepared here, so iterations only multiply and add.

    Parameters
    ----------
    rows : IntegerArray
        Observation of each structure row, with shape (V,).
    row_images : IntegerArray
        Image of each row, with shape (V,).
    eliminated_count : int
        Number E of rows that observe eliminated points; they come first.
    points : IntegerArray
        Eliminated points, the free points with active observations that are
        not system points, with shape (P_e,).
    row_points : IntegerArray
        Eliminated point of each of the first E rows, with shape (E,).
    fixed_points : IntegerArray
        Fixed points with active observations, ascending, with shape (P_f,).
    point_sum : KeyedSum
        Sum of the first E rows by eliminated point.
    intrinsic_rows : tuple[IntegerArray, ...]
        Rows of each intrinsic's images, ascending.
    groups : tuple[BlockGroup, ...]
        Pose blocks, then the intrinsic blocks of each width, then the auxiliary
        blocks when there are any, which only the rows of system points touch.
    pairs : tuple[BlockPair, ...]
        Nonzero blocks between each two groups g ≤ h.
    """

    rows: IntegerArray
    row_images: IntegerArray
    eliminated_count: int
    points: IntegerArray
    row_points: IntegerArray
    fixed_points: IntegerArray
    point_sum: KeyedSum
    intrinsic_rows: tuple[IntegerArray, ...]
    groups: tuple[BlockGroup, ...]
    pairs: tuple[BlockPair, ...]

    @classmethod
    def create(
        cls,
        observations: Observations,
        is_active: BoolArray,
        layout: ParameterLayout,
        intrinsic_indices: IntegerArray,
        chunk_entries: int,
        is_reduced_system_formed: bool,
    ) -> ProblemStructure:
        """
        Find the structure of the active observations.

        Parameters
        ----------
        observations : Observations
            All observations.
        is_active : BoolArray
            Whether each observation is used, with shape (O,).
        layout : ParameterLayout
            Blocks of the camera parameters.
        intrinsic_indices : IntegerArray
            Intrinsic of each image, with shape (N,).
        chunk_entries : int
            Most matrix entries computed at once.
        is_reduced_system_formed : bool
            Whether to prepare the blocks of the reduced camera system.
        """
        active = np.flatnonzero(is_active)
        images = observations.image_indices[active]
        points = observations.point_indices[active]
        is_free = layout.eliminated_points[points]
        free_order = np.lexsort((images[is_free], points[is_free]))
        fixed_order = np.argsort(images[~is_free], kind="stable")
        rows = np.concatenate(
            [active[is_free][free_order], active[~is_free][fixed_order]]
        )
        row_images = observations.image_indices[rows]
        eliminated_count = len(free_order)
        eliminated, row_points = np.unique(
            observations.point_indices[rows[:eliminated_count]], return_inverse=True
        )
        point_count = len(eliminated)
        row_count = len(rows)
        row_intrinsics = intrinsic_indices[row_images]
        intrinsic_rows = cls.partition(row_intrinsics, len(layout.intrinsic_free))
        pose_rows = np.flatnonzero(layout.pose_blocks[row_images] >= 0)
        groups = [
            BlockGroup.create(
                POSE_PARAMETER_COUNT,
                POSE_PARAMETER_COUNT * np.arange(len(layout.posed_images)),
                pose_rows,
                layout.pose_blocks[row_images[pose_rows]],
                row_points,
                row_count,
                eliminated_count,
                point_count,
            )
        ]
        for members in layout.width_groups:
            member_rows = [intrinsic_rows[index] for index in members]
            slot_rows = np.concatenate(member_rows)
            slot_blocks = np.repeat(
                np.arange(len(members)), [len(rows) for rows in member_rows]
            )
            groups.append(
                BlockGroup.create(
                    layout.intrinsic_widths[members[0]],
                    np.array(
                        [layout.intrinsic_offsets[index] for index in members],
                        dtype=np.int64,
                    ),
                    slot_rows,
                    slot_blocks,
                    row_points,
                    row_count,
                    eliminated_count,
                    point_count,
                )
            )
        if layout.auxiliary_count > 0:
            row_blocks = layout.point_blocks[observations.point_indices[rows]]
            system_rows = np.flatnonzero(np.greater_equal(row_blocks, 0))
            groups.append(
                BlockGroup.create(
                    AUXILIARY_BLOCK_WIDTH,
                    layout.auxiliary_positions[:, 0],
                    system_rows,
                    row_blocks[system_rows],
                    row_points,
                    row_count,
                    eliminated_count,
                    point_count,
                )
            )
        later_points = observations.point_indices[rows[eliminated_count:]]
        fixed_points = np.unique(later_points[~layout.free_points[later_points]])
        group_tuple = tuple(groups)
        pairs = tuple(
            BlockPair.create(
                group_tuple,
                first,
                second,
                point_count,
                chunk_entries,
                is_reduced_system_formed,
            )
            for first in range(len(group_tuple))
            for second in range(first, len(group_tuple))
        )
        return cls(
            rows=rows,
            row_images=row_images,
            eliminated_count=eliminated_count,
            points=eliminated,
            row_points=row_points,
            fixed_points=fixed_points,
            point_sum=KeyedSum.from_keys(row_points, point_count),
            intrinsic_rows=intrinsic_rows,
            groups=group_tuple,
            pairs=pairs,
        )

    @staticmethod
    def partition(labels: IntegerArray, count: int) -> tuple[IntegerArray, ...]:
        """
        Return the positions of each label in [0, count), ascending.

        Parameters
        ----------
        labels : IntegerArray
            Label of each position, with shape (R,).
        count : int
            Number of labels.
        """
        order = np.argsort(labels, kind="stable")
        bounds = np.cumsum(np.bincount(labels, minlength=count))[:-1]
        return tuple(np.split(order, bounds))

    @property
    def row_count(self) -> int:
        """Return the number of structure rows V."""
        return len(self.rows)

    @property
    def point_count(self) -> int:
        """Return the number of eliminated points P_e."""
        return len(self.points)
