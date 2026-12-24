from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..parameter_mask import ParameterMask

POSE_PARAMETER_COUNT = 6
"""Rotation increment (3) and camera center (3) of each image."""


@dataclass(frozen=True)
class ParameterLayout:
    """
    Positions of the camera parameters in the reduced camera system.

    The system has one block of six pose parameters per posed image, an image with
    any free pose parameter: the rotation increment δ of ``R ← exp([δ]×) R`` in the
    camera frame, then the camera center in the world. It has one block per
    intrinsic with free parameters, holding only those. Pose blocks come first in
    image order, then intrinsic blocks grouped by width, narrowest first, so that
    blocks of one width share arrays without padding. The fixed entries of a posed
    image's block are pinned: their Jacobian columns are zero and their diagonal
    one, so their step is exactly zero.

    The C free camera parameters are numbered poses first in image order, then
    intrinsics in order, which is the order of public covariances;
    ``free_positions`` maps them into the system.

    Parameters
    ----------
    pose_free : BoolArray
        Whether each pose parameter is free, with shape (N, 6).
    intrinsic_free : tuple[BoolArray, ...]
        Whether each camera model parameter of each intrinsic is free, (P_k,).
    free_points : BoolArray
        Whether each point is free, with shape (M,).
    pose_blocks : IntegerArray
        Pose block of each image, −1 for images whose pose is fixed, with shape (N,).
    intrinsic_widths : tuple[int, ...]
        Number of free parameters of each intrinsic.
    intrinsic_offsets : tuple[int, ...]
        System position of the first free parameter of each intrinsic, −1 for
        intrinsics without one.
    width_groups : tuple[tuple[int, ...], ...]
        Intrinsics of each block width, in system order, narrowest width first.
    system_size : int
        Size of the reduced camera system.
    """

    pose_free: BoolArray
    intrinsic_free: tuple[BoolArray, ...]
    free_points: BoolArray
    pose_blocks: IntegerArray
    intrinsic_widths: tuple[int, ...]
    intrinsic_offsets: tuple[int, ...]
    width_groups: tuple[tuple[int, ...], ...]
    system_size: int

    @classmethod
    def from_mask(cls, mask: ParameterMask) -> ParameterLayout:
        """Create the layout of the free parameters of ``mask``."""
        pose_free = np.concatenate(
            [np.repeat(mask.rotations[:, np.newaxis], 3, axis=1), mask.centers],
            axis=1,
        )
        is_posed = np.any(pose_free, axis=1)
        pose_blocks = np.where(is_posed, np.cumsum(is_posed) - 1, -1).astype(np.int64)
        widths = [int(np.count_nonzero(free)) for free in mask.intrinsics]
        offset = POSE_PARAMETER_COUNT * int(np.count_nonzero(is_posed))
        offsets = [-1] * len(widths)
        groups: list[tuple[int, ...]] = []
        for width in sorted(set(widths) - {0}):
            members = tuple(
                index for index, other in enumerate(widths) if other == width
            )
            for member in members:
                offsets[member] = offset
                offset += width
            groups.append(members)
        return cls(
            pose_free=pose_free,
            intrinsic_free=tuple(np.array(free) for free in mask.intrinsics),
            free_points=np.array(mask.points),
            pose_blocks=pose_blocks,
            intrinsic_widths=tuple(widths),
            intrinsic_offsets=tuple(offsets),
            width_groups=tuple(groups),
            system_size=offset,
        )

    @cached_property
    def posed_images(self) -> IntegerArray:
        """Return the images with a pose block, in block order, with shape (N_p,)."""
        return np.flatnonzero(self.pose_blocks >= 0)

    @property
    def pose_size(self) -> int:
        """Return the number of system positions of the pose blocks, 6 · N_p."""
        return POSE_PARAMETER_COUNT * len(self.posed_images)

    @cached_property
    def free_positions(self) -> IntegerArray:
        """Return the system position of each free camera parameter, with shape (C,)."""
        images, entries = np.nonzero(self.pose_free)
        pose_positions = POSE_PARAMETER_COUNT * self.pose_blocks[images] + entries
        intrinsic_positions = [
            self.intrinsic_positions(index)
            for index, width in enumerate(self.intrinsic_widths)
            if width > 0
        ]
        return np.concatenate([pose_positions, *intrinsic_positions]).astype(np.int64)

    def intrinsic_positions(self, index: int) -> IntegerArray:
        """Return the system positions of the free parameters of one intrinsic."""
        offset = self.intrinsic_offsets[index]
        return np.arange(offset, offset + self.intrinsic_widths[index], dtype=np.int64)

    @property
    def camera_parameter_count(self) -> int:
        """Return the number C of free camera parameters."""
        return len(self.free_positions)

    @cached_property
    def is_pinned(self) -> BoolArray:
        """Return whether each system position is a fixed entry of a pose block."""
        is_pinned = np.ones(self.system_size, dtype=np.bool_)
        is_pinned[self.free_positions] = False
        return is_pinned

    def pose_steps(self, system_vector: FloatArray) -> FloatArray:
        """
        Return the pose part of a system vector per image, with shape (N, 6).

        Images whose pose is fixed and pinned entries get zeros.
        """
        steps = np.zeros(self.pose_free.shape, dtype=np.float64)
        steps[self.posed_images] = system_vector[: self.pose_size].reshape(
            -1, POSE_PARAMETER_COUNT
        )
        return steps * self.pose_free

    def intrinsic_step(self, system_vector: FloatArray, index: int) -> FloatArray:
        """
        Return the part of a system vector of one intrinsic, with shape (P_k,).

        Fixed parameters get zeros.
        """
        free = self.intrinsic_free[index]
        step = np.zeros(len(free), dtype=np.float64)
        step[free] = system_vector[self.intrinsic_positions(index)]
        return step
