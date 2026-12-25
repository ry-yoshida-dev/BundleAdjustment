from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..parameter_mask import ParameterMask
from .intrinsic_parameterization import IntrinsicParameterization

POSE_PARAMETER_COUNT = 6
"""Rotation increment (3) and camera center (3) of each image."""

LEVER_ARM_PARAMETER_COUNT = 3
"""Lever arm of the camera center priors, in the camera frame."""


@dataclass(frozen=True)
class ParameterLayout:
    """
    Positions of the camera parameters in the reduced camera system.

    The system has one block of six pose parameters per posed image, an image with
    any free pose parameter: the rotation increment δ of ``R ← exp([δ]×) R`` in the
    camera frame, then the camera center in the world. It has one block per
    intrinsic with free parameters, holding one column per unknown: each free
    parameter, except that tied parameters share one (``IntrinsicParameterization``). Pose blocks come first in
    image order, then intrinsic blocks grouped by width, narrowest first, so that
    blocks of one width share arrays without padding, then the block of the lever
    arm of the camera center priors when it is estimated. The fixed entries of a posed
    image's block are pinned: their Jacobian columns are zero and their diagonal
    one, so their step is exactly zero.

    The C free camera parameters are numbered poses first in image order, then
    intrinsics in order, which is the order of public covariances;
    ``free_positions`` maps them into the system, tied parameters to one position.

    Parameters
    ----------
    pose_free : BoolArray
        Whether each pose parameter is free, with shape (N, 6).
    intrinsic_parameterizations : tuple[IntrinsicParameterization, ...]
        Columns of the camera model parameters of each intrinsic.
    free_points : BoolArray
        Whether each point is free, with shape (M,).
    pose_blocks : IntegerArray
        Pose block of each image, −1 for images whose pose is fixed, with shape (N,).
    intrinsic_offsets : tuple[int, ...]
        System position of the first free parameter of each intrinsic, −1 for
        intrinsics without one.
    width_groups : tuple[tuple[int, ...], ...]
        Intrinsics of each block width, in system order, narrowest width first.
    lever_arm_offset : int
        System position of the lever arm block, −1 when the lever arm is fixed.
    system_size : int
        Size of the reduced camera system.
    """

    pose_free: BoolArray
    intrinsic_parameterizations: tuple[IntrinsicParameterization, ...]
    free_points: BoolArray
    pose_blocks: IntegerArray
    intrinsic_offsets: tuple[int, ...]
    width_groups: tuple[tuple[int, ...], ...]
    lever_arm_offset: int
    system_size: int

    @classmethod
    def from_mask(
        cls, mask: ParameterMask, is_lever_arm_free: bool = False
    ) -> ParameterLayout:
        """
        Create the layout of the free parameters of ``mask``.

        Parameters
        ----------
        mask : ParameterMask
            Free parameters of the reconstruction.
        is_lever_arm_free : bool, default False
            Whether the lever arm of the camera center priors is refined.
        """
        pose_free = np.concatenate(
            [np.repeat(mask.rotations[:, np.newaxis], 3, axis=1), mask.centers],
            axis=1,
        )
        is_posed = np.any(pose_free, axis=1)
        pose_blocks = np.where(is_posed, np.cumsum(is_posed) - 1, -1).astype(np.int64)
        parameterizations = tuple(
            IntrinsicParameterization.create(free, mask.ties_of(index))
            for index, free in enumerate(mask.intrinsics)
        )
        widths = [parameterization.width for parameterization in parameterizations]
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
        lever_arm_offset = offset if is_lever_arm_free else -1
        if is_lever_arm_free:
            offset += LEVER_ARM_PARAMETER_COUNT
        return cls(
            pose_free=pose_free,
            intrinsic_parameterizations=parameterizations,
            free_points=np.array(mask.points),
            pose_blocks=pose_blocks,
            intrinsic_offsets=tuple(offsets),
            width_groups=tuple(groups),
            lever_arm_offset=lever_arm_offset,
            system_size=offset,
        )

    @property
    def intrinsic_free(self) -> tuple[BoolArray, ...]:
        """Return whether each camera model parameter of each intrinsic is free, (P_k,)."""
        return tuple(
            parameterization.is_free
            for parameterization in self.intrinsic_parameterizations
        )

    @cached_property
    def intrinsic_widths(self) -> tuple[int, ...]:
        """Return the number of unknowns of each intrinsic, its block width."""
        return tuple(
            parameterization.width
            for parameterization in self.intrinsic_parameterizations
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
            self.intrinsic_parameter_positions(index)
            for index in range(len(self.intrinsic_parameterizations))
        ]
        return np.concatenate([pose_positions, *intrinsic_positions]).astype(np.int64)

    def intrinsic_positions(self, index: int) -> IntegerArray:
        """Return the system positions of the unknowns of one intrinsic, its block columns."""
        offset = self.intrinsic_offsets[index]
        return np.arange(offset, offset + self.intrinsic_widths[index], dtype=np.int64)

    def intrinsic_parameter_positions(self, index: int) -> IntegerArray:
        """
        Return the system position of each free parameter of one intrinsic.

        Tied parameters share a position. The shape is (number of free parameters,).
        """
        parameterization = self.intrinsic_parameterizations[index]
        columns = parameterization.columns[parameterization.is_free]
        return (self.intrinsic_offsets[index] + columns).astype(np.int64)

    @cached_property
    def lever_arm_positions(self) -> IntegerArray:
        """Return the system positions of the lever arm, (3,), or (0,) when it is fixed."""
        if self.lever_arm_offset < 0:
            return np.zeros(0, dtype=np.int64)
        return self.lever_arm_offset + np.arange(
            LEVER_ARM_PARAMETER_COUNT, dtype=np.int64
        )

    @property
    def camera_parameter_count(self) -> int:
        """Return the number C of free camera parameters, tied ones counted each."""
        return len(self.free_positions)

    @cached_property
    def camera_unknown_count(self) -> int:
        """
        Return the number of unknowns of the reduced camera system.

        They are the C free camera parameters less those tied to another, and the
        lever arm when it is estimated.
        """
        return self.system_size - int(np.count_nonzero(self.is_pinned))

    @cached_property
    def is_pinned(self) -> BoolArray:
        """Return whether each system position is a fixed entry of a pose block."""
        is_pinned = np.ones(self.system_size, dtype=np.bool_)
        is_pinned[self.free_positions] = False
        is_pinned[self.lever_arm_positions] = False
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

        Fixed parameters get zeros, and tied parameters the step of their unknown.
        """
        parameterization = self.intrinsic_parameterizations[index]
        step = np.zeros(parameterization.parameter_count, dtype=np.float64)
        step[parameterization.is_free] = system_vector[
            self.intrinsic_parameter_positions(index)
        ]
        return step

    def lever_arm_step(self, system_vector: FloatArray) -> FloatArray:
        """Return the lever arm part of a system vector, (3,), zero when it is fixed."""
        step = np.zeros(LEVER_ARM_PARAMETER_COUNT, dtype=np.float64)
        if self.lever_arm_offset >= 0:
            step[:] = system_vector[self.lever_arm_positions]
        return step
