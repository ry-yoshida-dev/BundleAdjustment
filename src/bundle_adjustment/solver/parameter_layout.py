from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..parameter_mask import ParameterMask
from .intrinsic_parameterization import IntrinsicParameterization

POSE_PARAMETER_COUNT = 6
"""Rotation increment (3) and camera center (3) of each image."""

AUXILIARY_BLOCK_WIDTH = 3
"""Parameters of each auxiliary block, such as a lever arm in the camera frame."""

SIMILARITY_DIMENSION = 7
"""Generators of the similarity of a scene: rotation (3), translation (3), and scale."""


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
    blocks of one width share arrays without padding, then the auxiliary blocks of
    three parameters: the estimated lever arms of the camera center priors, then
    their biases, which no observation touches, then the system points, free
    points that priors couple to other points, such as the endpoints of scale
    bars, and that are therefore not eliminated. The fixed entries of a posed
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
    auxiliary_offset : int
        System position of the first auxiliary block.
    lever_arm_blocks : IntegerArray
        Auxiliary block of each lever arm, −1 for fixed ones, with shape (L,).
    bias_blocks : IntegerArray
        Auxiliary block of each bias of the camera center priors, with shape (B,).
    system_points : IntegerArray
        Free points estimated in the system rather than eliminated, ascending,
        with shape (Q,).
    system_size : int
        Size of the reduced camera system.
    """

    pose_free: BoolArray
    intrinsic_parameterizations: tuple[IntrinsicParameterization, ...]
    free_points: BoolArray
    pose_blocks: IntegerArray
    intrinsic_offsets: tuple[int, ...]
    width_groups: tuple[tuple[int, ...], ...]
    auxiliary_offset: int
    lever_arm_blocks: IntegerArray
    bias_blocks: IntegerArray
    system_points: IntegerArray
    system_size: int

    @classmethod
    def from_mask(
        cls,
        mask: ParameterMask,
        is_lever_arm_free: BoolArray | None = None,
        bias_count: int = 0,
        coupled_points: IntegerArray | None = None,
    ) -> ParameterLayout:
        """
        Create the layout of the free parameters of ``mask``.

        Parameters
        ----------
        mask : ParameterMask
            Free parameters of the reconstruction.
        is_lever_arm_free : BoolArray or None, default None
            Whether each lever arm of the camera center priors is refined, with
            shape (L,); ``None`` for no lever arms.
        bias_count : int, default 0
            Number B of biases of the camera center priors, all refined.
        coupled_points : IntegerArray or None, default None
            Points that priors couple to other points, such as the endpoints of
            scale bars; the free ones become system points. ``None`` for none.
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
        is_free = (
            np.zeros(0, dtype=np.bool_)
            if is_lever_arm_free is None
            else np.asarray(is_lever_arm_free, dtype=np.bool_)
        )
        lever_arm_blocks = np.where(is_free, np.cumsum(is_free) - 1, -1).astype(
            np.int64
        )
        lever_count = int(np.count_nonzero(is_free))
        bias_blocks = np.arange(lever_count, lever_count + bias_count, dtype=np.int64)
        coupled = np.unique(
            np.zeros(0, dtype=np.int64) if coupled_points is None else coupled_points
        )
        system_points = coupled[mask.points[coupled]].astype(np.int64)
        auxiliary_offset = offset
        offset += AUXILIARY_BLOCK_WIDTH * (
            lever_count + bias_count + len(system_points)
        )
        return cls(
            pose_free=pose_free,
            intrinsic_parameterizations=parameterizations,
            free_points=np.array(mask.points),
            pose_blocks=pose_blocks,
            intrinsic_offsets=tuple(offsets),
            width_groups=tuple(groups),
            auxiliary_offset=auxiliary_offset,
            lever_arm_blocks=lever_arm_blocks,
            bias_blocks=bias_blocks,
            system_points=system_points,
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

    @property
    def auxiliary_count(self) -> int:
        """Return the number A of auxiliary blocks."""
        return (self.system_size - self.auxiliary_offset) // AUXILIARY_BLOCK_WIDTH

    @cached_property
    def auxiliary_positions(self) -> IntegerArray:
        """Return the system positions of each auxiliary block, with shape (A, 3)."""
        return (
            self.auxiliary_offset
            + AUXILIARY_BLOCK_WIDTH * np.arange(self.auxiliary_count)[:, np.newaxis]
            + np.arange(AUXILIARY_BLOCK_WIDTH)
        ).astype(np.int64)

    @property
    def system_point_blocks(self) -> IntegerArray:
        """Return the auxiliary block of each system point, with shape (Q,)."""
        count = len(self.system_points)
        return np.arange(
            self.auxiliary_count - count, self.auxiliary_count, dtype=np.int64
        )

    @cached_property
    def point_blocks(self) -> IntegerArray:
        """Return the auxiliary block of each point, −1 for the others, (M,)."""
        blocks = np.full(len(self.free_points), -1, dtype=np.int64)
        blocks[self.system_points] = self.system_point_blocks
        return blocks

    @cached_property
    def eliminated_points(self) -> BoolArray:
        """Return whether each point is free and not a system point, with shape (M,)."""
        return self.free_points & (self.point_blocks < 0)

    @property
    def parameter_auxiliary_count(self) -> int:
        """Return the number of auxiliary blocks that are not system points."""
        return self.auxiliary_count - len(self.system_points)

    @property
    def gauge_width(self) -> int:
        """
        Return the columns of the gauge analysis, 7 + 3 · A_p.

        They are the similarity generators, then the auxiliary blocks that are
        not system points; system points move with the generators.
        """
        return (
            SIMILARITY_DIMENSION
            + AUXILIARY_BLOCK_WIDTH * self.parameter_auxiliary_count
        )

    def gauge_rows(self, motions: FloatArray) -> FloatArray:
        """
        Return gauge rows of residuals that no auxiliary parameter moves.

        Parameters
        ----------
        motions : FloatArray
            Motion of each residual under the generators, with shape (R, 7).

        Returns
        -------
        FloatArray
            The motions with zero auxiliary columns, (R, ``gauge_width``).
        """
        return np.pad(motions, ((0, 0), (0, self.gauge_width - SIMILARITY_DIMENSION)))

    @property
    def lever_arm_count(self) -> int:
        """Return the number L of lever arms, fixed or estimated."""
        return len(self.lever_arm_blocks)

    @property
    def camera_parameter_count(self) -> int:
        """Return the number C of free camera parameters, tied ones counted each."""
        return len(self.free_positions)

    @cached_property
    def camera_unknown_count(self) -> int:
        """
        Return the number of unknowns of the reduced camera system.

        They are the C free camera parameters less those tied to another, and the
        auxiliary parameters.
        """
        return self.system_size - int(np.count_nonzero(self.is_pinned))

    @cached_property
    def is_pinned(self) -> BoolArray:
        """Return whether each system position is a fixed entry of a pose block."""
        is_pinned = np.ones(self.system_size, dtype=np.bool_)
        is_pinned[self.free_positions] = False
        is_pinned[self.auxiliary_positions.ravel()] = False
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

    def auxiliary_steps(
        self, system_vector: FloatArray, blocks: IntegerArray
    ) -> FloatArray:
        """
        Return the parts of a system vector of some auxiliary blocks, with shape (n, 3).

        Parameters
        ----------
        system_vector : FloatArray
            Vector with shape (system size,).
        blocks : IntegerArray
            Auxiliary block of each part, −1 for fixed parts, which get zeros,
            with shape (n,).
        """
        steps = np.zeros((len(blocks), AUXILIARY_BLOCK_WIDTH), dtype=np.float64)
        is_free = blocks >= 0
        steps[is_free] = system_vector[self.auxiliary_positions[blocks[is_free]]]
        return steps
