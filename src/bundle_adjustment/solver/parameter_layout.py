from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from ..parameter_mask import ParameterMask
from .batched import last_axis_length

POSE_PARAMETER_COUNT = 6
"""Rotation increment (3) and camera center (3) of each image."""


@dataclass(frozen=True)
class ParameterLayout:
    """
    Positions of the free camera parameters in one vector of length C.

    Each image's pose has six parameters, the rotation increment δ of
    ``R ← exp([δ]×) R`` in the camera frame and the camera center C in the world,
    and each intrinsic has those of its camera model. Free parameters get consecutive columns, poses first; fixed
    ones point at column C, a dummy column that collects and discards them.

    Parameters
    ----------
    pose_columns : IntegerArray
        Column of each pose parameter, with shape (N, 6).
    intrinsic_columns : IntegerArray
        Column of each intrinsic parameter, with shape (K, P_max), padded with C.
    free_points : BoolArray
        Whether each point is free, with shape (M,).
    camera_parameter_count : int
        Number C of free camera parameters.
    """

    pose_columns: IntegerArray
    intrinsic_columns: IntegerArray
    free_points: BoolArray
    camera_parameter_count: int

    @classmethod
    def from_mask(cls, mask: ParameterMask) -> ParameterLayout:
        """Create the layout of the free parameters of ``mask``."""
        pose_free = np.concatenate(
            [np.repeat(mask.rotations[:, np.newaxis], 3, axis=1), mask.centers],
            axis=1,
        )
        widest = max(len(intrinsic) for intrinsic in mask.intrinsics)
        intrinsic_free = np.zeros((len(mask.intrinsics), widest), dtype=np.bool_)
        for index, intrinsic in enumerate(mask.intrinsics):
            intrinsic_free[index, : len(intrinsic)] = intrinsic
        pose_count = int(np.count_nonzero(pose_free))
        count = pose_count + int(np.count_nonzero(intrinsic_free))
        pose_columns = np.full(pose_free.shape, count, dtype=np.int64)
        pose_columns[pose_free] = np.arange(pose_count)
        intrinsic_columns = np.full(intrinsic_free.shape, count, dtype=np.int64)
        intrinsic_columns[intrinsic_free] = np.arange(pose_count, count)
        return cls(
            pose_columns=pose_columns,
            intrinsic_columns=intrinsic_columns,
            free_points=np.array(mask.points),
            camera_parameter_count=count,
        )

    @property
    def dummy_column(self) -> int:
        """Return the column C that collects fixed and padding entries."""
        return self.camera_parameter_count

    @property
    def observation_width(self) -> int:
        """Return the number n of camera columns of one observation, 6 + P_max."""
        return POSE_PARAMETER_COUNT + last_axis_length(self.intrinsic_columns)

    def observation_columns(
        self, image_indices: IntegerArray, intrinsic_indices: IntegerArray
    ) -> IntegerArray:
        """
        Return the camera columns of observations, with shape (O, n).

        Parameters
        ----------
        image_indices : IntegerArray
            Image of each observation, with shape (O,).
        intrinsic_indices : IntegerArray
            Intrinsic of each image, with shape (N,).
        """
        return np.concatenate(
            [
                self.pose_columns[image_indices],
                self.intrinsic_columns[intrinsic_indices[image_indices]],
            ],
            axis=1,
        )

    def padded(self, camera_vector: FloatArray) -> FloatArray:
        """Append a zero for the dummy column to a vector of length C."""
        return np.concatenate([camera_vector, np.zeros(1, dtype=np.float64)])
