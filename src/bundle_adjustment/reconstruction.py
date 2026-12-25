from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray, IntegerArray
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import HandednessMismatchError
from rotation import SingleRotation


@dataclass(frozen=True, eq=False)
class Reconstruction[S: SingleRotation]:
    """
    Cameras and points of a scene: what bundle adjustment refines.

    Images taken by the same physical camera share one intrinsic, so the
    intrinsics are a list of their own and each image names its intrinsic by
    index. Observed pixels follow the pixel origin of the image's intrinsic.

    Parameters
    ----------
    intrinsics : Sequence[SingleIntrinsic]
        K intrinsics, of any camera models.
    extrinsics : Sequence[SingleExtrinsic]
        World-to-camera poses of the N images, all of one handedness.
    intrinsic_indices : array_like
        Index into ``intrinsics`` of each image, with shape (N,).
    points : array_like
        World points with shape (M, 3).

    Raises
    ------
    ValueError
        If there is no intrinsic or no image, an index is out of range, or the
        points are not finite with shape (M, 3).
    HandednessMismatchError
        If the extrinsics differ in handedness.
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    extrinsics: Sequence[SingleExtrinsic[S]]
    intrinsic_indices: IntegerArray
    points: FloatArray

    def __post_init__(self) -> None:
        """Validate the scene and store tuples and read-only array copies."""
        intrinsics = tuple(self.intrinsics)
        extrinsics = tuple(self.extrinsics)
        if not intrinsics:
            raise ValueError("Invalid reconstruction: must have an intrinsic.")
        if not extrinsics:
            raise ValueError("Invalid reconstruction: must have an image.")
        handedness = extrinsics[0].coordinate_handedness
        for extrinsic in extrinsics[1:]:
            if extrinsic.coordinate_handedness is not handedness:
                raise HandednessMismatchError(
                    expected=handedness, actual=extrinsic.coordinate_handedness
                )
        indices = self.index_array(
            self.intrinsic_indices, len(intrinsics), "intrinsic indices"
        )
        if indices.shape != (len(extrinsics),):
            raise ValueError(
                f"Invalid intrinsic indices: must have shape ({len(extrinsics)},), got shape {indices.shape}."
            )
        points = np.array(self.points, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[-1] != 3:
            raise ValueError(
                f"Invalid points: must have shape (M, 3), got shape {points.shape}."
            )
        if not np.all(np.isfinite(points)):
            raise ValueError("Invalid points: must be finite.")
        indices.setflags(write=False)
        points.setflags(write=False)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "extrinsics", extrinsics)
        object.__setattr__(self, "intrinsic_indices", indices)
        object.__setattr__(self, "points", points)

    @staticmethod
    def index_array(values: npt.ArrayLike, count: int, name: str) -> IntegerArray:
        """
        Convert indices to an int64 array, checking that they lie in [0, count).

        Parameters
        ----------
        values : array_like
            Indices of any shape.
        count : int
            Number of items indexed.
        name : str
            Name of the indices in error messages.

        Raises
        ------
        ValueError
            If a value is not an integer or lies outside [0, count).
        """
        array = np.asarray(values)
        if array.size > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        indices = np.array(array, dtype=np.int64, copy=True)
        if np.any(indices < 0) or np.any(indices >= count):
            raise ValueError(f"Invalid {name}: must lie in [0, {count}).")
        return indices

    @staticmethod
    def index_vector(values: npt.ArrayLike, length: int, name: str) -> IntegerArray:
        """
        Convert indices of items not yet known to an int64 array of a given length.

        Parameters
        ----------
        values : array_like
            Indices with shape (length,).
        length : int
            Number of indices expected.
        name : str
            Name of the indices in error messages.

        Raises
        ------
        ValueError
            If the shape is not (length,), or a value is not an integer or is
            negative.
        """
        array = np.asarray(values)
        if array.shape != (length,):
            raise ValueError(
                f"Invalid {name}: must have shape ({length},), got shape {array.shape}."
            )
        if length > 0 and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"Invalid {name}: must be integers.")
        indices = np.array(array, dtype=np.int64, copy=True)
        if np.any(indices < 0):
            raise ValueError(f"Invalid {name}: must not be negative.")
        return indices

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return len(self.extrinsics)

    @property
    def intrinsic_count(self) -> int:
        """Return the number of intrinsics K."""
        return len(self.intrinsics)

    @property
    def point_count(self) -> int:
        """Return the number of points M."""
        return len(self.points)

    @property
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness of the world and camera frames."""
        return self.extrinsics[0].coordinate_handedness

    def camera(self, image_index: int) -> SingleCameraParameter[CameraModel, S]:
        """
        Return the full camera parameters of one image.

        Parameters
        ----------
        image_index : int
            Index of the image.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        return SingleCameraParameter(
            intrinsic=self.intrinsics[
                int(cast(np.int64, self.intrinsic_indices[image_index]))
            ],
            extrinsic=self.extrinsics[image_index],
        )

    def transformed(
        self, rotation: FloatArray, scale: float, translation: FloatArray
    ) -> Reconstruction[S]:
        """
        Return the scene moved by the similarity ``X ↦ s Q X + t``, which keeps every pixel.

        Points and camera centers move by the similarity, and world-to-camera
        rotations become ``R Qᵀ``, each in its own representation. A
        similarity from the scene to the frame of the priors, such as the one
        that Georeferencing estimates from camera centers and markers, aligns the
        start of an adjustment with them.

        Parameters
        ----------
        rotation : FloatArray
            Rotation matrix Q with shape (3, 3).
        scale : float
            Positive scale s.
        translation : FloatArray
            Translation t with shape (3,).

        Raises
        ------
        ValueError
            If Q is not a rotation matrix, s is not positive and finite, or t is
            not finite with shape (3,).
        """
        matrix = np.asarray(rotation, dtype=np.float64)
        shift = np.asarray(translation, dtype=np.float64)
        if (
            matrix.shape != (3, 3)
            or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
            or float(cast(np.float64, np.linalg.det(matrix))) <= 0.0
        ):
            raise ValueError("Invalid rotation: must be a 3 × 3 rotation matrix.")
        if not (np.isfinite(scale) and scale > 0.0):
            raise ValueError(
                f"Invalid scale: must be positive and finite, got {scale}."
            )
        if shift.shape != (3,) or not np.all(np.isfinite(shift)):
            raise ValueError("Invalid translation: must be finite with shape (3,).")
        extrinsics: list[SingleExtrinsic[S]] = []
        for extrinsic in self.extrinsics:
            rotated = extrinsic.rotation_matrix @ matrix.T
            center = scale * matrix @ extrinsic.camera_center + shift
            pose = np.concatenate([rotated, -(rotated @ center)[:, np.newaxis]], axis=1)
            extrinsics.append(
                SingleExtrinsic.from_matrix(
                    pose,
                    type(extrinsic.rotation.rotation),
                    extrinsic.coordinate_handedness,
                )
            )
        return Reconstruction(
            intrinsics=self.intrinsics,
            extrinsics=extrinsics,
            intrinsic_indices=self.intrinsic_indices,
            points=scale * self.points @ matrix.T + shift,
        )
