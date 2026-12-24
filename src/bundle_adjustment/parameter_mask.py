from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray
from rotation import SingleRotation

from .reconstruction import Reconstruction


@dataclass(frozen=True)
class ParameterMask:
    """
    Which parameters of a reconstruction bundle adjustment refines.

    True marks a free parameter and False a fixed one. Projections do not change
    under a similarity transform of the whole scene, so the solution is unique
    only after fixing seven degrees of freedom, such as the pose of one image and
    one coordinate of the center of another (see ``fixing_gauge``). Without that,
    the damping of the solver still converges, but the covariances describe one
    particular choice among the equivalent solutions.

    Parameters
    ----------
    rotations : BoolArray
        Whether each image's rotation is free, with shape (N,).
    centers : BoolArray
        Whether each world coordinate of each image's camera center is free, with
        shape (N, 3).
    intrinsics : Sequence[BoolArray]
        Whether each camera model parameter of each intrinsic is free, with shape
        (P_k,) in the order of ``CameraModel.parameter_names()``.
    points : BoolArray
        Whether each point is free, with shape (M,).

    Raises
    ------
    ValueError
        If a mask is not boolean or has an invalid shape.
    """

    rotations: BoolArray
    centers: BoolArray
    intrinsics: Sequence[BoolArray]
    points: BoolArray

    def __post_init__(self) -> None:
        """Validate the masks and store read-only copies."""
        rotations = self._mask(self.rotations, "rotations", 1)
        centers = self._mask(self.centers, "centers", 2)
        points = self._mask(self.points, "points", 1)
        intrinsics = tuple(
            self._mask(mask, "intrinsic mask", 1) for mask in self.intrinsics
        )
        if centers.shape != (len(rotations), 3):
            raise ValueError(
                f"Invalid centers: must have shape ({len(rotations)}, 3), got shape {centers.shape}."
            )
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "centers", centers)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "points", points)

    @classmethod
    def create[S: SingleRotation](
        cls,
        reconstruction: Reconstruction[S],
        *,
        fixed_poses: Sequence[int] = (),
        fixed_rotations: Sequence[int] = (),
        fixed_center_coordinates: Mapping[int, Sequence[int]] | None = None,
        fixed_intrinsics: Sequence[int] = (),
        fixed_intrinsic_parameters: Mapping[int, Sequence[str]] | None = None,
        fixed_points: Sequence[int] = (),
    ) -> ParameterMask:
        """
        Create a mask that frees everything except what is named.

        Parameters
        ----------
        reconstruction : Reconstruction
            Scene the mask is for.
        fixed_poses : Sequence[int], default ()
            Images whose rotation and center are fixed.
        fixed_rotations : Sequence[int], default ()
            Images whose rotation is fixed.
        fixed_center_coordinates : Mapping[int, Sequence[int]] or None, default None
            World coordinates (0 to 2) of the camera center fixed for each image.
        fixed_intrinsics : Sequence[int], default ()
            Intrinsics whose parameters are all fixed.
        fixed_intrinsic_parameters : Mapping[int, Sequence[str]] or None, default None
            Names of the parameters fixed for each intrinsic, such as
            ``("skew",)`` or ``("cx", "cy")``.
        fixed_points : Sequence[int], default ()
            Points that are fixed, such as surveyed control points.

        Raises
        ------
        ValueError
            If an index is out of range or a name is not a parameter of the model.
        """
        image_count = reconstruction.image_count
        rotations = np.ones(image_count, dtype=np.bool_)
        centers = np.ones((image_count, 3), dtype=np.bool_)
        posed = cls._checked(fixed_poses, image_count, "fixed poses")
        rotations[posed] = False
        centers[posed] = False
        rotations[cls._checked(fixed_rotations, image_count, "fixed rotations")] = False
        for image, coordinates in (fixed_center_coordinates or {}).items():
            image_index = cls._checked([image], image_count, "fixed centers")
            centers[image_index, cls._checked(coordinates, 3, "coordinates")] = False
        intrinsics = [
            np.ones(len(intrinsic.camera_model.parameter_names()), dtype=np.bool_)
            for intrinsic in reconstruction.intrinsics
        ]
        intrinsic_count = reconstruction.intrinsic_count
        for index in cls._checked(
            fixed_intrinsics, intrinsic_count, "fixed intrinsics"
        ):
            intrinsics[int(index)][:] = False
        for intrinsic, names in (fixed_intrinsic_parameters or {}).items():
            intrinsic_index = int(
                cls._checked([intrinsic], intrinsic_count, "fixed intrinsics")[0]
            )
            parameter_names = reconstruction.intrinsics[
                intrinsic_index
            ].camera_model.parameter_names()
            for name in names:
                if name not in parameter_names:
                    raise ValueError(
                        f"Invalid parameter name {name!r}: intrinsic {intrinsic_index} has {parameter_names}."
                    )
                intrinsics[intrinsic_index][parameter_names.index(name)] = False
        points = np.ones(reconstruction.point_count, dtype=np.bool_)
        points[
            cls._checked(fixed_points, reconstruction.point_count, "fixed points")
        ] = False
        return cls(
            rotations=rotations,
            centers=centers,
            intrinsics=intrinsics,
            points=points,
        )

    @classmethod
    def fixing_gauge[S: SingleRotation](
        cls,
        reconstruction: Reconstruction[S],
        *,
        reference_image: int = 0,
        scale_image: int = 1,
        fixed_intrinsics: Sequence[int] = (),
        fixed_intrinsic_parameters: Mapping[int, Sequence[str]] | None = None,
        fixed_points: Sequence[int] = (),
    ) -> ParameterMask:
        """
        Create a mask that fixes the gauge by the poses of two images.

        The pose of ``reference_image`` is fixed, which removes the rotation and
        translation of the scene, and the coordinate of the center of
        ``scale_image`` farthest from the reference center is fixed, which removes
        the scale.

        Parameters
        ----------
        reconstruction : Reconstruction
            Scene the mask is for, with at least two images.
        reference_image : int, default 0
            Image whose pose is fixed.
        scale_image : int, default 1
            Image one of whose center coordinates is fixed.
        fixed_intrinsics, fixed_intrinsic_parameters, fixed_points
            As for ``create``.

        Raises
        ------
        ValueError
            If the images are equal or out of range, or as ``create``.
        """
        if reference_image == scale_image:
            raise ValueError("Invalid gauge: the two images must differ.")
        image_count = reconstruction.image_count
        _ = cls._checked([reference_image, scale_image], image_count, "gauge images")
        offset = (
            reconstruction.extrinsics[scale_image].camera_center
            - reconstruction.extrinsics[reference_image].camera_center
        )
        coordinate = int(np.argmax(np.abs(offset)))
        return cls.create(
            reconstruction,
            fixed_poses=[reference_image],
            fixed_center_coordinates={scale_image: [coordinate]},
            fixed_intrinsics=fixed_intrinsics,
            fixed_intrinsic_parameters=fixed_intrinsic_parameters,
            fixed_points=fixed_points,
        )

    def validate_for[S: SingleRotation](
        self, reconstruction: Reconstruction[S]
    ) -> None:
        """
        Check that the masks match the shapes of ``reconstruction``.

        Raises
        ------
        ValueError
            If a mask does not match.
        """
        if len(self.rotations) != reconstruction.image_count:
            raise ValueError(
                f"Invalid mask: has {len(self.rotations)} images, the reconstruction {reconstruction.image_count}."
            )
        if len(self.points) != reconstruction.point_count:
            raise ValueError(
                f"Invalid mask: has {len(self.points)} points, the reconstruction {reconstruction.point_count}."
            )
        if len(self.intrinsics) != reconstruction.intrinsic_count:
            raise ValueError(
                f"Invalid mask: has {len(self.intrinsics)} intrinsics, the reconstruction {reconstruction.intrinsic_count}."
            )
        for index, (mask, intrinsic) in enumerate(
            zip(self.intrinsics, reconstruction.intrinsics, strict=True)
        ):
            expected = len(intrinsic.camera_model.parameter_names())
            if len(mask) != expected:
                raise ValueError(
                    f"Invalid mask: intrinsic {index} has {len(mask)} parameters, its model {expected}."
                )

    @staticmethod
    def _mask(values: BoolArray, name: str, dimension: int) -> BoolArray:
        array = np.array(values, copy=True)
        if array.dtype != np.bool_:
            raise ValueError(f"Invalid {name}: must be boolean.")
        if array.ndim != dimension:
            raise ValueError(
                f"Invalid {name}: must have {dimension} dimension(s), got shape {array.shape}."
            )
        array.setflags(write=False)
        return array

    @staticmethod
    def _checked(indices: Sequence[int], count: int, name: str) -> list[int]:
        checked = [int(index) for index in indices]
        if any(index < 0 or index >= count for index in checked):
            raise ValueError(f"Invalid {name}: must lie in [0, {count}).")
        return checked
