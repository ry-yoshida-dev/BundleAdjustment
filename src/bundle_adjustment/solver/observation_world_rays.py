from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .batched import apply, transposed
from .bundle_state import BundleState

_CONDITION_TOLERANCE = 1e-12


@dataclass(frozen=True)
class ObservationWorldRays:
    """
    World rays of observations through the cameras of a state.

    Parameters
    ----------
    origins : FloatArray
        World start point of each ray, with shape (R, 3).
    directions : FloatArray
        Unit world direction of each ray, with shape (R, 3).
    is_valid : BoolArray
        Whether the camera model unprojects each pixel, with shape (R,).
    """

    origins: FloatArray
    directions: FloatArray
    is_valid: BoolArray

    @classmethod
    def unproject(
        cls, state: BundleState, images: IntegerArray, pixels: FloatArray
    ) -> ObservationWorldRays:
        """
        Return the world rays of pixels observed by images.

        Parameters
        ----------
        state : BundleState
            Cameras; the origins are relative to its origin.
        images : IntegerArray
            Image of each pixel, with shape (R,).
        pixels : FloatArray
            Observed pixels with shape (R, 2).
        """
        count = len(images)
        origins = np.zeros((count, 3), dtype=np.float64)
        directions = np.zeros((count, 3), dtype=np.float64)
        is_valid = np.zeros(count, dtype=np.bool_)
        models = state.intrinsic_indices[images]
        for index, model in enumerate(state.camera_models):
            selected = np.flatnonzero(np.equal(models, index))
            if len(selected) == 0:
                continue
            rays = model.unproject(pixels[selected])
            origins[selected] = rays.origins
            directions[selected] = rays.directions
            is_valid[selected] = rays.is_valid
        to_world = transposed(state.rotations[images])
        return cls(
            origins=state.centers[images] + apply(to_world, origins),
            directions=apply(to_world, directions),
            is_valid=is_valid,
        )

    def midpoints(self, keys: IntegerArray, count: int) -> tuple[FloatArray, BoolArray]:
        """
        Return the point nearest to the valid rays of each key in least squares.

        Each point minimizes ``Σ |(I − d dᵀ)(X − o)|²`` over its rays, the linear
        triangulation that needs no pixel model and generalizes the midpoint of
        two rays.

        Parameters
        ----------
        keys : IntegerArray
            Key of each ray in [0, count), with shape (R,).
        count : int
            Number of keys.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            The points, with shape (count, 3), and whether rays in at least two
            directions determine each, (count,); undetermined points are zero.
        """
        projectors = (
            np.eye(3)
            - self.directions[:, :, np.newaxis] * (self.directions[:, np.newaxis, :])
        )
        projectors = projectors * self.is_valid[:, np.newaxis, np.newaxis]
        normals = np.zeros((count, 3, 3), dtype=np.float64)
        np.add.at(normals, keys, projectors)
        right = np.zeros((count, 3), dtype=np.float64)
        np.add.at(right, keys, apply(projectors, self.origins))
        values = np.linalg.eigvalsh(normals)
        is_determined = values[:, 0] > _CONDITION_TOLERANCE * np.maximum(
            values[:, 2], 1.0
        )
        points = np.zeros((count, 3), dtype=np.float64)
        points[is_determined] = np.linalg.solve(
            normals[is_determined], right[is_determined][:, :, np.newaxis]
        )[:, :, 0]
        return points, is_determined

    @staticmethod
    def largest_angles(
        points: FloatArray, centers: FloatArray, keys: IntegerArray, count: int
    ) -> FloatArray:
        """
        Return the largest angle at each point between two of its viewing rays.

        Parameters
        ----------
        points : FloatArray
            Points with shape (count, 3).
        centers : FloatArray
            Camera center of each ray, with shape (R, 3).
        keys : IntegerArray
            Point of each ray, with shape (R,).
        count : int
            Number of points.

        Returns
        -------
        FloatArray
            Angles in radians in [0, π], with shape (count,); zero for points
            with fewer than two rays.
        """
        offsets = points[keys] - centers
        lengths = np.linalg.norm(offsets, axis=1, keepdims=True)
        directions = offsets / np.where(lengths > 0.0, lengths, 1.0)
        angles = np.zeros(count, dtype=np.float64)
        order = np.argsort(keys, kind="stable")
        bounds = np.searchsorted(keys[order], np.arange(count + 1))
        for key in range(count):
            members = directions[order[bounds[key] : bounds[key + 1]]]
            if len(members) < 2:
                continue
            cosines = np.clip(members @ members.T, -1.0, 1.0)
            angles[key] = math.acos(float(np.min(cosines, axis=(0, 1))))
        return angles
