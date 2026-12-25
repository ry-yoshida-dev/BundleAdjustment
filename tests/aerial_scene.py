"""A synthetic nadir flight over gentle terrain, with GNSS antenna positions and markers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray, IntegerArray
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix, RotationVectors

from bundle_adjustment import Observations, Reconstruction

IMAGE_SIZE = np.array([640, 480])


@dataclass(frozen=True)
class AerialScene:
    """
    A nadir flight of three strips in alternating directions, and its exact observations.

    Parameters
    ----------
    truth : Reconstruction
        Cameras with strong barrel distortion, and terrain points in metres.
    observations : Observations
        Exact pixels of every point inside each image.
    control_indices : IntegerArray
        Markers at the corners and the center of the block.
    check_indices : IntegerArray
        Markers between them.
    """

    truth: Reconstruction[RotationMatrix]
    observations: Observations
    control_indices: IntegerArray
    check_indices: IntegerArray


def make_aerial_scene(seed: int) -> AerialScene:
    """
    Return 3 × 5 nadir images at 40 m above terrain of ±2 m, with small tilts.

    The camera has the radial distortion ``k1 = −0.05``, about 2 % at the image
    corners, which a camera model without distortion can only absorb by bending
    the block into a dome.
    """
    generator = np.random.default_rng(seed)
    grid = np.linspace(-44.0, 44.0, 20)
    x, y = np.meshgrid(grid, np.linspace(-34.0, 34.0, 15))
    planar = np.stack([x.ravel(), y.ravel()], axis=1) + generator.uniform(
        -2.0, 2.0, (x.size, 2)
    )
    heights = 2.0 * np.sin(planar[:, 0] / 17.0) * np.cos(planar[:, 1] / 13.0)
    points = np.concatenate([planar, heights[:, np.newaxis]], axis=1)
    intrinsic: SingleIntrinsic[CameraModel] = SingleIntrinsic(
        camera_model=RadialTangentialCameraModel.create(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0, k1=-0.05
        ),
        image_size=IMAGE_SIZE,
        pixel_origin=PixelOrigin.CENTER,
    )
    north = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    south = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    extrinsics: list[SingleExtrinsic[RotationMatrix]] = []
    for strip, strip_y in enumerate((-20.0, 0.0, 20.0)):
        heading = north if strip % 2 == 0 else south
        for image_x in (-24.0, -12.0, 0.0, 12.0, 24.0):
            tilt = cast(
                FloatArray,
                RotationVectors(
                    value=generator.normal(0.0, 0.02, (1, 3))
                ).rotation_matrix[0],
            )
            rotation = tilt @ heading
            center = np.array([image_x, strip_y, 40.0]) + generator.normal(0.0, 0.5, 3)
            matrix = np.concatenate(
                [rotation, -(rotation @ center)[:, np.newaxis]], axis=1
            )
            extrinsics.append(
                SingleExtrinsic.from_matrix(
                    matrix, RotationMatrix, CoordinateHandedness.RIGHT
                )
            )
    truth = Reconstruction(
        intrinsics=[intrinsic],
        extrinsics=extrinsics,
        intrinsic_indices=np.zeros(len(extrinsics), dtype=np.int64),
        points=points,
    )
    image_parts: list[IntegerArray] = []
    point_parts: list[IntegerArray] = []
    pixel_parts: list[FloatArray] = []
    for index in range(truth.image_count):
        projected = truth.camera(index).project(points)
        pixels = projected.pixels
        is_inside = (
            projected.is_valid
            & np.all(pixels >= 0.0, axis=1)
            & np.all(pixels < IMAGE_SIZE, axis=1)
        )
        visible = np.flatnonzero(is_inside)
        image_parts.append(np.full(len(visible), index, dtype=np.int64))
        point_parts.append(visible)
        pixel_parts.append(pixels[visible])
    corners = [
        int(np.argmin(np.sum((planar - corner) ** 2, axis=1)))
        for corner in (
            [-32.0, -24.0],
            [32.0, -24.0],
            [-32.0, 24.0],
            [32.0, 24.0],
            [0.0, 0.0],
        )
    ]
    between = [
        int(np.argmin(np.sum((planar - spot) ** 2, axis=1)))
        for spot in ([-20.0, -15.0], [20.0, 15.0], [-20.0, 15.0], [20.0, -15.0])
    ]
    return AerialScene(
        truth=truth,
        observations=Observations.isotropic(
            np.concatenate(image_parts),
            np.concatenate(point_parts),
            np.concatenate(pixel_parts),
        ),
        control_indices=np.array(corners),
        check_indices=np.array(between),
    )


def fit_similarity(
    source: FloatArray, target: FloatArray
) -> tuple[FloatArray, float, FloatArray]:
    """
    Return the least-squares similarity ``x ↦ s Q x + t`` from ``source`` to ``target``.

    The closed form of Umeyama (1991), as a 7-parameter georeferencing of a
    reconstruction by control points.

    Returns
    -------
    tuple[FloatArray, float, FloatArray]
        The rotation vector of Q, the scale s, and the translation t.
    """
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    centered_source = source - source_mean
    left, values, right = np.linalg.svd((target - target_mean).T @ centered_source)
    signs = np.ones(3)
    signs[2] = 1.0 if cast(float, np.linalg.det(left @ right)) > 0.0 else -1.0
    rotation = (left * signs) @ right
    scale = float(np.sum(values * signs)) / float(np.sum(centered_source**2))
    rotation_vector = RotationMatrix(value=rotation).rotation_vector
    return rotation_vector, scale, target_mean - scale * rotation @ source_mean
