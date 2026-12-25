"""Shared fixtures for bundle_adjustment tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix, RotationVectors

from bundle_adjustment import Observations, ParameterMask, Reconstruction

RIGHT = CoordinateHandedness.RIGHT
FIXED_DISTORTION = ("skew", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")


@dataclass(frozen=True)
class Scene:
    """A reconstruction, its exact observations, and a mask that fixes the gauge."""

    truth: Reconstruction[RotationMatrix]
    observations: Observations
    mask: ParameterMask


def make_scene(
    image_count: int,
    point_count: int,
    seed: int,
    intrinsic_count: int = 2,
    target_spread: float = 0.0,
) -> Scene:
    """
    Return cameras around a cube of points, with varied elevations and rolls.

    Images cycle through a pinhole, a radial-tangential, and a second pinhole
    camera, the first ``intrinsic_count`` of them; the gauge, the skews, and the
    higher distortion coefficients are fixed. Each camera aims at the center of
    the cube, or at a point drawn uniformly within ``target_spread`` of it, so
    that the optical axes do not all meet.
    """
    generator = np.random.default_rng(seed)
    points = generator.uniform(-1.0, 1.0, (point_count, 3))
    targets = np.zeros((image_count, 3))
    if target_spread > 0.0:
        targets = generator.uniform(-target_spread, target_spread, (image_count, 3))
    image_size = np.array([640, 480])
    candidates: list[SingleIntrinsic[CameraModel]] = [
        SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=600.0, fy=600.0, cx=320.0, cy=240.0
            ),
            image_size=image_size,
            pixel_origin=PixelOrigin.CENTER,
        ),
        SingleIntrinsic(
            camera_model=RadialTangentialCameraModel.create(
                fx=500.0, fy=505.0, cx=322.0, cy=238.0, k1=-0.1, k2=0.01
            ),
            image_size=image_size,
            pixel_origin=PixelOrigin.CENTER,
        ),
        SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=650.0, fy=640.0, cx=318.0, cy=244.0
            ),
            image_size=image_size,
            pixel_origin=PixelOrigin.CENTER,
        ),
    ]
    intrinsics = candidates[:intrinsic_count]
    elevations = [-30.0, 10.0, 45.0, -10.0, 30.0]
    extrinsics: list[SingleExtrinsic[RotationMatrix]] = []
    for index in range(image_count):
        azimuth = 2.0 * math.pi * index / image_count
        elevation = math.radians(elevations[index % len(elevations)])
        eye = 6.0 * np.array(
            [
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                math.sin(elevation),
            ]
        )
        roll = math.radians(25.0 * ((index % 3) - 1))
        up = np.array(
            [
                -math.sin(roll) * math.sin(azimuth),
                math.sin(roll) * math.cos(azimuth),
                math.cos(roll),
            ]
        )
        extrinsics.append(
            SingleExtrinsic.look_at(
                eye, cast(FloatArray, targets[index]), up, RotationMatrix, RIGHT
            )
        )
    truth = Reconstruction(
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        intrinsic_indices=np.arange(image_count) % intrinsic_count,
        points=points,
    )
    image_indices = np.repeat(np.arange(image_count), point_count)
    point_indices = np.tile(np.arange(point_count), image_count)
    pixels = np.concatenate(
        [truth.camera(index).project(points).pixels for index in range(image_count)]
    )
    fixed_parameters = {0: ["skew"], 1: list(FIXED_DISTORTION), 2: ["skew"]}
    mask = ParameterMask.fixing_gauge(
        truth,
        fixed_intrinsic_parameters={
            index: fixed_parameters[index] for index in range(intrinsic_count)
        },
    )
    return Scene(
        truth=truth,
        observations=Observations.isotropic(image_indices, point_indices, pixels),
        mask=mask,
    )


def perturbed(
    scene: Scene, seed: int, scale: float = 0.05
) -> Reconstruction[RotationMatrix]:
    """
    Return the scene with free poses, intrinsics, and points disturbed.

    Fixed parameters keep their true values, so the truth stays a solution.
    """
    generator = np.random.default_rng(seed)
    truth = scene.truth
    count = truth.image_count
    angles = scale * 0.1 * generator.normal(size=(count, 3))
    rotations = RotationVectors(
        value=angles * scene.mask.rotations[:, np.newaxis]
    ).rotation_matrix @ np.stack(
        [extrinsic.rotation_matrix for extrinsic in truth.extrinsics]
    )
    centers = (
        np.stack([extrinsic.camera_center for extrinsic in truth.extrinsics])
        + scale * generator.normal(size=(count, 3)) * scene.mask.centers
    )
    translations = -(rotations @ centers[:, :, np.newaxis])
    matrices = np.concatenate([rotations, translations], axis=2)
    extrinsics = [
        SingleExtrinsic.from_matrix(
            cast(FloatArray, matrices[index]), RotationMatrix, RIGHT
        )
        for index in range(count)
    ]
    intrinsics: list[SingleIntrinsic[CameraModel]] = []
    for intrinsic, free in zip(truth.intrinsics, scene.mask.intrinsics, strict=True):
        parameters = intrinsic.camera_model.parameters
        relative = scale * 0.2 * generator.normal(size=parameters.shape)
        shifted = parameters + relative * np.maximum(np.abs(parameters), 0.1) * free
        intrinsics.append(
            intrinsic.with_camera_model(intrinsic.camera_model.with_parameters(shifted))
        )
    points = (
        truth.points
        + scale
        * generator.normal(size=truth.points.shape)
        * (scene.mask.points[:, np.newaxis])
    )
    return Reconstruction(
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        intrinsic_indices=truth.intrinsic_indices,
        points=points,
    )


def largest_magnitude(array: FloatArray) -> float:
    """Return the largest absolute entry of an array."""
    return float(np.linalg.norm(array.ravel(), ord=np.inf))


@pytest.fixture(scope="session")
def scene() -> Scene:
    """Return eight images of forty points."""
    return make_scene(image_count=8, point_count=40, seed=0)


def transformed(
    reconstruction: Reconstruction[RotationMatrix],
    rotation_vector: FloatArray,
    scale: float,
    translation: FloatArray,
) -> Reconstruction[RotationMatrix]:
    """
    Return the scene moved by the similarity ``X ↦ s Q X + t``, which keeps every pixel.

    Points and camera centers move by the similarity and rotations become ``R Qᵀ``.
    """
    rotation = cast(
        FloatArray,
        RotationVectors(value=rotation_vector[np.newaxis]).rotation_matrix[0],
    )
    rotations = (
        np.stack([extrinsic.rotation_matrix for extrinsic in reconstruction.extrinsics])
        @ rotation.T
    )
    centers = (
        scale
        * np.stack([extrinsic.camera_center for extrinsic in reconstruction.extrinsics])
        @ rotation.T
        + translation
    )
    translations = -(rotations @ centers[:, :, np.newaxis])
    matrices = np.concatenate([rotations, translations], axis=2)
    return Reconstruction(
        intrinsics=reconstruction.intrinsics,
        extrinsics=[
            SingleExtrinsic.from_matrix(
                cast(FloatArray, matrices[index]), RotationMatrix, RIGHT
            )
            for index in range(reconstruction.image_count)
        ],
        intrinsic_indices=reconstruction.intrinsic_indices,
        points=scale * reconstruction.points @ rotation.T + translation,
    )


def camera_centers(reconstruction: Reconstruction[RotationMatrix]) -> FloatArray:
    """Return the camera centers of a scene, with shape (N, 3)."""
    return np.stack(
        [extrinsic.camera_center for extrinsic in reconstruction.extrinsics]
    )


def antenna_positions(
    reconstruction: Reconstruction[RotationMatrix], lever_arm: FloatArray
) -> FloatArray:
    """Return ``C + Rᵀ l`` of each image, where a GNSS antenna with lever arm l sits."""
    rotations = np.stack(
        [extrinsic.rotation_matrix for extrinsic in reconstruction.extrinsics]
    )
    return camera_centers(reconstruction) + np.swapaxes(rotations, 1, 2) @ lever_arm
