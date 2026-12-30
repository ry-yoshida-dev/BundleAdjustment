"""Tests for panoramas, whose image continues at its opposite side."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    EquirectangularCameraModel,
    PixelOrigin,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix, RotationVectors

from bundle_adjustment import (
    BundleAdjuster,
    HuberLoss,
    Observations,
    ParameterMask,
    Reconstruction,
)

from .conftest import RIGHT, Scene, largest_magnitude
from .dense_reference import dense_problem

WIDTH, HEIGHT = 2000, 1000
IMAGE_COUNT, POINT_COUNT = 4, 40


@pytest.fixture(scope="module")
def panoramas() -> Scene:
    """
    Return panoramas whose pixels lie one pixel right of the projections, across the seam for one.

    The first point lies behind the first camera, half a pixel from the seam.
    """
    generator = np.random.default_rng(0)
    points = generator.uniform(-5.0, 5.0, (POINT_COUNT, 3))
    rotations = RotationVectors(
        value=generator.normal(size=(IMAGE_COUNT, 3))
    ).rotation_matrix
    centers = generator.uniform(-2.0, 2.0, (IMAGE_COUNT, 3))
    angle = np.pi * (1.0 - 1.0 / WIDTH)
    points[0] = centers[0] + 4.0 * (
        np.array([np.sin(angle), 0.1, np.cos(angle)]) @ rotations[0]
    )
    translations = -(rotations @ centers[:, :, np.newaxis])
    matrices = np.concatenate([rotations, translations], axis=2)
    intrinsic: SingleIntrinsic[CameraModel] = SingleIntrinsic(
        camera_model=EquirectangularCameraModel.from_image_size(
            width=WIDTH, height=HEIGHT, corner_offset=-0.5
        ),
        image_size=np.array([WIDTH, HEIGHT]),
        pixel_origin=PixelOrigin.CENTER,
    )
    truth = Reconstruction(
        intrinsics=[intrinsic],
        extrinsics=[
            SingleExtrinsic.from_matrix(
                cast(FloatArray, matrices[index]), RotationMatrix, RIGHT
            )
            for index in range(IMAGE_COUNT)
        ],
        intrinsic_indices=np.zeros(IMAGE_COUNT, dtype=np.int64),
        points=points,
    )
    pixels = np.concatenate(
        [
            truth.camera(index).project(points).pixels + np.array([1.0, 0.0])
            for index in range(IMAGE_COUNT)
        ]
    )
    pixels[:, 0] = (pixels[:, 0] + 0.5) % WIDTH - 0.5
    return Scene(
        truth=truth,
        observations=Observations.isotropic(
            np.repeat(np.arange(IMAGE_COUNT), POINT_COUNT),
            np.tile(np.arange(POINT_COUNT), IMAGE_COUNT),
            pixels,
        ),
        mask=ParameterMask.fixing_gauge(
            truth, fixed_intrinsic_parameters={0: ["cx", "cy", "skew"]}
        ),
    )


def test_errors_are_taken_across_the_seam(panoramas: Scene) -> None:
    """A pixel beyond the seam is as far from its projection as everywhere else."""
    assert panoramas.observations.pixels[0, 0] < 1.0
    fixed = ParameterMask.create(
        panoramas.truth,
        fixed_poses=range(IMAGE_COUNT),
        fixed_intrinsics=[0],
        fixed_points=range(POINT_COUNT),
    )
    result = BundleAdjuster().adjust(panoramas.truth, panoramas.observations, fixed)
    np.testing.assert_allclose(
        result.residuals, np.tile([-1.0, 0.0], (len(result.residuals), 1)), atol=1e-9
    )


def test_an_observation_beyond_the_seam_does_not_spoil_the_adjustment(
    panoramas: Scene,
) -> None:
    result = BundleAdjuster().adjust(
        panoramas.truth, panoramas.observations, panoramas.mask
    )
    assert result.termination_reason.is_converged
    assert largest_magnitude(result.residuals) < 1.5
    np.testing.assert_allclose(
        result.reconstruction.points, panoramas.truth.points, atol=0.1
    )


def test_gradient_across_the_seam_matches_finite_differences(panoramas: Scene) -> None:
    """The turn between the sides of the image grows with the focal length."""
    dense = dense_problem(
        BundleAdjuster(loss=HuberLoss(scale=0.8)),
        panoramas.truth,
        panoramas.observations,
        panoramas.mask,
    )
    size = dense.system_size
    step = 1e-6
    numeric = np.zeros(len(dense.gradient))
    for index in range(len(numeric)):
        offset = np.zeros(len(numeric))
        offset[index] = step
        numeric[index] = (
            dense.cost(offset[:size], offset[size:])
            - dense.cost(-offset[:size], -offset[size:])
        ) / (2.0 * step)
    np.testing.assert_allclose(
        -dense.gradient, numeric, atol=1e-6 * largest_magnitude(numeric)
    )
