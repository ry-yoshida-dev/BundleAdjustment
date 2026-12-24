"""Tests for the blocks of the reduced camera system."""

from __future__ import annotations

import numpy as np

from bundle_adjustment import ParameterMask
from bundle_adjustment.solver import ParameterLayout

from .conftest import make_scene


def _layout() -> tuple[ParameterLayout, ParameterMask]:
    scene = make_scene(image_count=6, point_count=5, seed=0, intrinsic_count=3)
    mask = ParameterMask.create(
        scene.truth,
        fixed_poses=[2],
        fixed_center_coordinates={4: [1]},
        fixed_intrinsics=[1],
        fixed_intrinsic_parameters={0: ["skew"], 2: ["cx"]},
    )
    return ParameterLayout.from_mask(mask), mask


def test_blocks_are_posed_images_then_intrinsics_by_width() -> None:
    layout, _ = _layout()
    np.testing.assert_array_equal(layout.pose_blocks, [0, 1, -1, 2, 3, 4])
    np.testing.assert_array_equal(layout.posed_images, [0, 1, 3, 4, 5])
    assert layout.intrinsic_widths == (4, 0, 4)
    assert layout.intrinsic_offsets == (30, -1, 34)
    assert len(layout.width_groups) == 1
    assert layout.width_groups == ((0, 2),)
    assert layout.system_size == 38


def test_free_positions_follow_the_public_order() -> None:
    """Free parameters are numbered poses first in image order, then intrinsics."""
    layout, mask = _layout()
    pose_free = np.concatenate(
        [np.repeat(mask.rotations[:, np.newaxis], 3, axis=1), mask.centers], axis=1
    )
    free_count = int(np.count_nonzero(pose_free)) + 8
    assert layout.camera_parameter_count == free_count
    positions = layout.free_positions
    assert len(np.unique(positions)) == free_count
    pinned = np.flatnonzero(layout.is_pinned)
    np.testing.assert_array_equal(pinned, [6 * 3 + 4])
    assert np.all(np.diff(positions[: free_count - 8]) > 0)


def test_steps_scatter_back() -> None:
    layout, _ = _layout()
    vector = np.arange(1.0, layout.system_size + 1.0)
    vector[layout.is_pinned] = 0.0
    poses = layout.pose_steps(vector)
    np.testing.assert_array_equal(poses[2:3], 0.0)
    np.testing.assert_array_equal(poses[0:1], vector[np.newaxis, :6])
    np.testing.assert_array_equal(poses[4:5, 4:5], 0.0)
    step = layout.intrinsic_step(vector, 2)
    np.testing.assert_array_equal(step, [35.0, 36.0, 0.0, 37.0, 38.0])
    np.testing.assert_array_equal(layout.intrinsic_step(vector, 1)[:4], 0.0)
