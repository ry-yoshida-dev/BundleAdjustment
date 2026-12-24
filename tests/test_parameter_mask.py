"""Tests for ParameterMask."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import BoolArray

from bundle_adjustment import ParameterMask

from .conftest import Scene


class TestCreate:
    def test_frees_everything_by_default(self, scene: Scene) -> None:
        mask = ParameterMask.create(scene.truth)
        assert mask.rotations.shape == (8,)
        assert mask.centers.shape == (8, 3)
        assert [len(intrinsic) for intrinsic in mask.intrinsics] == [5, 17]
        assert all(np.all(intrinsic) for intrinsic in mask.intrinsics)
        assert np.all(mask.rotations) and np.all(mask.centers) and np.all(mask.points)

    def test_fixes_what_is_named(self, scene: Scene) -> None:
        mask = ParameterMask.create(
            scene.truth,
            fixed_poses=[2],
            fixed_rotations=[4],
            fixed_center_coordinates={5: [1]},
            fixed_intrinsics=[0],
            fixed_intrinsic_parameters={1: ["k1"]},
            fixed_points=[3],
        )
        rotations = np.ones(8, dtype=np.bool_)
        rotations[[2, 4]] = False
        np.testing.assert_array_equal(mask.rotations, rotations)
        centers = np.ones((8, 3), dtype=np.bool_)
        centers[2] = False
        centers[5, 1] = False
        np.testing.assert_array_equal(mask.centers, centers)
        assert not np.any(mask.intrinsics[0])
        names = scene.truth.intrinsics[1].camera_model.parameter_names()
        assert not mask.intrinsics[1][names.index("k1")]
        assert np.count_nonzero(~mask.intrinsics[1]) == 1
        np.testing.assert_array_equal(np.flatnonzero(~mask.points), [3])
        assert not mask.rotations.flags.writeable

    def test_rejects_unknown_names_and_indices(self, scene: Scene) -> None:
        with pytest.raises(ValueError, match="parameter name"):
            _ = ParameterMask.create(
                scene.truth, fixed_intrinsic_parameters={0: ["k1"]}
            )
        with pytest.raises(ValueError, match="fixed points"):
            _ = ParameterMask.create(scene.truth, fixed_points=[100])
        with pytest.raises(ValueError, match="coordinates"):
            _ = ParameterMask.create(scene.truth, fixed_center_coordinates={0: [3]})


class TestGauge:
    def test_fixes_one_pose_and_one_center_coordinate(self, scene: Scene) -> None:
        mask = ParameterMask.fixing_gauge(scene.truth, reference_image=1, scale_image=4)
        offset = (
            scene.truth.extrinsics[4].camera_center
            - scene.truth.extrinsics[1].camera_center
        )
        centers = np.ones((8, 3), dtype=np.bool_)
        centers[1] = False
        centers[4, np.argmax(np.abs(offset))] = False
        np.testing.assert_array_equal(mask.centers, centers)
        np.testing.assert_array_equal(np.flatnonzero(~mask.rotations), [1])

    def test_rejects_one_image(self, scene: Scene) -> None:
        with pytest.raises(ValueError, match="differ"):
            _ = ParameterMask.fixing_gauge(
                scene.truth, reference_image=2, scale_image=2
            )


class TestValidation:
    def test_rejects_invalid_masks(self) -> None:
        with pytest.raises(ValueError, match="boolean"):
            _ = ParameterMask(
                rotations=cast(BoolArray, np.ones(2)),
                centers=np.ones((2, 3), dtype=np.bool_),
                intrinsics=[],
                points=np.ones(1, dtype=np.bool_),
            )
        with pytest.raises(ValueError, match="centers"):
            _ = ParameterMask(
                rotations=np.ones(2, dtype=np.bool_),
                centers=np.ones((3, 3), dtype=np.bool_),
                intrinsics=[],
                points=np.ones(1, dtype=np.bool_),
            )

    def test_rejects_another_scene(self, scene: Scene) -> None:
        mask = ParameterMask(
            rotations=np.ones(8, dtype=np.bool_),
            centers=np.ones((8, 3), dtype=np.bool_),
            intrinsics=[np.ones(5, dtype=np.bool_), np.ones(4, dtype=np.bool_)],
            points=np.ones(40, dtype=np.bool_),
        )
        with pytest.raises(ValueError, match="intrinsic 1"):
            mask.validate_for(scene.truth)
