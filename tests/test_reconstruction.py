"""Tests for Reconstruction and Observations."""

from __future__ import annotations

import numpy as np
import pytest
from camera_parameter import CoordinateHandedness, SingleExtrinsic
from handedness_rotation import HandednessMismatchError
from rotation import RotationMatrix

from bundle_adjustment import Observations, Reconstruction

from .conftest import Scene


class TestReconstruction:
    def test_counts_and_cameras(self, scene: Scene) -> None:
        truth = scene.truth
        assert (truth.image_count, truth.intrinsic_count, truth.point_count) == (
            8,
            2,
            40,
        )
        assert truth.coordinate_handedness is CoordinateHandedness.RIGHT
        camera = truth.camera(3)
        assert camera.intrinsic is truth.intrinsics[1]
        assert camera.extrinsic is truth.extrinsics[3]
        assert not truth.points.flags.writeable
        assert isinstance(truth.extrinsics, tuple)

    def test_rejects_invalid_scenes(self, scene: Scene) -> None:
        truth = scene.truth
        with pytest.raises(ValueError, match="intrinsic indices"):
            _ = Reconstruction(
                intrinsics=truth.intrinsics,
                extrinsics=truth.extrinsics,
                intrinsic_indices=np.full(8, 2),
                points=truth.points,
            )
        with pytest.raises(ValueError, match="points"):
            _ = Reconstruction(
                intrinsics=truth.intrinsics,
                extrinsics=truth.extrinsics,
                intrinsic_indices=truth.intrinsic_indices,
                points=np.full((2, 3), np.nan),
            )
        with pytest.raises(ValueError, match="intrinsic"):
            _ = Reconstruction(
                intrinsics=[],
                extrinsics=truth.extrinsics,
                intrinsic_indices=truth.intrinsic_indices,
                points=truth.points,
            )

    def test_rejects_mixed_handedness(self, scene: Scene) -> None:
        left = SingleExtrinsic.identity(RotationMatrix, CoordinateHandedness.LEFT)
        with pytest.raises(HandednessMismatchError):
            _ = Reconstruction(
                intrinsics=scene.truth.intrinsics,
                extrinsics=[scene.truth.extrinsics[0], left],
                intrinsic_indices=np.array([0, 1]),
                points=scene.truth.points,
            )


class TestObservations:
    def test_isotropic_and_whitening(self) -> None:
        observations = Observations.isotropic(
            [0, 1], [2, 3], [[1.0, 2.0], [3.0, 4.0]], standard_deviation=0.5
        )
        assert observations.count == 2
        np.testing.assert_allclose(
            observations.covariances, np.broadcast_to(np.eye(2) * 0.25, (2, 2, 2))
        )
        whitening = observations.whitening_matrices
        np.testing.assert_allclose(
            np.swapaxes(whitening, 1, 2) @ whitening,
            np.linalg.inv(observations.covariances),
        )

    def test_per_observation_covariances(self) -> None:
        covariances = np.array([[[4.0, 1.0], [1.0, 2.0]], [[1.0, 0.0], [0.0, 9.0]]])
        observations = Observations(
            image_indices=np.array([0, 0]),
            point_indices=np.array([0, 1]),
            pixels=np.zeros((2, 2)),
            covariances=covariances,
        )
        whitening = observations.whitening_matrices
        np.testing.assert_allclose(
            whitening @ covariances @ np.swapaxes(whitening, 1, 2),
            np.broadcast_to(np.eye(2), (2, 2, 2)),
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        ("covariances", "message"),
        [
            (np.array([[1.0, 0.5], [0.0, 1.0]]), "symmetric"),
            (np.array([[1e-8, 5e-9], [0.0, 1e-8]]), "symmetric"),
            (np.array([[1.0, 0.0], [0.0, -1.0]]), "positive definite"),
            (np.eye(3), "shape"),
        ],
    )
    def test_rejects_invalid_covariances(
        self, covariances: np.ndarray, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _ = Observations(
                image_indices=np.array([0]),
                point_indices=np.array([0]),
                pixels=np.zeros((1, 2)),
                covariances=covariances,
            )

    def test_rejects_invalid_indices(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            _ = Observations.isotropic([-1], [0], [[0.0, 0.0]])
        with pytest.raises(ValueError, match="integers"):
            _ = Observations.isotropic([0.5], [0], [[0.0, 0.0]])
        with pytest.raises(ValueError, match="shape"):
            _ = Observations.isotropic([0, 1], [0], [[0.0, 0.0]])
        with pytest.raises(ValueError, match="standard deviation"):
            _ = Observations.isotropic([0], [0], [[0.0, 0.0]], standard_deviation=0.0)
