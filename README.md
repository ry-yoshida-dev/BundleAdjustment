# BundleAdjustment

## Overview

`bundle_adjustment` refines cameras and points together by minimizing reprojection errors, for cameras of any [camera-parameter](https://github.com/ry-yoshida-dev/CameraParameter) model: pinhole, distorted, fisheye, or panoramic. It solves the Levenberg-Marquardt normal equations with the points eliminated (Schur complement), and propagates the pixel covariances into covariances of poses, camera centers, intrinsics, and points.

- **Scene**: intrinsics shared by any number of images, world-to-camera poses in any rotation representation, and world points.
- **Observations**: pixels of points in images, each with its own covariance.
- **Fixed parameters**: rotations, camera center coordinates, single camera model parameters (such as the skew or a distortion coefficient), and points (such as control points). `ParameterMask.fixing_gauge` removes the similarity freedom of the scene.
- **Covariances**: first-order covariances of every free parameter, optionally scaled by the a posteriori variance factor.

| Robust loss | ρ(s) of the squared whitened error s | Effect on outliers |
| --- | --- | --- |
| `TrivialLoss` | s | None: least squares |
| `HuberLoss` | s, then 2c√s − c² | Linear growth beyond c |
| `SoftL1Loss` | 2c²(√(1 + s/c²) − 1) | Smooth Huber |
| `CauchyLoss` | c² log(1 + s/c²) | Logarithmic growth, strong suppression |

The reduced system is dense in the free camera parameters, so its cost grows with their cube: a scene of 60 images and 3,000 points takes a few seconds.

## Installation

Python 3.12 or newer.

```bash
pip install git+https://github.com/ry-yoshida-dev/BundleAdjustment.git
```

## Usage

```python
import numpy as np
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix

from bundle_adjustment import (
    BundleAdjuster,
    CauchyLoss,
    Observations,
    ParameterMask,
    Reconstruction,
)

# One physical camera takes four images of a cube of points.
intrinsic: SingleIntrinsic[CameraModel] = SingleIntrinsic(
    camera_model=RadialTangentialCameraModel.create(
        fx=800.0, fy=800.0, cx=640.0, cy=360.0, k1=-0.05
    ),
    image_size=np.array([1280, 720]),
    pixel_origin=PixelOrigin.CENTER,
)
eyes = [[6.0, 0.0, 2.0], [0.0, 6.0, -1.0], [-6.0, 0.0, 3.0], [0.0, -6.0, 1.0]]
extrinsics = [
    SingleExtrinsic.look_at(
        eye,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        RotationMatrix,
        CoordinateHandedness.RIGHT,
    )
    for eye in eyes
]
generator = np.random.default_rng(0)
points = generator.uniform(-1.0, 1.0, (50, 3))
scene = Reconstruction(
    intrinsics=[intrinsic],
    extrinsics=extrinsics,
    intrinsic_indices=np.zeros(4, dtype=np.int64),
    points=points,
)

# Observed pixels with a standard deviation of 0.5 pixels.
image_indices = np.repeat(np.arange(4), 50)
point_indices = np.tile(np.arange(50), 4)
pixels = np.concatenate(
    [scene.camera(index).project(points).pixels for index in range(4)]
)
pixels += generator.normal(0.0, 0.5, pixels.shape)
observations = Observations.isotropic(
    image_indices, point_indices, pixels, standard_deviation=0.5
)

# Fix the gauge, the skew, and the unused distortion coefficients; refine the rest.
unused = ["skew", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"]
mask = ParameterMask.fixing_gauge(scene, fixed_intrinsic_parameters={0: unused})
adjuster = BundleAdjuster(loss=CauchyLoss(scale=3.0))
result = adjuster.adjust(scene, observations, mask)
print(result.termination_reason, result.final_cost)

covariance = adjuster.covariances(result.reconstruction, observations, mask)
point_errors = np.sqrt(np.diagonal(covariance.points, axis1=1, axis2=2))  # (50, 3)
center_errors = np.sqrt(
    np.diagonal(covariance.camera_centers, axis1=1, axis2=2)
)  # (4, 3)
```

Poses are refined as a rotation increment in the camera frame and the camera center in the world, so `ReconstructionCovariance.camera_centers` gives the uncertainty of each camera position directly.
