# BundleAdjustment

## Overview

`bundle_adjustment` refines cameras and points together by minimizing reprojection errors, for cameras of any [camera-parameter](https://github.com/ry-yoshida-dev/CameraParameter) model: pinhole, distorted, fisheye, or panoramic. Each Levenberg-Marquardt step eliminates the points (Schur complement) over a sparsity structure analysed once per adjustment, with exact analytic derivatives, and the pixel covariances propagate into covariances of poses, camera centers, intrinsics, and points.

- **Scene**: intrinsics shared by any number of images, world-to-camera poses in any rotation representation, and world points.
- **Observations**: pixels of points in images, each with its own covariance. An observation that a step makes invalid, such as a point crossing a camera plane, is deactivated and reported instead of stalling the adjustment (`InvalidObservationPolicy`); when steps deactivate more than half of them (`max_deactivated_fraction`), the adjustment stops and reports `OBSERVATIONS_DEACTIVATED` rather than converging on the rest, and when none projects validly at the start it reports `NO_VALID_OBSERVATIONS`.
- **Fixed parameters**: rotations, camera center coordinates, single camera model parameters (such as the skew or a distortion coefficient), and points (such as control points). `ParameterMask.fixing_gauge` removes the similarity freedom of the scene.
- **Priors** (`Priors`): measured camera centers, such as GNSS fixes (`CameraCenterPriors`), with lever arms (antenna offsets in the camera frame), one per sensor or rig camera, each known or estimated, and an optional unknown shift per flight or GNSS session, measured camera orientations, such as IMU attitudes (`CameraOrientationPriors`), with covariances in the camera or world frame (`OrientationFrame`), scale bars, measured distances between points that fix the scale alone (`ScaleBars`), and control points (`ControlPoints`) whose role (`ControlPointRole`) is weighted, fixed, or check. Each measured position has a full 3 × 3 covariance, and each kind of prior its own robust loss. Priors add blocks to the camera matrix and to the point blocks before the points are eliminated, so both linear solvers keep their cost; the endpoints of scale bars, which couple two points, are estimated in the reduced camera system instead of being eliminated. Check points are left out and triangulated afterwards from the refined cameras. Metric and whitened residuals of every prior are reported (`PriorResiduals`). Once priors determine the similarity of the scene, such as three camera centers or control points not on one line, the gauge needs no fixing and the covariances are those of the world frame; `gauge_dimension` of the result and of the covariances reports the similarity degrees of freedom still undetermined, such as one for priors on one line, including those an estimated lever arm compensates (`is_lever_arm_determined` per lever arm).
- **Tied parameters**: groups of camera model parameters of one intrinsic refined as one unknown (`IntrinsicTie`), such as the shared focal length `fx = fy` of COLMAP's `SIMPLE_*` models. Tied parameters share one column of the reduced camera system, whose Jacobian is the sum of theirs, so they stay exactly equal, and their covariances are those of the shared unknown.
- **Covariances**: first-order covariances of every free parameter and the estimated lever arms and biases, with their cross-covariances with the poses, and predicted covariances of the triangulated check points, including the priors, optionally scaled by the a posteriori variance factor. With a free gauge, exactly the similarity directions that neither the fixed parameters nor the priors determine, alone or combined with the lever arm, are removed (Moore-Penrose inverse).
- **Termination**: Ceres defaults, a relative cost change of 1e-6, a relative step of 1e-8, and a gradient of 1e-10 of its initial value.

| Linear solver | Reduced camera system | Memory | Suited to |
| --- | --- | --- | --- |
| `DENSE_SCHUR` (default) | Formed from covisible block pairs, one in-place Cholesky factorization | C² for C ≈ 6 · images (+ 3 per lever arm, bias, and scale bar endpoint) | Local bundle adjustment, global up to about 2,000 images |
| `ITERATIVE_SCHUR` | Applied per observation, conjugate gradients with a `Preconditioner` | Linear in the observations | Larger global problems, well-connected scenes |

| Robust loss | ρ(s) of the squared whitened error s | Effect on outliers |
| --- | --- | --- |
| `TrivialLoss` | s | None: least squares |
| `HuberLoss` | s, then 2c√s − c² | Linear growth beyond c |
| `SoftL1Loss` | 2c²(√(1 + s/c²) − 1) | Smooth Huber |
| `CauchyLoss` | c² log(1 + s/c²) | Logarithmic growth, strong suppression |

Robust losses enter through the corrector of Ceres (Triggs et al.), which keeps the exact gradient and handles losses with ρ'' > 0 correctly. On a ring of 1,000 images, 50,000 points, and 400,000 observations, a dense step takes about 1.3 s.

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
print(result.termination_reason, result.final_cost, result.is_deactivated.sum())

covariance = adjuster.covariances(result.reconstruction, observations, mask)
point_errors = np.sqrt(np.diagonal(covariance.points, axis1=1, axis2=2))  # (50, 3)
center_errors = np.sqrt(
    np.diagonal(covariance.camera_centers, axis1=1, axis2=2)
)  # (4, 3)
```

For a shared focal length, tie `fx` and `fy`, which must start equal:

```python
mask = ParameterMask.fixing_gauge(
    scene,
    fixed_intrinsic_parameters={0: unused},
    tied_intrinsic_parameters={0: [("fx", "fy")]},
)
```

With GNSS positions of the images, refine without fixing the gauge; the priors place the scene in their world frame. Here the fixes are in projected coordinates (easting, northing, height), the antenna sits 10 cm above the projection center (y points down in the camera), and the horizontal and vertical accuracies are 2 and 5 cm. The start must first be moved near the frame of the priors by a similarity, such as the one Georeferencing estimates; otherwise the cameras are pulled away from their points and the adjustment stops with `TerminationReason.OBSERVATIONS_DEACTIVATED`. Here the closed form of Umeyama fits it to the camera centers:

```python
from bundle_adjustment import CameraCenterPriors, PositionMeasurements, Priors

offset = np.array([500000.0, 4000000.0, 50.0])
gnss = np.array(eyes) + offset + generator.normal(0.0, 0.02, (4, 3))  # antennas
priors = Priors(
    camera_centers=CameraCenterPriors(
        image_indices=np.arange(4),
        measurements=PositionMeasurements.per_axis(gnss, [0.02, 0.02, 0.05]),
        lever_arms=np.array([0.0, -0.1, 0.0]),
    )
)

# Align the start with the fixes: gnss ≈ s Q C + t (Umeyama).
centers = np.stack([extrinsic.camera_center for extrinsic in scene.extrinsics])
source, target = centers - centers.mean(0), gnss - gnss.mean(0)
left, values, right = np.linalg.svd(target.T @ source)
signs = np.array([1.0, 1.0, np.sign(np.linalg.det(left @ right))])
rotation = (left * signs) @ right
scale = float(values @ signs) / float(np.sum(source**2))
scene = scene.transformed(
    rotation, scale, gnss.mean(0) - scale * rotation @ centers.mean(0)
)
points = scene.points

mask = ParameterMask.create(scene, fixed_intrinsic_parameters={0: unused})
result = adjuster.adjust(scene, observations, mask, priors)
print(result.termination_reason.is_converged)  # True
print(result.camera_center_residuals.root_mean_square)  # metric, per axis
covariance = adjuster.covariances(
    result.reconstruction, observations, mask, priors=result.priors
)  # result.priors hold the refined lever arms
```

Surveyed markers become control points: weighted by their accuracy, or check points that only report the accuracy of the result:

```python
from bundle_adjustment import ControlPointRole, ControlPoints

markers = ControlPoints(
    point_indices=np.array([3, 17, 28, 41]),
    measurements=PositionMeasurements.isotropic(points[[3, 17, 28, 41]], 0.01),
    roles=[ControlPointRole.CONTROL] * 3 + [ControlPointRole.CHECK],
)
result = adjuster.adjust(
    scene,
    observations,
    mask,
    Priors(camera_centers=priors.camera_centers, control_points=markers),
)
check_error = result.control_point_residuals.distances[3]
```

Check points are triangulated from the refined cameras afterwards; those that `CheckPointParameters` (views, triangulation angle, reprojection error) reject are NaN. Their whitened residuals use the measurement covariance alone; `covariances` predicts the covariance of each triangulated check point from its observations and the covariance of the cameras, so the residual can be tested against the sum of both:

```python
covariance = adjuster.covariances(
    result.reconstruction, observations, mask, priors=result.priors
)
total = covariance.points[41] + markers.measurements.covariances[3]
difference = result.control_point_residuals.differences[3]
mahalanobis = difference @ np.linalg.solve(total, difference)  # χ² with 3 degrees
```

Without a world frame, as in close-range work, scale bars fix the scale; with the pose of one image fixed, the gauge is then determined. Each free endpoint adds three unknowns to the reduced camera system, whose dense matrix grows as (6 · images + 3 · endpoints)²: tens of bars cost little, but for hundreds of bars choose `ITERATIVE_SCHUR`, whose memory stays linear:

```python
from bundle_adjustment import ScaleBars

bars = ScaleBars.uniform(
    np.array([[3, 17], [28, 41]]),
    np.linalg.norm(points[[3, 28]] - points[[17, 41]], axis=1),  # measured lengths
    0.001,
)
mask = ParameterMask.create(
    scene, fixed_poses=[0], fixed_intrinsic_parameters={0: unused}
)
result = adjuster.adjust(scene, observations, mask, Priors(scale_bars=bars))
print(result.gauge_dimension, result.scale_bar_residuals.differences)  # 0, (2, 1)
```

For large global problems, choose the iterative solver:

```python
from bundle_adjustment import LinearSolver, Preconditioner

adjuster = BundleAdjuster(
    linear_solver=LinearSolver.ITERATIVE_SCHUR,
    preconditioner=Preconditioner.SCHUR_JACOBI,
)
```

Poses are refined as a rotation increment in the camera frame and the camera center in the world, so `ReconstructionCovariance.camera_centers` gives the uncertainty of each camera position directly.
