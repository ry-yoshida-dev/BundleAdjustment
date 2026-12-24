# bundle_adjustment

## Overview

Bundle adjustment of cameras of any camera model: the scene, its observations, which parameters are free, the solver, and the covariances of the result.

## Components

| Component | Description |
|---|---|
| [reconstruction.py](reconstruction.py) | `Reconstruction`: shared intrinsics, per-image poses, and points |
| [observations.py](observations.py) | `Observations`: observed pixels of points in images, with pixel covariances |
| [parameter_mask.py](parameter_mask.py) | `ParameterMask`: free and fixed parameters, and fixing of the gauge |
| [bundle_adjuster.py](bundle_adjuster.py) | `BundleAdjuster`: Levenberg-Marquardt refinement and covariance propagation |
| [adjustment_result.py](adjustment_result.py) | `AdjustmentResult`: refined scene, costs, termination, and residuals |
| [termination_reason.py](termination_reason.py) | `TerminationReason`: why the solver stopped |
| [reconstruction_covariance.py](reconstruction_covariance.py) | `ReconstructionCovariance`: covariances of poses, camera centers, intrinsics, and points |
| [robust_loss.py](robust_loss.py) | `RobustLoss`: function of the squared whitened error and its weight |
| [robust_losses/](robust_losses/README.md) | Trivial, Huber, soft L1, and Cauchy losses |
| [solver/](solver/README.md) | Linearization and normal equations with the points eliminated |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
