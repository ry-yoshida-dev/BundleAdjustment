# bundle_adjustment

## Overview

Bundle adjustment of cameras of any camera model: the scene, its observations and priors, which parameters are free, the solver, and the covariances of the result.

## Components

| Component | Description |
|---|---|
| [reconstruction.py](reconstruction.py) | `Reconstruction`: shared intrinsics, per-image poses, and points, moved by a similarity with `transformed` |
| [observations.py](observations.py) | `Observations`: observed pixels of points in images, with pixel covariances |
| [covariance_matrices.py](covariance_matrices.py) | `CovarianceMatrices`: validation and whitening of measurement covariances |
| [priors.py](priors.py) | `Priors`: external measurements that the adjustment fits besides the pixels |
| [camera_center_priors.py](camera_center_priors.py) | `CameraCenterPriors`: measured camera centers with a fixed or estimated lever arm per sensor and a bias per flight |
| [control_points.py](control_points.py) | `ControlPoints`: points with measured positions and their roles |
| [camera_orientation_priors.py](camera_orientation_priors.py) | `CameraOrientationPriors`: measured camera orientations, such as IMU attitudes, with covariances and a robust loss |
| [scale_bars.py](scale_bars.py) | `ScaleBars`: measured distances between pairs of points, with standard deviations and a robust loss |
| [orientation_frame.py](orientation_frame.py) | `OrientationFrame`: camera or world frame of the orientation errors and covariances |
| [control_point_role.py](control_point_role.py) | `ControlPointRole`: weighted, fixed, or check point |
| [check_point_parameters.py](check_point_parameters.py) | `CheckPointParameters`: view count, triangulation angle, and reprojection error a triangulated check point must meet |
| [position_measurements.py](position_measurements.py) | `PositionMeasurements`: measured world positions with their covariances |
| [prior_residuals.py](prior_residuals.py) | `PriorResiduals`: metric and whitened residuals of position priors |
| [parameter_mask.py](parameter_mask.py) | `ParameterMask`: free, fixed, and tied parameters, and fixing of the gauge |
| [intrinsic_tie.py](intrinsic_tie.py) | `IntrinsicTie`: camera model parameters of one intrinsic refined as one unknown |
| [bundle_adjuster.py](bundle_adjuster.py) | `BundleAdjuster`: Levenberg-Marquardt refinement and covariance propagation |
| [linear_solver.py](linear_solver.py) | `LinearSolver`: dense or iterative solution of the reduced camera system |
| [preconditioner.py](preconditioner.py) | `Preconditioner`: block-diagonal preconditioners of the iterative solver |
| [invalid_observation_policy.py](invalid_observation_policy.py) | `InvalidObservationPolicy`: deactivation of observations that a step makes invalid |
| [adjustment_result.py](adjustment_result.py) | `AdjustmentResult`: refined scene, the priors with the refined lever arms and biases, costs, termination, gauge freedom, and residuals of observations and priors |
| [termination_reason.py](termination_reason.py) | `TerminationReason`: why the solver stopped |
| [reconstruction_covariance.py](reconstruction_covariance.py) | `ReconstructionCovariance`: covariances of poses, camera centers, intrinsics, points, lever arms, and biases, and the cross-covariances of lever arms and biases with the poses |
| [robust_loss.py](robust_loss.py) | `RobustLoss`: function of the squared whitened error and its derivatives |
| [robust_losses/](robust_losses/README.md) | Trivial, Huber, soft L1, and Cauchy losses |
| [solver/](solver/README.md) | Sparsity analysis, linearization, point elimination, linear solvers, and covariance estimation |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
