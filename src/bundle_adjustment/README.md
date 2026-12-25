# bundle_adjustment

## Overview

Bundle adjustment of cameras of any camera model: the scene, its observations, which parameters are free, the solver, and the covariances of the result.

## Components

| Component | Description |
|---|---|
| [reconstruction.py](reconstruction.py) | `Reconstruction`: shared intrinsics, per-image poses, and points |
| [observations.py](observations.py) | `Observations`: observed pixels of points in images, with pixel covariances |
| [covariance_matrices.py](covariance_matrices.py) | `CovarianceMatrices`: validation and whitening of measurement covariances |
| [parameter_mask.py](parameter_mask.py) | `ParameterMask`: free, fixed, and tied parameters, and fixing of the gauge |
| [intrinsic_tie.py](intrinsic_tie.py) | `IntrinsicTie`: camera model parameters of one intrinsic refined as one unknown |
| [bundle_adjuster.py](bundle_adjuster.py) | `BundleAdjuster`: Levenberg-Marquardt refinement and covariance propagation |
| [linear_solver.py](linear_solver.py) | `LinearSolver`: dense or iterative solution of the reduced camera system |
| [preconditioner.py](preconditioner.py) | `Preconditioner`: block-diagonal preconditioners of the iterative solver |
| [invalid_observation_policy.py](invalid_observation_policy.py) | `InvalidObservationPolicy`: deactivation of observations that a step makes invalid |
| [adjustment_result.py](adjustment_result.py) | `AdjustmentResult`: refined scene, costs, termination, and residuals |
| [termination_reason.py](termination_reason.py) | `TerminationReason`: why the solver stopped |
| [reconstruction_covariance.py](reconstruction_covariance.py) | `ReconstructionCovariance`: covariances of poses, camera centers, intrinsics, and points |
| [robust_loss.py](robust_loss.py) | `RobustLoss`: function of the squared whitened error and its derivatives |
| [robust_losses/](robust_losses/README.md) | Trivial, Huber, soft L1, and Cauchy losses |
| [solver/](solver/README.md) | Sparsity analysis, linearization, point elimination, linear solvers, and covariance estimation |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
