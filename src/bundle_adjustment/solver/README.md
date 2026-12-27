# solver

## Overview

Internals of `BundleAdjuster`: the sparsity of the problem analysed once per adjustment, the robustly corrected linearization of observations and priors, the block-form normal equations, the elimination of the points, the solvers of the reduced camera system, and the covariance estimation.

## Components

| Component | Description |
|---|---|
| [parameter_layout.py](parameter_layout.py) | `ParameterLayout`: pose, intrinsic, and auxiliary (lever arm, bias, and system point) blocks of the reduced camera system |
| [intrinsic_parameterization.py](intrinsic_parameterization.py) | `IntrinsicParameterization`: columns of one intrinsic's block, with tied parameters summed into one |
| [problem_structure.py](problem_structure.py) | `ProblemStructure`: rows sorted by eliminated point, block groups, and block pairs, found once |
| [block_group.py](block_group.py) | `BlockGroup`: blocks of one width, the observations that touch them, and their items |
| [block_pair.py](block_pair.py) | `BlockPair`: nonzero blocks between two groups in U and in the Schur complement |
| [keyed_sum.py](keyed_sum.py) | `KeyedSum`: precomputed sums of rows by key as sparse products |
| [pair_product_sum.py](pair_product_sum.py) | `PairProductSum`: chunked sums of products over pairs of rows, by key |
| [problem_context.py](problem_context.py) | `ProblemContext`: observations, priors, blocks, and settings fixed during an adjustment |
| [bundle_state.py](bundle_state.py) | `BundleState`: rotations, camera centers and points relative to a world origin, camera models, and lever arms as arrays, with evaluation and steps |
| [observation_evaluation.py](observation_evaluation.py) | `ObservationEvaluation`: projections and robust costs reused by the linearization |
| [robust_correction.py](robust_correction.py) | `RobustCorrection`: the corrector of Ceres for whitened residuals of any dimension |
| [linearization.py](linearization.py) | `Linearization`: whitened, robustly corrected Jacobians and residuals of the observations |
| [camera_prior_terms.py](camera_prior_terms.py) | `CameraPriorTerms`: camera center priors evaluated and linearized under the pose update |
| [prior_row_equations.py](prior_row_equations.py) | `PriorRowEquations`: pose, auxiliary, and coupling blocks that prior rows of any dimension add to the reduced system |
| [point_prior_terms.py](point_prior_terms.py) | `PointPriorTerms`: weighted control points evaluated and linearized |
| [point_prior_equations.py](point_prior_equations.py) | `PointPriorEquations`: point blocks and gradients that the weighted control points add before elimination |
| [constrained_scene.py](constrained_scene.py) | `ConstrainedScene`: scene, mask, and excluded observations after applying the control point roles |
| [orientation_prior_terms.py](orientation_prior_terms.py) | `OrientationPriorTerms`: camera orientation priors evaluated and linearized with the inverse left Jacobian of SO(3) |
| [scale_bar_terms.py](scale_bar_terms.py) | `ScaleBarTerms`: scale bars evaluated and linearized on the system points of their endpoints |
| [observation_world_rays.py](observation_world_rays.py) | `ObservationWorldRays`: world rays of observed pixels, their linear triangulation, and triangulation angles |
| [residual_evaluation.py](residual_evaluation.py) | `ResidualEvaluation`: whitened residuals and robust costs of priors of any dimension |
| [prior_evaluation.py](prior_evaluation.py) | `PriorEvaluation`: evaluation of all priors at one state |
| [active_problem.py](active_problem.py) | `ActiveProblem`: active observations with their structure and normal equations |
| [normal_equations.py](normal_equations.py) | `NormalEquations`: camera blocks, point blocks, couplings, gradients, and the linear model |
| [reduced_camera_system.py](reduced_camera_system.py) | `ReducedCameraSystem`: the damped Schur complement, formed, applied, or as diagonal blocks |
| [schur_solver.py](schur_solver.py) | `SchurSolver`: solver of the reduced camera system |
| [schur_solvers/](schur_solvers/README.md) | Dense Cholesky and preconditioned conjugate gradient solvers |
| [block_diagonal_preconditioner.py](block_diagonal_preconditioner.py) | `BlockDiagonalPreconditioner`: inverted diagonal blocks of the reduced system or of U |
| [gauge_freedom.py](gauge_freedom.py) | `GaugeFreedom`: similarity directions that the fixed parameters and the priors leave free |
| [covariance_blocks.py](covariance_blocks.py) | `CovarianceBlocks`: scaled, gauge-aware inversion of the normal matrix |
| [check_point_covariance.py](check_point_covariance.py) | `CheckPointCovariance`: predicted covariances of check points from their observations and the camera covariance |
| [batched.py](batched.py) | Typed products over stacks of small matrices |
