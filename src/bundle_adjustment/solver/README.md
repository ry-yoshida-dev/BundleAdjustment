# solver

## Overview

Internals of `BundleAdjuster`: the sparsity of the problem analysed once per adjustment, the robustly corrected linearization, the block-form normal equations, the elimination of the points, the solvers of the reduced camera system, and the covariance estimation.

## Components

| Component | Description |
|---|---|
| [parameter_layout.py](parameter_layout.py) | `ParameterLayout`: pose and intrinsic blocks of the reduced camera system |
| [intrinsic_parameterization.py](intrinsic_parameterization.py) | `IntrinsicParameterization`: columns of one intrinsic's block, with tied parameters summed into one |
| [problem_structure.py](problem_structure.py) | `ProblemStructure`: rows sorted by point, block groups, and block pairs, found once |
| [block_group.py](block_group.py) | `BlockGroup`: blocks of one width, the observations that touch them, and their items |
| [block_pair.py](block_pair.py) | `BlockPair`: nonzero blocks between two groups in U and in the Schur complement |
| [keyed_sum.py](keyed_sum.py) | `KeyedSum`: precomputed sums of rows by key as sparse products |
| [pair_product_sum.py](pair_product_sum.py) | `PairProductSum`: chunked sums of products over pairs of rows, by key |
| [problem_context.py](problem_context.py) | `ProblemContext`: observations, blocks, and settings fixed during an adjustment |
| [bundle_state.py](bundle_state.py) | `BundleState`: rotations, camera centers, camera models, and points as arrays, with evaluation and steps |
| [observation_evaluation.py](observation_evaluation.py) | `ObservationEvaluation`: projections and robust costs reused by the linearization |
| [robust_correction.py](robust_correction.py) | `RobustCorrection`: the corrector of Ceres for whitened residuals of any dimension |
| [linearization.py](linearization.py) | `Linearization`: whitened, robustly corrected Jacobians and residuals of the observations |
| [active_problem.py](active_problem.py) | `ActiveProblem`: active observations with their structure and normal equations |
| [normal_equations.py](normal_equations.py) | `NormalEquations`: camera blocks, point blocks, couplings, gradients, and the linear model |
| [point_elimination.py](point_elimination.py) | `PointElimination`: the damped Schur complement, formed, applied, or as diagonal blocks |
| [schur_solver.py](schur_solver.py) | `SchurSolver`: solver of the reduced camera system |
| [schur_solvers/](schur_solvers/README.md) | Dense Cholesky and preconditioned conjugate gradient solvers |
| [block_diagonal_preconditioner.py](block_diagonal_preconditioner.py) | `BlockDiagonalPreconditioner`: inverted diagonal blocks of the reduced system or of U |
| [gauge_freedom.py](gauge_freedom.py) | `GaugeFreedom`: similarity directions that the fixed parameters leave free |
| [covariance_estimation.py](covariance_estimation.py) | `CovarianceEstimation`: scaled, gauge-aware inversion of the normal matrix |
| [batched.py](batched.py) | Typed products over stacks of small matrices |
