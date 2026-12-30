# tests

## Overview

Pytest suite for the `bundle_adjustment` package. Scenes have pinhole and radial-tangential cameras viewing a cube of points from varied elevations and rolls, or a nadir block over terrain; dense references scatter each observation's Jacobian into one matrix to check every blockwise product.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Synthetic scenes with exact observations, disturbed and similarity-moved starting scenes, and antenna positions |
| [dense_reference.py](dense_reference.py) | Dense Jacobian, normal matrix, Schur complement, and cost of an active problem with priors |
| [test_bundle_adjuster.py](test_bundle_adjuster.py) | Recovery of the truth, fixed parameters, representations, termination, noise, linear solvers, derivative methods, robust losses, invalid observations, starts and steps without any valid observation, and settings |
| [test_normal_equations.py](test_normal_equations.py) | Reduced system, implicit products, diagonal blocks, back-substitution, linear model, corrector, and chunking against dense references |
| [test_schur_solvers.py](test_schur_solvers.py) | Dense and iterative solutions of the reduced system |
| [test_covariances.py](test_covariances.py) | Covariances against the dense inverse and pseudo-inverse and Monte Carlo, gauge, fixed entries, variance factor, undetermined parameters, priors, lever arms that compensate a similarity, and the antenna covariance from poses, lever arm, and their cross-covariance against Monte Carlo |
| [test_control_points.py](test_control_points.py) | Control points: gradients, elimination, and linear model against dense references, gauge from control points, fixed, check, and unobserved check points, unobserved weighted control points and those seen only invalidly at the start, check point triangulation after a large move and its screening, predicted check point covariances against the dense formula and Monte Carlo with χ² residuals, robust losses, solver agreement, covariances, variance factor, and validation |
| [aerial_scene.py](aerial_scene.py) | Nadir flight over terrain with barrel distortion, markers, and the closed-form similarity of Umeyama |
| [test_orientation_priors.py](test_orientation_priors.py) | Camera orientation priors in both frames: gradients and Jacobians against finite differences at large errors, reduced system and linear model against dense references, gauge, recovery, robust loss, covariances against Monte Carlo, and validation |
| [test_scale_bars.py](test_scale_bars.py) | Scale bars: system points, gradients and Jacobians against finite differences, reduced system and linear model against dense references with a control point on an endpoint, gauge from bars alone, recovery, solver agreement, robust loss, endpoint covariances against the dense inverse and Monte Carlo, unobserved endpoints left undetermined, and validation |
| [test_world_origin.py](test_world_origin.py) | Adjustments in projected coordinates with UTM-sized offsets, with and without priors, converging like local ones, also with a null fix, and starts 100 km from the priors: reported as failed unaligned, converging once aligned by a similarity |
| [test_doming.py](test_doming.py) | Doming of a block adjusted without its distortion: left by a similarity, removed by control points, camera centers, or both |
| [test_gauge_freedom.py](test_gauge_freedom.py) | Gauge freedom left by fixed parameters, camera center priors, and control points of each role, including points on one line and unobserved fixed points and images, its independence of the unit of the world and of points far away, and its memory with many constraints |
| [test_camera_center_priors.py](test_camera_center_priors.py) | Camera center priors: gradients and Jacobians against finite differences, reduced system and linear model against dense references, recovery without a gauge, lever arms, robust losses, solver agreement, residuals, degenerate inputs, lever arm observability, lever arms per sensor, flight biases and their observability, and validation |
| [test_panoramas.py](test_panoramas.py) | Equirectangular images: errors across the image seam, their gradient against finite differences, and an adjustment with pixels on both sides |
| [test_parameter_layout.py](test_parameter_layout.py) | Pose and intrinsic blocks, pinned entries, and the order of free parameters |
| [test_keyed_sums.py](test_keyed_sums.py) | Precomputed sums by key and chunked sums of pair products |
| [test_intrinsic_ties.py](test_intrinsic_ties.py) | Tied intrinsic parameters against the untied problem with columns summed: Jacobians, adjustment, stationarity, covariances, variance factor, and validation |
| [test_parameter_mask.py](test_parameter_mask.py) | Masks by name and index, gauge fixing, and validation |
| [test_robust_losses.py](test_robust_losses.py) | First and second derivatives, behavior near zero, validation, and the corrector of Ceres in two and three dimensions |
| [test_reconstruction.py](test_reconstruction.py) | Reconstructions and observations: counts, whitening, similarity transforms that keep every pixel, and validation |
