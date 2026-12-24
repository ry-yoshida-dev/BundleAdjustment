# tests

## Overview

Pytest suite for the `bundle_adjustment` package. Scenes have a pinhole and a radial-tangential camera viewing a cube of points from varied elevations and rolls.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Synthetic scenes with exact observations, and disturbed starting scenes |
| [test_bundle_adjuster.py](test_bundle_adjuster.py) | Recovery of the truth, fixed parameters, representations, termination, robust losses, invalid observations, and settings |
| [test_covariances.py](test_covariances.py) | Covariances against the dense inverse and Monte Carlo, fixed entries, variance factor, free gauge, and undetermined points |
| [test_parameter_mask.py](test_parameter_mask.py) | Masks by name and index, gauge fixing, and validation |
| [test_robust_losses.py](test_robust_losses.py) | Weights as derivatives, behavior near zero, and validation |
| [test_reconstruction.py](test_reconstruction.py) | Reconstructions and observations: counts, whitening, and validation |
