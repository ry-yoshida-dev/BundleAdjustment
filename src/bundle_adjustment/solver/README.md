# solver

## Overview

Internals of `BundleAdjuster`: the parameters as arrays, their linearization, and the normal equations solved with the points eliminated.

## Components

| Component | Description |
|---|---|
| [parameter_layout.py](parameter_layout.py) | `ParameterLayout`: columns of the free camera parameters |
| [bundle_state.py](bundle_state.py) | `BundleState`: rotations, camera centers, camera models, and points as arrays, with projection, cost, and steps |
| [linearization.py](linearization.py) | `Linearization`: whitened, robustly weighted Jacobians and residuals |
| [normal_equations.py](normal_equations.py) | `NormalEquations`: Schur complement, damped steps, and covariances |
| [batched.py](batched.py) | Typed products and sums over stacks of small matrices |
