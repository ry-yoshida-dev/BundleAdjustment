# schur_solvers

## Overview

Implementations of `SchurSolver`, one per `LinearSolver`.

## Components

| Component | Description |
|---|---|
| [dense.py](dense.py) | `DenseSchurSolver`: dense reduced system, one in-place Cholesky factorization |
| [iterative.py](iterative.py) | `IterativeSchurSolver`: preconditioned conjugate gradients on the implicit reduced system |
