# robust_losses

## Overview

Implementations of `RobustLoss`. Every loss behaves as least squares near zero; the scaled ones reduce the weights of errors beyond their scale c, in standard deviations.

## Components

| Component | Description |
|---|---|
| [trivial_loss.py](trivial_loss.py) | `TrivialLoss`: least squares |
| [scaled_loss.py](scaled_loss.py) | `ScaledLoss`: base of the losses with a scale |
| [huber_loss.py](huber_loss.py) | `HuberLoss`: linear growth beyond the scale |
| [soft_l1_loss.py](soft_l1_loss.py) | `SoftL1Loss`: smooth version of the Huber loss |
| [cauchy_loss.py](cauchy_loss.py) | `CauchyLoss`: logarithmic growth beyond the scale |
