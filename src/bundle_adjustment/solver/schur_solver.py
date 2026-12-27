from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import FloatArray

from .reduced_camera_system import ReducedCameraSystem


class SchurSolver(ABC):
    """Solver of the reduced camera system ``S Δc = r`` left by eliminating the points."""

    @abstractmethod
    def solve(self, system: ReducedCameraSystem) -> FloatArray | None:
        """
        Return the camera step Δc, or None if S is not positive definite.

        Parameters
        ----------
        system : ReducedCameraSystem
            Damped system with the points eliminated.
        """
