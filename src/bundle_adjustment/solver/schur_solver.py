from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import FloatArray

from .point_elimination import PointElimination


class SchurSolver(ABC):
    """Solver of the reduced camera system ``S Δc = r`` left by eliminating the points."""

    @abstractmethod
    def solve(self, elimination: PointElimination) -> FloatArray | None:
        """
        Return the camera step Δc, or None if S is not positive definite.

        Parameters
        ----------
        elimination : PointElimination
            Damped system with the points eliminated.
        """
