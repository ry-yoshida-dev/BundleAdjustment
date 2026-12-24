from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntrinsicTie:
    """
    Camera model parameters of one intrinsic constrained to stay equal.

    Bundle adjustment refines tied parameters as one unknown: they share one column of
    the reduced camera system, whose Jacobian is the sum of their Jacobian columns, so
    every step moves them by the same amount and they stay exactly equal. The shared
    focal length ``fx = fy`` of COLMAP's ``SIMPLE_*`` camera models is the tie of
    ``fx`` and ``fy``; ``ParameterMask.create`` accepts ties by parameter name.

    Parameters
    ----------
    intrinsic : int
        Index of the intrinsic in the reconstruction.
    parameters : tuple[int, ...]
        Indices of the tied parameters in the order of
        ``CameraModel.parameter_names()``, at least two and distinct; stored sorted.

    Raises
    ------
    ValueError
        If an index is negative, or the parameters are fewer than two or repeat.
    """

    intrinsic: int
    parameters: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate the indices and store the parameters sorted."""
        if self.intrinsic < 0:
            raise ValueError(
                f"Invalid tie: the intrinsic index must be non-negative, got {self.intrinsic}."
            )
        parameters = tuple(sorted(int(index) for index in self.parameters))
        if len(parameters) < 2 or len(set(parameters)) != len(parameters):
            raise ValueError(
                f"Invalid tie: needs at least two distinct parameters, got {self.parameters}."
            )
        if parameters[0] < 0:
            raise ValueError(
                f"Invalid tie: parameter indices must be non-negative, got {self.parameters}."
            )
        object.__setattr__(self, "parameters", parameters)
