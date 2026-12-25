from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray
from rotation import SingleRotation

from ..control_points import ControlPoints
from ..observations import Observations
from ..parameter_mask import ParameterMask
from ..reconstruction import Reconstruction


@dataclass(frozen=True, eq=False)
class ConstrainedScene[S: SingleRotation]:
    """
    The scene, mask, and observations that an adjustment uses after applying the control point roles.

    Fixed control points are moved to their measured positions and fixed.
    Weighted control points on free points that no image observes are moved to
    their measured positions too, the only information about them, and stay
    free; no observation refines them. The observations of check points are
    excluded, so check points influence
    nothing: free and unobserved, they are not refined and do not fix the gauge,
    as fixing them would.

    Parameters
    ----------
    reconstruction : Reconstruction
        Scene with the fixed control points, and the weighted ones on free
        unobserved points, at their measured positions.
    mask : ParameterMask
        Mask with the fixed control points fixed.
    is_excluded : BoolArray
        Whether each observation sees a check point, with shape (O,).
    """

    reconstruction: Reconstruction[S]
    mask: ParameterMask
    is_excluded: BoolArray

    @classmethod
    def create(
        cls,
        reconstruction: Reconstruction[S],
        observations: Observations,
        mask: ParameterMask,
        control_points: ControlPoints | None,
    ) -> ConstrainedScene[S]:
        """
        Apply the roles of ``control_points``; ``None`` keeps everything.

        Parameters
        ----------
        reconstruction : Reconstruction
            Scene to adjust.
        observations : Observations
            All observations.
        mask : ParameterMask
            Free parameters requested.
        control_points : ControlPoints or None
            Control points and their roles.
        """
        if control_points is None:
            return cls(
                reconstruction=reconstruction,
                mask=mask,
                is_excluded=np.zeros(observations.count, dtype=np.bool_),
            )
        indices = control_points.point_indices
        is_fixed = control_points.is_fixed
        check_points = indices[control_points.is_excluded]
        view_counts = np.bincount(
            observations.point_indices, minlength=reconstruction.point_count
        )
        is_unobserved = np.equal(view_counts[indices], 0)
        is_placed = is_fixed | (
            control_points.is_weighted & is_unobserved & mask.points[indices]
        )
        points = np.array(reconstruction.points)
        points[indices[is_placed]] = control_points.measurements.positions[is_placed]
        free_points = np.array(mask.points)
        free_points[indices[is_fixed]] = False
        return cls(
            reconstruction=Reconstruction(
                intrinsics=reconstruction.intrinsics,
                extrinsics=reconstruction.extrinsics,
                intrinsic_indices=reconstruction.intrinsic_indices,
                points=points,
            ),
            mask=ParameterMask(
                rotations=mask.rotations,
                centers=mask.centers,
                intrinsics=mask.intrinsics,
                points=free_points,
                intrinsic_ties=mask.intrinsic_ties,
            ),
            is_excluded=np.isin(observations.point_indices, check_points),
        )
