from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray
from rotation import SingleRotation

from ..control_points import ControlPoints
from ..observations import Observations
from ..parameter_mask import ParameterMask
from ..reconstruction import Reconstruction
from .bundle_state import BundleState


@dataclass(frozen=True, eq=False)
class ConstrainedScene[S: SingleRotation]:
    """
    The scene, mask, and observations that an adjustment uses after applying the control point roles.

    Fixed control points are moved to their measured positions and fixed.
    Weighted control points on free points without an observation that
    projects validly, apart from those of check points, can be moved to their
    measured positions too, the only information about them, and stay free;
    observations that then project validly refine them. Placing them is what
    an adjustment does; covariances linearize at the given positions. The observations of check points are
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
        is_placing_unobserved: bool = True,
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
        is_placing_unobserved : bool, default True
            Whether to move weighted control points on free points without a
            valid observation to their measured positions.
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
        is_excluded = np.isin(observations.point_indices, check_points)
        is_placed = np.array(is_fixed)
        if is_placing_unobserved:
            centers = np.stack(
                [extrinsic.camera_center for extrinsic in reconstruction.extrinsics]
            )
            _, is_valid = BundleState.from_reconstruction(
                reconstruction, origin=np.mean(centers, axis=0)
            ).project(observations)
            view_counts = np.bincount(
                observations.point_indices[is_valid & ~is_excluded],
                minlength=reconstruction.point_count,
            )
            is_placed |= (
                control_points.is_weighted
                & np.equal(view_counts[indices], 0)
                & mask.points[indices]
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
            is_excluded=is_excluded,
        )
