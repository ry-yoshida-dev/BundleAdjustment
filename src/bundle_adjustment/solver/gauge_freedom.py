from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray

from .batched import last_axis_length
from .bundle_state import BundleState
from .camera_prior_terms import CameraPriorTerms
from .parameter_layout import POSE_PARAMETER_COUNT, ParameterLayout
from .point_prior_terms import PointPriorTerms
from .problem_structure import ProblemStructure

_SIMILARITY_DIMENSION = 7
_RANK_TOLERANCE = 1e-10


@dataclass(frozen=True)
class GaugeFreedom:
    """
    Similarity transformations of the scene that the fixed parameters and the priors leave free.

    Projections do not change under ``X ↦ s Q X + t`` applied to points and camera
    centers with ``R ↦ R Qᵀ``. Its infinitesimal generators move the rotation
    increment of each image by ``−R ω``, each camera center and point by
    ``ω × X + τ + σ X``, and no intrinsic and no lever arm. The combinations that
    move no fixed parameter and change no prior residual remain free and span the
    null space of the normal matrix that the gauge causes: seven dimensions when
    nothing constrains the scene, none when the gauge is fixed or the priors
    determine it, such as three camera center priors not on one line. Fixed points
    constrain the gauge only through active observations, so unobserved ones are
    left out. Every constraint is one row of a matrix with seven columns, whose
    thin singular value decomposition costs time linear in the number of rows and
    memory independent of it.

    Parameters
    ----------
    camera_basis : FloatArray
        Camera part of each free direction in the reduced camera system, with
        shape (system size, d).
    point_basis : FloatArray
        Part of each free direction at each eliminated point, (P_e, 3, d).
    """

    camera_basis: FloatArray
    point_basis: FloatArray

    @classmethod
    def create(
        cls,
        state: BundleState,
        layout: ParameterLayout,
        structure: ProblemStructure,
        camera_priors: CameraPriorTerms,
        point_priors: PointPriorTerms,
    ) -> GaugeFreedom:
        """
        Find the free similarity directions.

        Parameters
        ----------
        state : BundleState
            Parameters the directions are tangent at.
        layout : ParameterLayout
            Free and fixed parameters.
        structure : ProblemStructure
            Eliminated points and observed fixed points.
        camera_priors : CameraPriorTerms
            Camera center priors, whose residuals the free directions keep.
        point_priors : PointPriorTerms
            Weighted control points, whose residuals the free directions keep
            where their points are eliminated.
        """
        points = structure.points
        pose_generators = cls._pose_generators(state)
        point_generators = cls._point_generators(state.points)
        camera_prior_motions = (
            camera_priors.pose_jacobians(state)
            @ pose_generators[camera_priors.image_indices]
        )
        fixed = np.concatenate(
            [
                pose_generators[~layout.pose_free],
                point_generators[structure.fixed_points].reshape(
                    -1, _SIMILARITY_DIMENSION
                ),
                camera_prior_motions.reshape(-1, _SIMILARITY_DIMENSION),
                point_generators[
                    np.intersect1d(point_priors.point_indices, points)
                ].reshape(-1, _SIMILARITY_DIMENSION),
            ]
        )
        norms = np.sqrt(
            np.sum(pose_generators**2, axis=(0, 1))
            + np.sum(point_generators**2, axis=(0, 1))
        )
        norms = np.where(norms > 0.0, norms, 1.0)
        null_space = np.eye(_SIMILARITY_DIMENSION)
        if len(fixed) > 0:
            # Zero rows complete the right singular vectors when there are fewer
            # than seven constraints, without changing the null space.
            padding = np.zeros(
                (max(_SIMILARITY_DIMENSION - len(fixed), 0), _SIMILARITY_DIMENSION)
            )
            _, values, vectors = np.linalg.svd(
                np.concatenate([fixed / norms, padding]), full_matrices=False
            )
            largest = float(np.linalg.norm(values, ord=np.inf))
            rank = int(np.count_nonzero(values > _RANK_TOLERANCE * largest))
            null_space = vectors[rank:].T
        null_space = null_space / norms[:, np.newaxis]
        dimension = last_axis_length(null_space)
        camera_basis = np.zeros((layout.system_size, dimension))
        pose_basis = (pose_generators @ null_space) * layout.pose_free[:, :, np.newaxis]
        camera_basis[: layout.pose_size] = pose_basis[layout.posed_images].reshape(
            layout.pose_size, dimension
        )
        return cls(
            camera_basis=camera_basis,
            point_basis=point_generators[points] @ null_space,
        )

    @property
    def dimension(self) -> int:
        """Return the number d of free directions."""
        return last_axis_length(self.camera_basis)

    @staticmethod
    def _pose_generators(state: BundleState) -> FloatArray:
        """Return the generators' motion of each pose, with shape (N, 6, 7)."""
        count = len(state.rotations)
        generators = np.zeros((count, POSE_PARAMETER_COUNT, _SIMILARITY_DIMENSION))
        generators[:, :3, :3] = -state.rotations
        generators[:, 3:, :] = GaugeFreedom._point_generators(state.centers)
        return generators

    @staticmethod
    def _point_generators(positions: FloatArray) -> FloatArray:
        """Return the generators' motion of world positions, with shape (M, 3, 7)."""
        count = len(positions)
        generators = np.zeros((count, 3, _SIMILARITY_DIMENSION))
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        # ω × X for ω = e_0, e_1, e_2.
        generators[:, 1, 0] = -z
        generators[:, 2, 0] = y
        generators[:, 0, 1] = z
        generators[:, 2, 1] = -x
        generators[:, 0, 2] = -y
        generators[:, 1, 2] = x
        generators[:, :, 3:6] = np.eye(3)
        generators[:, :, 6] = positions
        return generators
