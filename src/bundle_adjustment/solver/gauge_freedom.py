from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .batched import integers, last_axis_length
from .bundle_state import BundleState
from .parameter_layout import (
    AUXILIARY_BLOCK_WIDTH,
    POSE_PARAMETER_COUNT,
    SIMILARITY_DIMENSION,
    ParameterLayout,
)
from .problem_context import ProblemContext
from .problem_structure import ProblemStructure

# Relative rounding of the priors of one image, a few well-scaled rows.
_FOLLOWER_TOLERANCE = 1e-12


@dataclass(frozen=True)
class GaugeFreedom:
    """
    Similarity transformations of the scene that the fixed parameters and the priors leave free.

    Projections do not change under ``X ↦ s Q X + t`` applied to points and camera
    centers with ``R ↦ R Qᵀ``. Its infinitesimal generators move the rotation
    increment of each image by ``−R ω``, each camera center and point by
    ``ω × X + τ + σ X``, and no intrinsic. Priors may compensate a similarity
    by auxiliary parameters, such as the forward lever arm compensating the
    scale when all optical axes meet, so the auxiliary parameters join the seven
    generators as unknown columns; system points are points and move with the
    generators. Scale bars constrain only the scale. The combinations that move no fixed parameter
    and change no prior residual remain free and span the null space of the
    normal matrix that the gauge causes: seven dimensions when nothing constrains
    the scene, none when the gauge is fixed or the priors determine it, such as
    three camera center priors not on one line with fixed lever arms. Lengths
    count in units of the extent of the scene, so that the unit of the world
    does not matter. With
    the columns scaled to unit norm, singular values of the constraints below
    a rank tolerance, such as 1e-6, times the largest count as free: a
    converged scene satisfies a
    degeneracy, such as optical axes that meet, only to the accuracy of the
    adjustment. Fixed points
    constrain the gauge only through active observations, so unobserved ones are
    left out, and so are fixed poses of images without active observations: such an
    image does not hold the scene, so the scene moves without it. The priors of
    such an image still tie the auxiliary parameters as far as its free pose cannot
    follow them. Every constraint is one row of a matrix with seven columns and
    three per auxiliary block, whose thin singular value decomposition costs time
    linear in the number of rows and memory independent of it.

    Parameters
    ----------
    camera_basis : FloatArray
        Camera part of each free direction in the reduced camera system, with
        shape (system size, d).
    point_basis : FloatArray
        Part of each free direction at each eliminated point, (P_e, 3, d).
    is_auxiliary_determined : BoolArray
        Whether no free direction moves each auxiliary block that is not a
        system point, with shape (A_p,).
    """

    camera_basis: FloatArray
    point_basis: FloatArray
    is_auxiliary_determined: BoolArray

    @classmethod
    def create(
        cls,
        state: BundleState,
        layout: ParameterLayout,
        structure: ProblemStructure,
        context: ProblemContext,
        rank_tolerance: float,
        determined_tolerance: float,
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
        context : ProblemContext
            Priors, whose residuals the free directions keep: weighted control
            points where their points are eliminated or system points, the
            priors on camera parameters, and the scale bars.
        rank_tolerance : float
            Singular value of the scaled constraints, relative to the largest,
            below which a direction counts as free.
        determined_tolerance : float
            Largest entry of a unit free direction at an auxiliary block below
            which the block counts as determined.
        """
        points = structure.points
        is_detached = cls._is_detached(layout, structure)
        observed_points = np.concatenate(
            [points, structure.fixed_points, layout.system_points]
        )
        extent = cls._extent(state.centers[~is_detached], state.points[observed_points])
        state = replace(
            state,
            centers=state.centers / extent,
            points=state.points / extent,
            lever_arms=state.lever_arms / extent,
        )
        pose_generators = cls._pose_generators(state)
        pose_generators[is_detached] = 0.0
        point_generators = cls._point_generators(state.points)
        auxiliary_count = layout.parameter_auxiliary_count
        width = layout.gauge_width
        similarity_rows = np.concatenate(
            [
                pose_generators[~layout.pose_free],
                point_generators[structure.fixed_points].reshape(
                    -1, SIMILARITY_DIMENSION
                ),
                point_generators[
                    np.intersect1d(
                        context.point_priors.point_indices,
                        np.union1d(points, layout.system_points),
                    )
                ].reshape(-1, SIMILARITY_DIMENSION),
            ]
        )
        center_rows = context.camera_priors.gauge_rows(state, pose_generators, layout)
        auxiliary_norms = np.linalg.norm(center_rows[:, SIMILARITY_DIMENSION:], axis=0)
        is_center_kept = np.repeat(~is_detached[context.camera_priors.image_indices], 3)
        followers, detached_rows = cls._followers(
            state, layout, context, np.flatnonzero(is_detached), center_rows
        )
        fixed = np.concatenate(
            [
                layout.gauge_rows(similarity_rows),
                center_rows[is_center_kept],
                detached_rows,
                context.orientation_priors.gauge_rows(state, pose_generators, layout),
                context.scale_bars.gauge_rows(state, point_generators, layout),
            ]
        )
        # Each generator moves a typical image or point by about one unit; the
        # actual motions would let a few points far away hide the constraints.
        moving_count = np.count_nonzero(~is_detached) + len(observed_points)
        generator_norms = np.full(SIMILARITY_DIMENSION, math.sqrt(moving_count))
        norms = np.concatenate([generator_norms, auxiliary_norms])
        norms = np.where(norms > 0.0, norms, 1.0)
        null_space = np.eye(width)
        if len(fixed) > 0:
            # Zero rows complete the right singular vectors when there are fewer
            # constraints than columns, without changing the null space.
            padding = np.zeros((max(width - len(fixed), 0), width))
            _, values, vectors = np.linalg.svd(
                np.concatenate([fixed / norms, padding]), full_matrices=False
            )
            largest = float(np.linalg.norm(values, ord=np.inf))
            rank = int(np.count_nonzero(values > rank_tolerance * largest))
            null_space = vectors[rank:].T
        auxiliary_motion = null_space[SIMILARITY_DIMENSION:].reshape(
            auxiliary_count, AUXILIARY_BLOCK_WIDTH * last_axis_length(null_space)
        )
        is_auxiliary_determined = np.all(
            np.less_equal(np.abs(auxiliary_motion), determined_tolerance), axis=1
        )
        null_space = null_space / norms[:, np.newaxis]
        dimension = last_axis_length(null_space)
        similarity = null_space[:SIMILARITY_DIMENSION]
        camera_basis = np.zeros((layout.system_size, dimension))
        pose_basis = (pose_generators @ similarity) * layout.pose_free[:, :, np.newaxis]
        pose_basis += followers @ null_space[SIMILARITY_DIMENSION:]
        pose_basis[:, 3:] *= extent
        camera_basis[: layout.pose_size] = pose_basis[layout.posed_images].reshape(
            layout.pose_size, dimension
        )
        auxiliary_positions = layout.auxiliary_positions
        camera_basis[auxiliary_positions[:auxiliary_count].ravel()] = null_space[
            SIMILARITY_DIMENSION:
        ]
        camera_basis[auxiliary_positions[auxiliary_count:].ravel()] = (
            point_generators[layout.system_points] @ similarity
        ).reshape(AUXILIARY_BLOCK_WIDTH * len(layout.system_points), dimension)
        camera_basis[layout.auxiliary_offset :] *= extent
        return cls(
            camera_basis=camera_basis,
            point_basis=(point_generators[points] @ similarity) * extent,
            is_auxiliary_determined=is_auxiliary_determined,
        )

    @property
    def dimension(self) -> int:
        """Return the number d of free directions."""
        return last_axis_length(self.camera_basis)

    @staticmethod
    def _extent(centers: FloatArray, points: FloatArray) -> float:
        """Return the typical distance of cameras or points from the origin, one if all lie there."""
        distances = [
            float(np.median(np.linalg.norm(positions, axis=1)))
            for positions in (centers, points)
            if len(positions) > 0
        ]
        return max(distances, default=0.0) or 1.0

    @staticmethod
    def _is_detached(layout: ParameterLayout, structure: ProblemStructure) -> BoolArray:
        """
        Return which images stay in place when a similarity moves the scene, (N,).

        They are the images without active observations. Without any active
        observation the scene is the cameras alone, which all move.
        """
        is_detached = np.ones(len(layout.pose_free), dtype=np.bool_)
        if structure.row_count == 0:
            return ~is_detached
        is_detached[structure.row_images] = False
        return is_detached

    @staticmethod
    def _followers(
        state: BundleState,
        layout: ParameterLayout,
        context: ProblemContext,
        detached: IntegerArray,
        center_rows: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Return how the poses of detached images follow the auxiliary parameters.

        The priors of such an image bind its pose to its lever arms and biases
        alone. With A their Jacobian by the free pose parameters and B by the
        auxiliary ones, ``A x + B a = 0`` has the pose motion ``x = −A⁺ B a``
        and leaves ``(I − A A⁺) B a = 0`` for the auxiliary parameters, in
        place of the rows of the image in ``center_rows``.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Pose motion by auxiliary parameter, zero for other images, with shape
            (N, 6, 3 · A_p), and the gauge rows left, (R, 7 + 3 · A_p).
        """
        auxiliary_width = layout.gauge_width - SIMILARITY_DIMENSION
        followers = np.zeros(
            (len(layout.pose_free), POSE_PARAMETER_COUNT, auxiliary_width)
        )
        centers, orientations = context.camera_priors, context.orientation_priors
        images = np.intersect1d(detached, centers.image_indices)
        left_rows: list[FloatArray] = [np.zeros((0, layout.gauge_width))]
        if auxiliary_width == 0:
            return followers, left_rows[0]
        center_jacobians = centers.pose_jacobians(state)
        orientation_jacobians = orientations.pose_jacobians(state)
        for image in integers(images):
            rows = np.flatnonzero(np.equal(centers.image_indices, image))
            positions = (3 * rows[:, np.newaxis] + np.arange(3)).ravel()
            own = np.equal(orientations.image_indices, image)
            jacobian = np.reshape(
                np.concatenate([center_jacobians[rows], orientation_jacobians[own]]),
                (-1, POSE_PARAMETER_COUNT),
            )
            is_free = cast(BoolArray, layout.pose_free[image])
            jacobian = np.where(is_free, jacobian, 0.0)
            auxiliary = np.zeros((len(jacobian), auxiliary_width))
            auxiliary[: len(positions)] = center_rows[positions, SIMILARITY_DIMENSION:]
            motion = -np.linalg.pinv(jacobian, rcond=_FOLLOWER_TOLERANCE) @ auxiliary
            followers[image] = motion
            left = np.add(auxiliary, jacobian @ motion)
            # Rounding alone must not count as a constraint.
            left[np.abs(left) <= _FOLLOWER_TOLERANCE * np.max(np.abs(auxiliary))] = 0.0
            left_rows.append(np.pad(left, ((0, 0), (SIMILARITY_DIMENSION, 0))))
        return followers, np.concatenate(left_rows)

    @staticmethod
    def _pose_generators(state: BundleState) -> FloatArray:
        """Return the generators' motion of each pose, with shape (N, 6, 7)."""
        count = len(state.rotations)
        generators = np.zeros((count, POSE_PARAMETER_COUNT, SIMILARITY_DIMENSION))
        generators[:, :3, :3] = -state.rotations
        generators[:, 3:, :] = GaugeFreedom._point_generators(state.centers)
        return generators

    @staticmethod
    def _point_generators(positions: FloatArray) -> FloatArray:
        """Return the generators' motion of world positions, with shape (M, 3, 7)."""
        count = len(positions)
        generators = np.zeros((count, 3, SIMILARITY_DIMENSION))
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
