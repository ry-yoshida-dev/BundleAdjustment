from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from scipy.linalg.lapack import dpocon, dpotrf, dpotri

from .batched import apply, transposed
from .gauge_freedom import GaugeFreedom
from .keyed_sum import KeyedSum
from .normal_equations import NormalEquations
from .point_elimination import PointElimination


@dataclass(frozen=True)
class CovarianceEstimation:
    """
    Blocks of the inverse normal matrix: all camera parameters and each point.

    Each point block V_j is decomposed once by ``eigh``; directions with
    eigenvalues below a rank tolerance, such as 1e-12, times its largest are
    undetermined, such as the ray of a
    point seen once, and are left out by inverting only the others. The reduced
    camera system is Jacobi-scaled to unit diagonal before its Cholesky
    factorization, and it counts as determined when LAPACK's estimate of its
    reciprocal condition number exceeds the same tolerance. With a fixed gauge it is then inverted directly. With a free
    gauge, its null space, the free similarity directions, is filled in by adding
    their projector, and the result is projected onto the complement of the full
    null space, which gives the Moore-Penrose inverse of the normal matrix: the
    covariances of the minimum-norm, inner-constraint solution.

    Parameters
    ----------
    camera : FloatArray
        Covariance of the reduced camera system, zero at pinned entries, with
        shape (system size, system size).
    points : FloatArray
        Covariance of each eliminated point, NaN for undetermined ones, with shape
        (P_e, 3, 3).
    is_determined : BoolArray
        Whether each eliminated point is determined, with shape (P_e,).
    rank_deficiency : int
        Dimension of the null space of the normal matrix of the free camera
        parameters and the eliminated points: the gauge freedom and the
        undetermined point directions.
    gauge_dimension : int
        Dimension of the gauge freedom among them.
    """

    camera: FloatArray
    points: FloatArray
    is_determined: BoolArray
    rank_deficiency: int
    gauge_dimension: int

    @classmethod
    def compute(
        cls, equations: NormalEquations, gauge: GaugeFreedom, rank_tolerance: float
    ) -> CovarianceEstimation:
        """
        Invert the normal matrix blockwise.

        Parameters
        ----------
        equations : NormalEquations
            Undamped normal equations.
        gauge : GaugeFreedom
            Free similarity directions.
        rank_tolerance : float
            Relative eigenvalue of a point block and reciprocal condition number
            of the reduced camera system below which they count as singular.

        Raises
        ------
        numpy.linalg.LinAlgError
            If the free parameters are not determined beyond the gauge.
        """
        inverse_points, is_null = cls.inverse_point_blocks(
            equations.point_matrices, rank_tolerance
        )
        is_pinned = equations.layout.is_pinned
        elimination = PointElimination.with_inverse(
            equations, inverse_points, is_pinned.astype(np.float64)
        )
        camera = cls._camera_inverse(elimination, gauge, rank_tolerance)
        points: FloatArray = (
            inverse_points
            + inverse_points @ cls.coupled(elimination, camera) @ inverse_points
        )
        is_determined = ~np.any(is_null, axis=1)
        if gauge.dimension > 0:
            camera, points = cls._projected(
                elimination, camera, points, gauge, is_determined
            )
        camera[is_pinned] = 0.0
        camera[:, is_pinned] = 0.0
        points[~is_determined] = np.nan
        return cls(
            camera=camera,
            points=points,
            is_determined=is_determined,
            rank_deficiency=gauge.dimension + int(np.count_nonzero(is_null)),
            gauge_dimension=gauge.dimension,
        )

    @staticmethod
    def inverse_point_blocks(
        point_matrices: FloatArray, rank_tolerance: float
    ) -> tuple[FloatArray, BoolArray]:
        """
        Return the pseudo-inverse of each point block and its undetermined directions.

        Parameters
        ----------
        point_matrices : FloatArray
            Point blocks V_j, with shape (P, 3, 3).
        rank_tolerance : float
            Eigenvalue, relative to the largest of its block, below which a
            direction is left out.

        Returns
        -------
        tuple[FloatArray, BoolArray]
            Inverses with the directions of eigenvalues below the tolerance
            left out, (P, 3, 3), and whether each eigenvalue is left
            out, (P, 3).
        """
        values, vectors = np.linalg.eigh(point_matrices)
        is_null = values <= rank_tolerance * values[:, -1:]
        inverse_values = np.where(is_null, 0.0, 1.0 / np.where(is_null, 1.0, values))
        inverse_points = (vectors * inverse_values[:, np.newaxis, :]) @ transposed(
            vectors
        )
        return inverse_points, is_null

    @staticmethod
    def _camera_inverse(
        elimination: PointElimination, gauge: GaugeFreedom, rank_tolerance: float
    ) -> FloatArray:
        """Return a generalized inverse of S, its inverse when the gauge is fixed."""
        size = elimination.size
        matrix = np.zeros((size, size), dtype=np.float64)
        if size == 0:
            return matrix
        elimination.write_upper(matrix)
        diagonal = np.diagonal(matrix).copy()
        scales = 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0))
        matrix *= scales[:, np.newaxis]
        matrix *= scales[np.newaxis, :]
        if gauge.dimension > 0:
            basis, _ = np.linalg.qr(gauge.camera_basis / scales[:, np.newaxis])
            matrix += np.triu(basis @ basis.T)
        magnitudes = np.abs(matrix)
        column_sums: FloatArray = np.sum(magnitudes, axis=0) + np.sum(
            np.triu(magnitudes, 1), axis=1
        )
        norm = float(np.max(column_sums))
        factor, info = dpotrf(matrix.T, lower=1, clean=0, overwrite_a=1)
        reciprocal_condition = 0.0
        if info == 0:
            reciprocal_condition, _ = dpocon(factor, norm, uplo="L")
        if reciprocal_condition <= rank_tolerance:
            raise np.linalg.LinAlgError(
                "Invalid covariances: the free parameters are not determined beyond the gauge."
            )
        inverse, info = dpotri(factor, lower=1, overwrite_c=1)
        if info != 0:
            raise np.linalg.LinAlgError(
                "Invalid covariances: the reduced camera system is singular."
            )
        upper = np.triu(inverse.T)
        upper += np.triu(upper, 1).T
        return upper * scales[:, np.newaxis] * scales[np.newaxis, :]

    @staticmethod
    def coupled(elimination: PointElimination, camera: FloatArray) -> FloatArray:
        """Return ``W_jᵀ Σ_c W_j`` of each eliminated point, with shape (P_e, 3, 3)."""
        equations = elimination.equations
        structure = equations.structure
        groups = structure.groups
        coupled = np.zeros((structure.point_count, 3, 3), dtype=np.float64)
        for pair in structure.pairs:
            first = groups[pair.first_group]
            second = groups[pair.second_group]
            first_couplings = equations.couplings[pair.first_group]
            second_couplings = equations.couplings[pair.second_group]
            reduction = pair.reduction
            for part, _, _ in reduction.chunks():
                first_items = reduction.first[part]
                second_items = reduction.second[part]
                blocks = camera[
                    first.positions[first.item_blocks[first_items]][:, :, np.newaxis],
                    second.positions[second.item_blocks[second_items]][
                        :, np.newaxis, :
                    ],
                ]
                terms = (
                    transposed(first_couplings[first_items])
                    @ blocks
                    @ second_couplings[second_items]
                )
                is_mirrored = (
                    np.ones(len(terms), dtype=np.bool_)
                    if not pair.is_diagonal
                    else first_items != second_items
                )
                terms[is_mirrored] += transposed(terms[is_mirrored])
                point_sum = KeyedSum.from_keys(
                    first.item_points[first_items], structure.point_count
                )
                coupled += point_sum.apply(terms)
        return coupled

    @staticmethod
    def _projected(
        elimination: PointElimination,
        camera: FloatArray,
        points: FloatArray,
        gauge: GaugeFreedom,
        is_determined: BoolArray,
    ) -> tuple[FloatArray, FloatArray]:
        """
        Project the generalized inverse G onto the complement of the gauge: ``P G P``.

        For the orthonormal basis Q of the full null space and ``M = G Q``, the
        blocks of ``P G P`` with ``P = I − Q Qᵀ`` are
        ``G − Q Mᵀ − M Qᵀ + Q (Qᵀ M) Qᵀ``.
        """
        size = elimination.size
        point_basis = gauge.point_basis * is_determined[:, np.newaxis, np.newaxis]
        stacked = np.concatenate(
            [gauge.camera_basis, point_basis.reshape(-1, gauge.dimension)]
        )
        basis, _ = np.linalg.qr(stacked)
        camera_basis = basis[:size]
        point_bases = basis[size:].reshape(-1, 3, gauge.dimension)
        camera_images = np.zeros_like(camera_basis)
        point_images = np.zeros_like(point_bases)
        for column in range(gauge.dimension):
            point_column = point_bases[:, :, column]
            camera_image = camera @ (
                camera_basis[:, column] - elimination.camera_transfer(point_column)
            )
            camera_images[:, column] = camera_image
            point_images[:, :, column] = apply(
                elimination.inverse_points,
                point_column - elimination.point_transfer(camera_image),
            )
        dimension = gauge.dimension
        overlap = camera_basis.T @ camera_images + point_bases.reshape(
            -1, dimension
        ).T @ point_images.reshape(-1, dimension)
        projected_camera = (
            camera
            - camera_basis @ camera_images.T
            - camera_images @ camera_basis.T
            + camera_basis @ overlap @ camera_basis.T
        )
        projected_points = (
            points
            - point_bases @ transposed(point_images)
            - point_images @ transposed(point_bases)
            + point_bases @ overlap @ transposed(point_bases)
        )
        return projected_camera, projected_points
