from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, FloatArray, IntegerArray

from .batched import accumulate, apply, gram, last_axis_length, transposed
from .linearization import Linearization

_MIN_DIAGONAL = 1e-6
_MAX_DIAGONAL = 1e32
_MAX_CONDITION = 1e12


@dataclass(frozen=True)
class NormalEquations:
    """
    Gauss-Newton normal equations, solved by eliminating the points.

    With camera block U, point blocks V_j, and coupling W, the Schur complement
    ``S = U − Σ_j W_j V_j⁻¹ W_jᵀ`` is a dense C × C system, and each point's step
    follows from the camera step by back-substitution. The coupling of two
    observations of one point fills S, so its terms are summed over the pairs of
    observations of each point, in chunks of bounded memory.

    Parameters
    ----------
    linearization : Linearization
        Rows of the used observations.
    camera_matrix : FloatArray
        U with shape (C + 1, C + 1), the last row and column the dummy column.
    camera_gradient : FloatArray
        −Σ Aᵀ b with shape (C + 1,).
    point_matrices : FloatArray
        V with shape (M, 3, 3).
    point_gradients : FloatArray
        −Σ Bᵀ b with shape (M, 3).
    couplings : FloatArray
        Aᵀ B of each row, with shape (V, n, 3).
    pair_first, pair_second : IntegerArray
        Rows of every ordered pair of rows of one point, with shape (Q,).
    chunk_entries : int
        Most matrix entries computed at once.
    """

    linearization: Linearization
    camera_matrix: FloatArray
    camera_gradient: FloatArray
    point_matrices: FloatArray
    point_gradients: FloatArray
    couplings: FloatArray
    pair_first: IntegerArray
    pair_second: IntegerArray
    chunk_entries: int

    @classmethod
    def build(
        cls,
        linearization: Linearization,
        camera_parameter_count: int,
        point_count: int,
        chunk_entries: int,
    ) -> NormalEquations:
        """Accumulate the normal equations of ``linearization``."""
        a = linearization.camera_jacobians
        b = linearization.point_jacobians
        residuals = linearization.residuals
        columns = linearization.columns
        points = linearization.point_indices
        size = camera_parameter_count + 1
        width = last_axis_length(columns)
        camera_matrix = np.zeros(size * size, dtype=np.float64)
        rows_per_chunk = max(1, chunk_entries // max(width * width, 1))
        for start in range(0, linearization.row_count, rows_per_chunk):
            part = slice(start, start + rows_per_chunk)
            flat = columns[part, :, np.newaxis] * size + columns[part, np.newaxis, :]
            camera_matrix += accumulate(flat, gram(a[part], a[part]), size * size)
        camera_gradient = accumulate(columns, -apply(transposed(a), residuals), size)
        point_matrices = np.zeros((point_count, 3, 3), dtype=np.float64)
        np.add.at(point_matrices, points, gram(b, b))
        point_gradients = np.zeros((point_count, 3), dtype=np.float64)
        np.add.at(point_gradients, points, -apply(transposed(b), residuals))
        first, second = cls._pairs(points, point_count)
        return cls(
            linearization=linearization,
            camera_matrix=camera_matrix.reshape(size, size),
            camera_gradient=camera_gradient,
            point_matrices=point_matrices,
            point_gradients=point_gradients,
            couplings=gram(a, b),
            pair_first=first,
            pair_second=second,
            chunk_entries=chunk_entries,
        )

    @property
    def camera_parameter_count(self) -> int:
        """Return the number C of free camera parameters."""
        return len(self.camera_gradient) - 1

    def gradient_norm(self) -> float:
        """Return the largest magnitude of the gradient of the free parameters."""
        values = np.concatenate(
            [
                self.camera_gradient[:-1],
                self.point_gradients.ravel(),
                np.zeros(1, dtype=np.float64),
            ]
        )
        return float(np.linalg.norm(values, ord=np.inf))

    def solve(self, damping: float) -> tuple[FloatArray, FloatArray, float] | None:
        """
        Return the Levenberg-Marquardt step and the cost decrease it predicts.

        Each diagonal entry d of the normal matrix grows by ``damping * d``, with d
        clamped below so that unobserved parameters stay solvable. The steps of the
        cameras have shape (C,) and those of the points (M, 3); the decrease of the
        linearized cost is ``0.5 · hᵀ (g + damping · D h)``. Returns None if the
        reduced system is not positive definite.
        """
        count = self.camera_parameter_count
        camera_matrix = np.array(self.camera_matrix[:count, :count])
        camera_scaling = np.clip(
            np.diagonal(camera_matrix), _MIN_DIAGONAL, _MAX_DIAGONAL
        )
        camera_matrix[np.diag_indices(count)] += damping * camera_scaling
        point_scaling = np.clip(
            np.diagonal(self.point_matrices, axis1=1, axis2=2),
            _MIN_DIAGONAL,
            _MAX_DIAGONAL,
        )
        damped_points = np.array(self.point_matrices)
        damped_points[:, np.arange(3), np.arange(3)] += damping * point_scaling
        inverse_points = np.linalg.inv(damped_points)
        reduced, right_side = self._reduce(camera_matrix, inverse_points)
        camera_step: FloatArray = np.zeros(0, dtype=np.float64)
        if count > 0:
            try:
                _ = np.linalg.cholesky(reduced)
            except np.linalg.LinAlgError:
                return None
            camera_step = np.linalg.solve(reduced, right_side)
        point_step = self._point_step(camera_step, inverse_points)
        predicted = 0.5 * (
            float(camera_step @ self.camera_gradient[:count])
            + float(np.sum(point_step * self.point_gradients))
            + damping * float(np.sum(camera_scaling * camera_step**2))
            + damping * float(np.sum(point_scaling * point_step**2))
        )
        return camera_step, point_step, predicted

    def covariances(self, free_points: BoolArray) -> tuple[FloatArray, FloatArray]:
        """
        Return the covariance of the free camera parameters and of each point.

        The camera covariance, with shape (C, C), is the pseudo-inverse of the
        undamped reduced system, which equals its inverse when the gauge is fixed.
        Point covariances, with shape (M, 3, 3), are zero for fixed points and NaN
        for free points that the observations do not determine.
        """
        count = self.camera_parameter_count
        conditions = cast(FloatArray, np.linalg.cond(self.point_matrices))
        is_determined = np.isfinite(conditions) & np.less(conditions, _MAX_CONDITION)
        inverse_points = np.linalg.pinv(self.point_matrices, hermitian=True)
        reduced, _ = self._reduce(
            np.array(self.camera_matrix[:count, :count]), inverse_points
        )
        camera_covariance = (
            np.linalg.pinv(reduced, hermitian=True)
            if count > 0
            else np.zeros((0, 0), dtype=np.float64)
        )
        padded = np.zeros((count + 1, count + 1), dtype=np.float64)
        padded[:count, :count] = camera_covariance
        coupled = np.zeros_like(self.point_matrices)
        columns = self.linearization.columns
        points = self.linearization.point_indices
        for first, second in self._pair_chunks():
            blocks = padded[
                columns[first][:, :, np.newaxis], columns[second][:, np.newaxis, :]
            ]
            terms = transposed(self.couplings[first]) @ blocks @ self.couplings[second]
            np.add.at(coupled, points[first], terms)
        point_covariances = inverse_points + inverse_points @ coupled @ inverse_points
        point_covariances[free_points & ~is_determined] = np.nan
        return camera_covariance, point_covariances

    def _reduce(
        self, camera_matrix: FloatArray, inverse_points: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Eliminate the points: return S (C, C) and its right side (C,)."""
        count = self.camera_parameter_count
        size = count + 1
        columns = self.linearization.columns
        points = self.linearization.point_indices
        scaled = self.couplings @ inverse_points[points]
        reduction = np.zeros(size * size, dtype=np.float64)
        for first, second in self._pair_chunks():
            blocks = scaled[first] @ transposed(self.couplings[second])
            flat = (
                columns[first][:, :, np.newaxis] * size
                + columns[second][:, np.newaxis, :]
            )
            reduction += accumulate(flat, blocks, size * size)
        reduced = camera_matrix - reduction.reshape(size, size)[:count, :count]
        right_side = self.camera_gradient - accumulate(
            columns, apply(scaled, self.point_gradients[points]), size
        )
        return reduced, right_side[:count]

    def _point_step(
        self, camera_step: FloatArray, inverse_points: FloatArray
    ) -> FloatArray:
        """Back-substitute: ``Δp_j = V_j⁻¹ (g_j − Σ W_vᵀ Δc)``."""
        padded = np.concatenate([camera_step, np.zeros(1, dtype=np.float64)])
        columns = self.linearization.columns
        transferred = apply(transposed(self.couplings), padded[columns])
        right_side = np.array(self.point_gradients)
        np.add.at(right_side, self.linearization.point_indices, -transferred)
        return apply(inverse_points, right_side)

    def _pair_chunks(self) -> Iterator[tuple[IntegerArray, IntegerArray]]:
        width = last_axis_length(self.linearization.columns)
        pairs_per_chunk = max(1, self.chunk_entries // max(width * width, 1))
        for start in range(0, len(self.pair_first), pairs_per_chunk):
            part = slice(start, start + pairs_per_chunk)
            yield self.pair_first[part], self.pair_second[part]

    @staticmethod
    def _pairs(
        points: IntegerArray, point_count: int
    ) -> tuple[IntegerArray, IntegerArray]:
        """Return every ordered pair of rows that observe the same point."""
        order = np.argsort(points, kind="stable")
        counts = np.bincount(points, minlength=point_count)
        starts = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(counts)[:-1]])
        lengths = counts[points[order]]
        first = np.repeat(order, lengths)
        group_starts = np.repeat(starts[points[order]], lengths)
        offsets = np.arange(len(first)) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        second = order[group_starts + offsets]
        return first, second
