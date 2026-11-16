"""The three bounded SPD objectives used in Figure 3."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable

import numpy as np

from .geometry import exp_map, log_map, matrix_to_voigt, symmetrize

Array = np.ndarray


def _ackley_vector(coordinates: Array) -> float:
    coordinates = np.asarray(coordinates, dtype=float)
    a = 20.0
    b = 0.2
    c = 2.0 * math.pi
    first = -a * math.exp(-b * math.sqrt(float(np.mean(coordinates**2))))
    second = -math.exp(float(np.mean(np.cos(c * coordinates))))
    return first + second + a + math.e


def spectral_ackley_spd(point: Array) -> float:
    r"""Ackley on the log spectrum relative to \(2I\).

    This nonconstant objective obeys
    \(f(QXQ^\top)=f(X)\) for every orthogonal \(Q\).  It is not claimed to be
    invariant under arbitrary one-sided GL congruence.
    """
    eigenvalues = np.linalg.eigvalsh(symmetrize(np.asarray(point, dtype=float)))
    return _ackley_vector(np.log(eigenvalues / 2.0))


def tangent_coordinates(point: Array) -> Array:
    """Voigt coordinates of ``Log_(2I)(point)``, matching GaBOtorch."""
    return matrix_to_voigt(log_map(2.0 * np.eye(point.shape[0]), point))


def shifted_rosenbrock_spd(point: Array) -> float:
    """Rosenbrock in the affine-invariant tangent space at ``2 I``.

    This follows the Matérn-GaBO public benchmark: after the logarithm map and
    Voigt vectorization, one is added to every coordinate.  Hence the standard
    Rosenbrock minimizer ``(1, ..., 1)`` corresponds to ``2 I`` on the
    manifold.
    """
    dimension = point.shape[0]
    tangent_coordinates = matrix_to_voigt(log_map(2.0 * np.eye(dimension), point))
    coordinates = tangent_coordinates + 1.0
    residual = coordinates[1:] - coordinates[:-1] ** 2
    centering = 1.0 - coordinates[:-1]
    return float(np.sum(100.0 * residual**2 + centering**2))


def styblinski_tang_spd(point: Array) -> float:
    coordinates = 5.0 * tangent_coordinates(point)
    return 0.5 * float(np.sum(coordinates**4 - 16.0 * coordinates**2 + 5.0 * coordinates))


def _voigt_to_symmetric(coordinates: Array, dimension: int) -> Array:
    matrix = np.diag(coordinates[:dimension])
    cursor = dimension
    for offset in range(1, dimension):
        count = dimension - offset
        diagonal = coordinates[cursor : cursor + count]
        matrix += np.diag(diagonal, k=offset) + np.diag(diagonal, k=-offset)
        cursor += count
    return symmetrize(matrix)


def _point_from_tangent_coordinates(coordinates: Array, dimension: int) -> Array:
    return exp_map(2.0 * np.eye(dimension), _voigt_to_symmetric(coordinates, dimension))


@dataclass(frozen=True)
class LowDimensionalBenchmark:
    key: str
    objective: Callable[[Array], float]
    optimum_value: float

    def __call__(self, point: Array) -> float:
        value = float(self.objective(np.asarray(point, dtype=float)))
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite {self.key} objective")
        return value


@dataclass(frozen=True)
class EmbeddedBenchmark:
    low_dimensional: LowDimensionalBenchmark
    projection_matrix: Array

    def project(self, point: Array) -> Array:
        return symmetrize(self.projection_matrix.T @ point @ self.projection_matrix)

    def __call__(self, point: Array) -> float:
        return self.low_dimensional(self.project(np.asarray(point, dtype=float)))


@lru_cache(maxsize=2)
def make_low_dimensional_benchmarks(dimension: int) -> dict[str, LowDimensionalBenchmark]:
    center = 2.0 * np.eye(dimension)
    vector_dimension = dimension * (dimension + 1) // 2
    # Each coordinate attains the smaller of the two local minima of the
    # scalar quartic. The inverse log map gives a feasible SPD point.
    styblinski_coordinates = np.full(vector_dimension, -2.903534027771178 / 5.0)
    styblinski_optimum = _point_from_tangent_coordinates(styblinski_coordinates, dimension)
    return {
        "spectral_ackley": LowDimensionalBenchmark(
            "spectral_ackley", spectral_ackley_spd, spectral_ackley_spd(center),
        ),
        "rosenbrock_shifted": LowDimensionalBenchmark(
            "rosenbrock_shifted", shifted_rosenbrock_spd, 0.0,
        ),
        "styblinski_tang": LowDimensionalBenchmark(
            "styblinski_tang", styblinski_tang_spd, styblinski_tang_spd(styblinski_optimum),
        ),
    }
