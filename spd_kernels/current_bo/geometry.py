"""Affine-invariant geometry for real symmetric positive-definite matrices."""

from __future__ import annotations

import math

import numpy as np

Array = np.ndarray


def symmetrize(matrix: Array) -> Array:
    """Return the symmetric part of a square matrix."""
    matrix = np.asarray(matrix, dtype=float)
    return 0.5 * (matrix + matrix.T)


def _eigh_spd(matrix: Array) -> tuple[Array, Array]:
    values, vectors = np.linalg.eigh(symmetrize(matrix))
    if not np.all(np.isfinite(values)) or values[0] <= 0.0:
        raise ValueError("matrix must be finite and positive definite")
    return values, vectors


def matrix_power_spd(matrix: Array, power: float) -> Array:
    """Evaluate a real matrix power through the SPD eigendecomposition."""
    values, vectors = _eigh_spd(matrix)
    result = (vectors * values[None, :] ** power) @ vectors.T
    return symmetrize(result)


def logm_spd(matrix: Array) -> Array:
    values, vectors = _eigh_spd(matrix)
    return symmetrize((vectors * np.log(values)[None, :]) @ vectors.T)


def expm_symmetric(matrix: Array) -> Array:
    values, vectors = np.linalg.eigh(symmetrize(matrix))
    result = (vectors * np.exp(np.clip(values, -700.0, 700.0))[None, :]) @ vectors.T
    return symmetrize(result)


def exp_map(base: Array, tangent: Array) -> Array:
    """Affine-invariant exponential map ``Exp_base(tangent)``."""
    root = matrix_power_spd(base, 0.5)
    inverse_root = matrix_power_spd(base, -0.5)
    whitened = inverse_root @ symmetrize(tangent) @ inverse_root
    return symmetrize(root @ expm_symmetric(whitened) @ root)


def log_map(base: Array, point: Array) -> Array:
    """Affine-invariant logarithm map ``Log_base(point)``."""
    root = matrix_power_spd(base, 0.5)
    inverse_root = matrix_power_spd(base, -0.5)
    relative = inverse_root @ symmetrize(point) @ inverse_root
    return symmetrize(root @ logm_spd(relative) @ root)


def affine_invariant_distance(first: Array, second: Array) -> float:
    """Return ``||log(first^-1/2 second first^-1/2)||_F``."""
    inverse_root = matrix_power_spd(first, -0.5)
    relative = symmetrize(inverse_root @ symmetrize(second) @ inverse_root)
    log_relative = logm_spd(relative)
    return float(np.linalg.norm(log_relative, ord="fro"))


def inner_product(base: Array, first: Array, second: Array) -> float:
    """Affine-invariant tangent inner product at ``base``."""
    base_inverse_first = np.linalg.solve(base, symmetrize(first))
    base_inverse_second = np.linalg.solve(base, symmetrize(second))
    return float(np.trace(base_inverse_first @ base_inverse_second))


def tangent_norm(base: Array, tangent: Array) -> float:
    return math.sqrt(max(inner_product(base, tangent, tangent), 0.0))


def parallel_transport(first: Array, second: Array, tangent: Array) -> Array:
    """Transport a tangent vector along the affine-invariant geodesic.

    The congruence operator ``E`` is the positive-definite solution of
    ``E first E = second``.  Congruence by ``E`` preserves the affine metric.
    """
    first_root = matrix_power_spd(first, 0.5)
    first_inverse_root = matrix_power_spd(first, -0.5)
    middle_root = matrix_power_spd(first_root @ second @ first_root, 0.5)
    operator = first_inverse_root @ middle_root @ first_inverse_root
    return symmetrize(operator @ symmetrize(tangent) @ operator.T)


def project_eigenvalues(matrix: Array, minimum: float, maximum: float) -> Array:
    """Project a symmetric matrix to the closed eigenvalue-bounded SPD set."""
    if not 0.0 < minimum < maximum:
        raise ValueError("expected 0 < minimum < maximum")
    values, vectors = np.linalg.eigh(symmetrize(matrix))
    values = np.clip(values, minimum, maximum)
    return symmetrize((vectors * values[None, :]) @ vectors.T)


def random_spd(
    dimension: int,
    minimum: float,
    maximum: float,
    rng: np.random.Generator,
) -> Array:
    """Sample as the public GaBO code: uniform eigenvalues and Haar-like QR."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    eigenvalues = rng.uniform(minimum, maximum, size=dimension)
    orthogonal, triangular = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    signs = np.sign(np.diag(triangular))
    signs[signs == 0.0] = 1.0
    orthogonal = orthogonal * signs[None, :]
    # Some Accelerate-backed NumPy builds emit spurious floating-point
    # warnings inside this bounded matrix product.  Validate the result
    # explicitly instead of exposing those backend warnings to experiment logs.
    with np.errstate(all="ignore"):
        result = symmetrize((orthogonal * eigenvalues[None, :]) @ orthogonal.T)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("non-finite random SPD sample")
    return result


def matrix_to_voigt(matrix: Array) -> Array:
    """Vectorize once per symmetric entry without Mandel reweighting."""
    matrix = symmetrize(matrix)
    dimension = matrix.shape[0]
    values = list(np.diag(matrix))
    for offset in range(1, dimension):
        values.extend(np.diag(matrix, k=offset))
    return np.asarray(values, dtype=float)
