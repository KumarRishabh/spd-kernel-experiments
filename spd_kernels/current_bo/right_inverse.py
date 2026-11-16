"""Exact factorization and fitted SPD right inverse extracted from the current numerical source."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cholesky
from .geometry import matrix_power_spd, project_eigenvalues, symmetrize
Array = np.ndarray

def project_spd(points: Array, projection: Array) -> Array:
    points = np.asarray(points, dtype=float)
    return np.asarray([symmetrize(projection.T @ point @ projection) for point in points])


def random_grassmann(
    ambient_dimension: int, latent_dimension: int, rng: np.random.Generator
) -> Array:
    q, r = np.linalg.qr(rng.normal(size=(ambient_dimension, latent_dimension)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def orthogonal_complement(projection: Array) -> Array:
    q, _ = np.linalg.qr(np.asarray(projection, dtype=float), mode="complete")
    return q[:, projection.shape[1] :]


def _factor(matrix: Array) -> tuple[Array, float]:
    jitter = 1e-10
    identity = np.eye(len(matrix))
    for _ in range(10):
        try:
            return cholesky(matrix + jitter * identity, lower=True, check_finite=False), jitter
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("nested GP covariance is not positive definite")


@dataclass(frozen=True)
class SpdRightInverse:
    """GaBO reconstruction right inverse with fitted block reconstruction terms."""

    projection: Array
    complement: Array
    bottom: Array
    contraction: Array
    minimum_eigenvalue: float
    maximum_eigenvalue: float

    @classmethod
    def fit(
        cls,
        inputs: Array,
        projection: Array,
        minimum_eigenvalue: float,
        maximum_eigenvalue: float,
    ) -> "SpdRightInverse":
        inputs = np.asarray(inputs, dtype=float)
        complement = orthogonal_complement(projection)
        projected = project_spd(inputs, projection)
        bottom_blocks = np.asarray(
            [symmetrize(complement.T @ point @ complement) for point in inputs]
        )
        bottom = project_eigenvalues(
            np.mean(bottom_blocks, axis=0), minimum_eigenvalue, maximum_eigenvalue
        )
        bottom_inverse_root = matrix_power_spd(bottom, -0.5)
        contractions = []
        for point, top in zip(inputs, projected):
            cross = projection.T @ point @ complement
            contractions.append(
                matrix_power_spd(top, -0.5) @ cross @ bottom_inverse_root
            )
        contraction = np.mean(contractions, axis=0)
        largest_singular = float(np.linalg.svd(contraction, compute_uv=False)[0])
        if largest_singular > 0.5:
            contraction *= 0.5 / largest_singular
        return cls(
            projection=projection.copy(),
            complement=complement,
            bottom=bottom,
            contraction=contraction,
            minimum_eigenvalue=minimum_eigenvalue,
            maximum_eigenvalue=maximum_eigenvalue,
        )

    @staticmethod
    def _array_cache_key(value: Array) -> tuple[str, tuple[int, ...], bytes]:
        array = np.asarray(value)
        return array.dtype.str, array.shape, array.tobytes()

    def reconstruct(self, latent: Array) -> Array:
        latent = symmetrize(np.asarray(latent, dtype=float))
        side = matrix_power_spd(latent, 0.5) @ self.contraction
        # Frozen dataclass fields can still hold mutable arrays.  Exact content
        # keys keep both one-entry caches valid after in-place array edits.
        bottom_key = self._array_cache_key(self.bottom)
        bottom_cache = getattr(self, "_bottom_root_cache", None)
        if bottom_cache is None or bottom_cache[0] != bottom_key:
            bottom_cache = (bottom_key, matrix_power_spd(self.bottom, 0.5))
            object.__setattr__(self, "_bottom_root_cache", bottom_cache)
        side = side @ bottom_cache[1]
        rotated = np.block([[latent, side], [side.T, self.bottom]])
        rotation_key = (
            self._array_cache_key(self.projection),
            self._array_cache_key(self.complement),
        )
        rotation_cache = getattr(self, "_rotation_cache", None)
        if rotation_cache is None or rotation_cache[0] != rotation_key:
            rotation_cache = (
                rotation_key,
                np.concatenate((self.projection, self.complement), axis=1),
            )
            object.__setattr__(self, "_rotation_cache", rotation_cache)
        rotation = rotation_cache[1]
        with np.errstate(all="ignore"):
            reconstructed = symmetrize(rotation @ rotated @ rotation.T)
        if not np.all(np.isfinite(reconstructed)):
            raise FloatingPointError("non-finite SPD right-inverse reconstruction")
        return reconstructed

    def feasible(self, latent: Array) -> bool:
        eigenvalues = np.linalg.eigvalsh(self.reconstruct(latent))
        return bool(
            eigenvalues[0] >= self.minimum_eigenvalue
            and eigenvalues[-1] <= self.maximum_eigenvalue
        )

