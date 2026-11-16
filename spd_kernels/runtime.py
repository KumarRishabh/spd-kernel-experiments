"""The seven Gram evaluators timed for Figure 1.

The archived Stein evaluator fixes the diagonal at one and omits the constant
factor from off-diagonal entries. It is retained for timing parity only.
"""
from __future__ import annotations

import math
from typing import Callable
import numpy as np
from scipy.linalg import eigh

MATERN_ONE_LABEL = "Matérn ν=1 (Borovitsky)"
MATERN_THREE_HALVES_LABEL = "Matérn ν=3/2 (Borovitsky)"
SCALE_SHAPE_LABEL = "Scale-shape kernel"

LOG_MAX = 700.0


def stable_exp(log_value):
    if not np.isfinite(log_value):
        return 0.0
    return float(np.exp(np.clip(log_value, -LOG_MAX, LOG_MAX)))


def log_sinhc(x):
    """log(|sinh(x) / x|), with stable handling near zero and at large |x|."""
    x = abs(float(x))
    if x < 1e-6:
        x2 = x * x
        return x2 / 6.0 - x2 * x2 / 180.0 + x2 * x2 * x2 / 2835.0
    if x < 20.0:
        return math.log(math.sinh(x) / x)
    return x - math.log(2.0 * x)


def make_spd_sample(rng: np.random.Generator, n_samples: int, dim: int) -> np.ndarray:
    mats = []
    for _ in range(n_samples):
        q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
        q *= np.sign(np.diag(r))[None, :]
        eigenvalues = rng.uniform(2.0, 3.0, size=dim)
        matrix = (q * eigenvalues[None, :]) @ q.T
        mats.append(0.5 * (matrix + matrix.T))
    return np.asarray(mats)


def logdet_spd(x: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(x)
    if sign <= 0:
        raise ValueError("matrix is not positive definite")
    return float(value)


def logm_spd(x: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (x + x.T))
    vals = np.maximum(vals, 1e-15)
    return vecs @ np.diag(np.log(vals)) @ vecs.T


def relative_log_eigvals(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    vals = eigh(
        0.5 * (a + a.T),
        0.5 * (b + b.T),
        eigvals_only=True,
        check_finite=False,
    )
    vals = np.maximum(vals, 1e-15)
    return np.sort(np.log(vals))


def gram_stein_timing(xs: np.ndarray) -> np.ndarray:
    n_samples, dim = xs.shape[0], xs.shape[1]
    alpha = float(dim)
    logdets = np.asarray([logdet_spd(x) for x in xs])
    gram = np.eye(n_samples)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            logdet_sum = logdet_spd(xs[i] + xs[j])
            value = stable_exp(alpha * (logdets[i] + logdets[j] - 2.0 * logdet_sum))
            gram[i, j] = value
            gram[j, i] = value
    return gram


def gram_scale_shape(xs: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Time the scale-shape formula with the baseline's pairwise algorithm.

    The shape beta-prime exponent is beta=2*N (alpha=N in the baseline).
    Setup, determinant-one normalization and the log-volume RBF are included;
    no geometry cache or hyperparameter fitting is used.
    """
    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be finite and positive")
    n_samples, dim = xs.shape[:2]
    volumes = np.asarray([logdet_spd(x) for x in xs]) / dim
    shapes = xs * np.exp(-volumes)[:, None, None]
    shape_logdets = np.asarray([logdet_spd(x) for x in shapes])
    beta = 2.0 * dim
    gram = np.eye(n_samples)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            stein = logdet_spd(0.5 * (shapes[i] + shapes[j]))
            stein -= 0.5 * (shape_logdets[i] + shape_logdets[j])
            volume_term = 0.5 * ((volumes[i] - volumes[j]) / length_scale) ** 2
            value = stable_exp(-beta * max(stein, 0.0) - volume_term)
            gram[i, j] = gram[j, i] = value
    return gram


def gram_heat(xs: np.ndarray, diffusion: float = 1.0) -> np.ndarray:
    n_samples = xs.shape[0]
    gram = np.eye(n_samples)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            s = relative_log_eigvals(xs[i], xs[j])
            log_value = -float(np.dot(s, s)) / (4.0 * diffusion)
            for p in range(len(s)):
                for q in range(p + 1, len(s)):
                    log_value -= log_sinhc(0.5 * float(s[q] - s[p]))
            value = stable_exp(log_value)
            gram[i, j] = value
            gram[j, i] = value
    return gram


def gram_log_euclidean_gaussian(xs: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    logs = np.asarray([logm_spd(x) for x in xs])
    flat = logs.reshape(len(logs), -1)
    norm_sq = np.sum(flat * flat, axis=1)
    dist_sq = norm_sq[:, None] + norm_sq[None, :] - 2.0 * flat @ flat.T
    dist_sq = np.maximum(dist_sq, 0.0)
    return np.exp(-gamma * dist_sq)


def gram_log_euclidean_identity(xs: np.ndarray) -> np.ndarray:
    logs = np.asarray([logm_spd(x) for x in xs])
    flat = logs.reshape(len(logs), -1)
    return flat @ flat.T


def make_matern_kernel(nu: float, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    from geometric_kernels.kernels import MaternGeometricKernel
    from geometric_kernels.spaces import SymmetricPositiveDefiniteMatrices

    def gram_matern(xs: np.ndarray) -> np.ndarray:
        space = SymmetricPositiveDefiniteMatrices(n=xs.shape[1])
        kernel = MaternGeometricKernel(
            space,
            num=3000,
            normalize=False,
            key=np.random.RandomState(seed),
        )
        params = kernel.init_params()
        params["nu"] = np.asarray([nu])
        params["lengthscale"] = np.asarray([1.0])
        return np.asarray(kernel.K(params, xs), dtype=float)

    return gram_matern


def build_kernels(seed: int) -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    return [
        ("Beta prime kernel", gram_stein_timing),
        (SCALE_SHAPE_LABEL, gram_scale_shape),
        ("Log-Euclidean Gaussian", gram_log_euclidean_gaussian),
        ("Log-Euclidean inner product", gram_log_euclidean_identity),
        ("Complex heat kernel", gram_heat),
        (MATERN_ONE_LABEL, make_matern_kernel(1.0, seed + 1001)),
        (MATERN_THREE_HALVES_LABEL, make_matern_kernel(1.5, seed + 1002)),
    ]
