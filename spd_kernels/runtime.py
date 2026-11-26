"""Reference Gram evaluators timed by the current paper runtime comparison.

These preserve the measured beta-prime off-diagonal normalization omission and
product-sech pair constants. See examples/runtime/README.md before reuse.
"""
from __future__ import annotations

import math
from typing import Callable
import numpy as np
from scipy.linalg import eigh

MATERN_ONE_LABEL = "Riemannian Matérn ν=1 (Borovitsky)"
MATERN_THREE_HALVES_LABEL = "Riemannian Matérn ν=3/2 (Borovitsky)"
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


def log_sinhc_half(diff):
    """log(sinh(|diff|/2) / (|diff|/2)), with a series near zero."""
    return log_sinhc(0.5 * float(diff))


def log_harish_chandra_jacobian_factor(s, mode="exact"):
    """
    Return log prod_{i<j} (s_j - s_i) / (2 sinh((s_j - s_i)/2)).

    This is the stable radial Jacobian factor that appears in heat-kernel
    formulas on the SPD symmetric space after determinant terms cancel.
    With mode="approx", use the small-gap approximation J(s) ~= 1.
    """
    if mode == "approx":
        return 0.0
    if mode != "exact":
        raise ValueError("radial_mode must be 'exact' or 'approx'")

    s = np.sort(np.asarray(s, dtype=float))
    value = 0.0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            value -= log_sinhc_half(s[j] - s[i])
    return value


def log_sech(x):
    x = abs(float(x))
    if x < 20.0:
        return -math.log(math.cosh(x))
    return math.log(2.0) - x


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


def gram_beta_prime(xs: np.ndarray) -> np.ndarray:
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


def gram_sech_determinantal(xs: np.ndarray, scale: float = 1.0) -> np.ndarray:
    n_samples = xs.shape[0]
    gram = np.eye(n_samples)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            s = relative_log_eigvals(xs[i], xs[j])
            log_value = log_harish_chandra_jacobian_factor(s)
            log_value += sum(log_sech(float(v) / scale) for v in s)
            value = stable_exp(log_value)
            gram[i, j] = value
            gram[j, i] = value
    return gram


def gram_sech_product(xs: np.ndarray, scale: float = 1.0) -> np.ndarray:
    n_samples, dim = xs.shape[0], xs.shape[1]
    gram = np.eye(n_samples)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            s = relative_log_eigvals(xs[i], xs[j])
            log_value = dim * sum(log_sech(float(v) / scale) for v in s)
            if not math.isclose(scale, 2.0, rel_tol=0.0, abs_tol=1e-14):
                for p in range(len(s)):
                    for q in range(p + 1, len(s)):
                        diff = float(s[q] - s[p])
                        log_value += (
                            math.log(2.0 / scale)
                            + log_sinhc(diff / scale)
                            - log_sinhc(0.5 * diff)
                        )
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
    try:
        from geometric_kernels.kernels import MaternGeometricKernel
        from geometric_kernels.spaces import SymmetricPositiveDefiniteMatrices
    except Exception as exc:  # pragma: no cover - depends on optional package.
        raise RuntimeError(
            "Borovitsky-style Matérn curves require the optional "
            "`geometric-kernels` package."
        ) from exc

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


def build_kernels(
    include_matern: bool, seed: int, include_sech: bool = True,
) -> list[tuple[str, Callable[[np.ndarray], np.ndarray]]]:
    kernels: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("Beta prime kernel", gram_beta_prime),
        (SCALE_SHAPE_LABEL, gram_scale_shape),
        ("Log-Euclidean Gaussian", gram_log_euclidean_gaussian),
        ("Log-Euclidean inner product", gram_log_euclidean_identity),
        ("Complex heat kernel", gram_heat),
    ]
    if include_sech:
        kernels.extend([
            ("Hyperbolic secant determinantal kernel", gram_sech_determinantal),
            ("Hyperbolic secant product kernel", gram_sech_product),
        ])
    if include_matern:
        kernels.extend([
            ("Riemannian Matérn ν=1 (Borovitsky)", make_matern_kernel(1.0, seed + 1001)),
            ("Riemannian Matérn ν=3/2 (Borovitsky)", make_matern_kernel(1.5, seed + 1002)),
        ])
    return kernels
