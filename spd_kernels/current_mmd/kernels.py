"""SPD(3) sample generation, direct linear MMD, and closed-form kernel banks.

The Figure 2 curve labeled Gamma uses the two-sided Laplace spectral factor
gamma(t) = exp(-kappa*abs(t))/(2*kappa), whose inverse Fourier transform is
1/(kappa**2 + u**2). For s_i = log(lambda_i(A, B)), the canceled determinant
identity for this profile is

    det M = 4 V(s) P_kappa(s) / prod_i(kappa**2 + s_i**2)**3.

The polynomial is

    P_kappa(s) = 5*kappa**6
        + kappa**4 * (sum_i s_i**2 - 4*sum_{i<j} s_i*s_j)
        + kappa**2 * (sum_{i<j} s_i**2*s_j**2
                      + 4*s_1*s_2*s_3*sum_i s_i)
        - 3*s_1**2*s_2**2*s_3**2.

In the full radial formula, det(relative) / V(exp(s)) cancels V(s)
to give J(s) = prod_{i<j} 1/sinhc((s_j-s_i)/2).  Dividing by the
identity value 20/kappa**12 therefore gives

    k(A, B) = kappa**12 * P_kappa(s)
              / (5 * prod_i(kappa**2 + s_i**2)**3) * J(s).

This polynomial formula is specific to dimension three.  The cancellation
removes all removable singularities at repeated spectra.  Negative values
are retained: taking their absolute value would change the kernel.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Array = np.ndarray


def random_orthogonal(dim: int, rng: np.random.Generator) -> Array:
    r"""Draw a Haar-distributed orthogonal matrix by corrected QR.

    If ``Z_ij ~ N(0,1)`` and ``Z = QR``, replacing each column ``Q[:,j]`` by
    ``sign(R[j,j]) Q[:,j]`` removes the arbitrary QR sign convention.  The
    resulting ``Q`` has Haar law on O(dim).  See Mezzadri (2007), pp. 599--600,
    subsection "A Correct and Efficient Algorithm"; the corresponding real
    construction gives O(dim).
    """
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def sample_spd_eigenvalue_model(
    n_samples: int,
    dim: int,
    eig_low: float,
    eig_high: float,
    rng: np.random.Generator,
) -> Array:
    r"""Sample ``S = Q diag(lambda_1,...,lambda_d) Q.T``.

    Here ``Q`` is Haar on O(d) and the eigenvalues are IID
    ``lambda_j ~ Uniform[eig_low, eig_high]``.  Positivity of every
    ``lambda_j`` makes ``S`` SPD, since
    ``v.T @ S @ v = sum_j lambda_j (Q.T @ v)_j**2 > 0`` for ``v != 0``.
    This is the model of Said, Steinert, and Mostajeran (2024), Section 6.2,
    Eq. (37).  The final symmetrization removes only matrix-product roundoff.
    """
    samples = []
    for _ in range(n_samples):
        q = random_orthogonal(dim, rng)
        eigvals = rng.uniform(eig_low, eig_high, size=dim)
        matrix = (q * eigvals[None, :]) @ q.T
        samples.append(0.5 * (matrix + matrix.T))
    return np.asarray(samples, dtype=float)


def linear_mmd_statistics_from_gram(
    input_gram: Array,
    labelings: Array,
    n_x: int,
    n_y: int,
) -> Array:
    """Compute the paired linear-time MMD statistic for every labeling.

    Within each labeling, pooled observations assigned to each group retain
    their pooled order and are paired consecutively. This is the direct
    computation of Equation (41) for each permutation.
    """
    if n_x < 2 or n_y < 2:
        raise ValueError("linear max-MMD needs at least two samples per group")

    labelings = np.asarray(labelings, dtype=int)
    if labelings.ndim != 2 or labelings.shape[1] != n_x + n_y:
        raise ValueError("labelings must have shape (n_labelings, n_x + n_y)")
    if np.any(np.sum(labelings == 0, axis=1) != n_x) or np.any(
        np.sum(labelings == 1, axis=1) != n_y
    ):
        raise ValueError("every labeling must preserve the two sample sizes")

    gram = np.asarray(input_gram, dtype=float)
    expected_shape = (n_x + n_y, n_x + n_y)
    if gram.shape != expected_shape:
        raise ValueError(f"Gram shape {gram.shape} does not match {expected_shape}")
    if not np.all(np.isfinite(gram)):
        raise ValueError("linear max-MMD received a non-finite Gram matrix")
    gram = 0.5 * (gram + gram.T)

    n_labelings = labelings.shape[0]
    x_indices = np.nonzero(labelings == 0)[1].reshape(n_labelings, n_x)
    y_indices = np.nonzero(labelings == 1)[1].reshape(n_labelings, n_y)
    n_pairs = min(n_x, n_y) // 2
    paired_count = 2 * n_pairs
    x_left = x_indices[:, :paired_count:2]
    x_right = x_indices[:, 1:paired_count:2]
    y_left = y_indices[:, :paired_count:2]
    y_right = y_indices[:, 1:paired_count:2]

    h_values = (
        gram[x_left, x_right]
        + gram[y_left, y_right]
        - gram[x_left, y_right]
        - gram[x_right, y_left]
    )
    return np.mean(h_values, axis=1)


def beta_prime_gram_bank(samples, alphas: list[float]):
    """Vectorized archived determinant formula, retaining its raw scales."""

    samples = np.asarray(samples, dtype=float)
    signs, logdet = np.linalg.slogdet(samples)
    sum_signs, sum_logdet = np.linalg.slogdet(samples[:, None] + samples[None, :])
    if np.any(signs <= 0) or np.any(sum_signs <= 0):
        raise ValueError("beta-prime replay needs positive definite matrices")
    exponent = logdet[:, None] + logdet[None, :] - 2.0 * sum_logdet
    grams = []
    for alpha in alphas:
        gram = np.exp(np.clip(alpha * exponent, -700.0, 700.0))
        np.fill_diagonal(gram, 4.0 ** (-samples.shape[-1] * alpha))
        grams.append(gram)
    return grams


def heat_gram_bank(samples, diffusions: list[float]):
    """Batch the exact legacy heat formula, including reg=1e-10 and floor."""

    samples = np.asarray(samples, dtype=float)
    symmetric = 0.5 * (samples + samples.swapaxes(-1, -2)) + 1e-10 * np.eye(samples.shape[-1])
    factors = np.linalg.cholesky(symmetric)
    inverses = np.linalg.solve(factors, np.broadcast_to(np.eye(samples.shape[-1]), samples.shape))
    left, right = np.triu_indices(len(samples), 1)
    relative = inverses[right] @ symmetric[left] @ inverses[right].swapaxes(-1, -2)
    eigenvalues = np.linalg.eigvalsh(0.5 * (relative + relative.swapaxes(-1, -2)))
    spectra = np.log(np.maximum(eigenvalues, 1e-12))
    squared_distance = np.sum(spectra**2, axis=1)
    differences = 0.5 * (spectra[:, [1, 2, 2]] - spectra[:, [0, 0, 1]])
    log_jacobian = -np.sum(_log_sinhc_array(differences), axis=1)
    grams = []
    for diffusion in diffusions:
        values = np.exp(np.clip(-squared_distance / (4 * diffusion) + log_jacobian, -700.0, 700.0))
        gram = np.eye(len(samples))
        gram[left, right] = gram[right, left] = values
        grams.append(gram)
    return grams


def _log_sinhc_array(values: np.ndarray) -> np.ndarray:
    """Compute log(sinh(x)/x) stably at zero and large arguments."""
    absolute = np.abs(values)
    result = np.empty_like(absolute)
    small = absolute < 1e-6
    medium = (absolute >= 1e-6) & (absolute < 20.0)
    large = absolute >= 20.0
    squared = absolute[small] ** 2
    result[small] = squared / 6 - squared**2 / 180 + squared**3 / 2835
    result[medium] = np.log(np.sinh(absolute[medium]) / absolute[medium])
    result[large] = absolute[large] - np.log(2.0 * absolute[large])
    return result


def cauchy_gram_bank(
    samples: np.ndarray, kappas: Sequence[float]
) -> list[np.ndarray]:
    """Return exact signed Laplace-profile Gram matrices for each bandwidth.

    The input has shape ``(n, 3, 3)``. A single batched Cholesky whitening
    computes the relative spectra for the upper triangle; all bandwidths
    reuse those spectra and the Jacobian. Matrices have exact unit diagonals
    and are reflected across the diagonal. There is no regularization,
    eigenvalue clipping, or spectrum jitter.
    """
    bandwidths = tuple(float(kappa) for kappa in kappas)
    if not bandwidths:
        raise ValueError("Cauchy kappas must contain at least one value")
    if any(not math.isfinite(kappa) or kappa <= 0 for kappa in bandwidths):
        raise ValueError("Cauchy kappas must be finite and positive")
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 3 or samples.shape[1:] != (3, 3):
        raise ValueError("the exact Cauchy polynomial requires (n, 3, 3) SPD(3) samples")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Cauchy samples must be finite SPD(3) matrices")
    symmetric = 0.5 * samples + 0.5 * samples.swapaxes(-1, -2)
    # Whitening B by its Cholesky factor turns A v = lambda B v into an
    # ordinary symmetric eigenproblem. Solve once per sample, not per pair.
    factors = np.linalg.cholesky(symmetric)
    inverses = np.linalg.solve(factors, np.broadcast_to(np.eye(3), samples.shape))
    left, right = np.triu_indices(len(samples), 1)
    relative = inverses[right] @ symmetric[left] @ inverses[right].swapaxes(-1, -2)
    relative = 0.5 * relative + 0.5 * relative.swapaxes(-1, -2)
    eigenvalues = np.linalg.eigvalsh(relative)
    if np.any(eigenvalues <= 0) or not np.all(np.isfinite(eigenvalues)):
        raise ValueError("Cauchy samples must have positive finite relative eigenvalues")
    spectra = np.log(eigenvalues)
    differences = 0.5 * (spectra[:, [1, 2, 2]] - spectra[:, [0, 0, 1]])
    jacobian = np.exp(-np.sum(_log_sinhc_array(differences), axis=1))
    grams = []
    for kappa in bandwidths:
        scale = np.maximum(kappa, np.abs(spectra))
        scaled_kappa, scaled_spectra = kappa / scale, spectra / scale
        denominator = np.hypot(scaled_kappa, scaled_spectra)
        q, r = scaled_kappa / denominator, scaled_spectra / denominator
        a, b, c = q * q, q * r, r * r
        h = (
            1.0
            + 4.0 * np.prod(a, axis=1)
            - 4.0 * np.prod(c, axis=1)
            + 4.0
            * (
                b[:, 0] * b[:, 1] * (c[:, 2] - a[:, 2])
                + b[:, 0] * b[:, 2] * (c[:, 1] - a[:, 1])
                + b[:, 1] * b[:, 2] * (c[:, 0] - a[:, 0])
            )
        )
        values = np.prod(a * a, axis=1) * (h / 5.0) * jacobian
        if not np.all(np.isfinite(values)):
            raise ValueError("the exact Cauchy Gram matrix has nonfinite entries")
        gram = np.eye(len(samples))
        gram[left, right] = values
        gram[right, left] = values
        grams.append(gram)
    return grams
