"""Ordered log-eigenvalues and distances for the spectral Gaussian kernel."""

import numpy as np


def log_spectrum(X: np.ndarray) -> np.ndarray:
    """Return descending log-eigenvalues, shape (n_samples, matrix_dimension).

    Inputs must be a nonempty batch of finite real symmetric positive definite
    matrices. Small floating-point asymmetry is symmetrized; materially
    asymmetric or nonpositive matrices are rejected rather than silently
    changing their spectrum through clipping or a data-dependent ridge.
    """
    if np.iscomplexobj(X):
        raise ValueError("X must contain real SPD matrices")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[0] == 0 or X.shape[1] == 0 or X.shape[1] != X.shape[2]:
        raise ValueError("X must have nonempty shape (n_samples, p, p)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    transpose = X.swapaxes(-1, -2)
    scale = np.max(np.abs(X), axis=(-2, -1))
    asymmetry = np.max(np.abs(X - transpose), axis=(-2, -1))
    if np.any(asymmetry > 1e-10 * scale):
        raise ValueError("X must contain symmetric matrices")
    # Half each term before addition to avoid overflow for very large SPD data.
    eigenvalues = np.linalg.eigvalsh(0.5 * X + 0.5 * transpose)
    if not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues <= 0):
        raise ValueError("X must contain positive definite matrices")
    return np.log(eigenvalues[:, ::-1])


def squared_distances_from_features(Z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances without cancellation of large norm terms.

    Useful when a BO loop or a training-only bandwidth search caches spectra.
    The coordinate loop needs O(n*m) working memory instead of O(n*m*p).
    """
    if np.iscomplexobj(Z) or np.iscomplexobj(W):
        raise ValueError("Feature arrays must be real")
    Z = np.asarray(Z, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    if Z.ndim != 2 or W.ndim != 2 or Z.shape[1] != W.shape[1] or Z.shape[1] == 0:
        raise ValueError("Feature arrays must be two-dimensional with matching nonzero widths")
    if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(W)):
        raise ValueError("Feature arrays must contain only finite values")
    result = np.zeros((len(Z), len(W)), dtype=np.float64)
    for coordinate in range(Z.shape[1]):
        delta = Z[:, coordinate, None] - W[None, :, coordinate]
        result += delta * delta
    if not np.all(np.isfinite(result)):
        raise ValueError("Squared feature distances overflowed")
    return result
