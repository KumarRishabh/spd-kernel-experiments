"""The Table 1 kernels and their training-dependent bandwidths."""
import numpy as np

from ..spectrum import log_spectrum, squared_distances_from_features


def matrix_log(x):
    """Apply the logarithm to a batch of symmetric positive eigenvalues."""
    values, vectors = np.linalg.eigh((x + np.swapaxes(x, -1, -2)) / 2)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Matrix logarithms require finite SPD inputs")
    return (vectors * np.log(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def logdet(x):
    sign, value = np.linalg.slogdet(x)
    if not np.all((sign > 0) & np.isfinite(value)):
        raise ValueError("Expected finite SPD inputs")
    return value


def stein_divergence(x, y):
    """D(X,Y) = logdet((X+Y)/2) - (logdet(X)+logdet(Y))/2."""
    dx, dy = logdet(x), logdet(y)
    return np.array([logdet((a + y) / 2) - (dx[i] + dy) / 2
                     for i, a in enumerate(x)])


def log_volume(x):
    return logdet(x) / x.shape[-1]


def kernel_matrix(x, y, family, *, beta=1.0, length_scale=1.0):
    """Return the rectangular Gram matrix K(X_i,Y_j) with fixed parameters."""
    if family == "beta_prime":
        # beta is the Stein exponent, twice the manuscript's alpha in Eq. (35).
        return np.exp(-beta * stein_divergence(x, y))
    if family == "scale_shape":
        vx, vy = log_volume(x), log_volume(y)
        zx = x * np.exp(-vx)[:, None, None]
        zy = y * np.exp(-vy)[:, None, None]
        return np.exp(-beta * stein_divergence(zx, zy)
                      - 0.5 * ((vx[:, None] - vy[None, :]) / length_scale)**2)
    if family not in {"log_inner", "log_euclidean"}:
        raise ValueError(f"Unknown BCI kernel: {family}")
    a = matrix_log(x).reshape(len(x), -1)
    b = matrix_log(y).reshape(len(y), -1)
    inner = a @ b.T
    if family == "log_inner":
        return inner
    squared_distance = np.sum(a*a, axis=1)[:, None] + np.sum(b*b, axis=1)[None, :] - 2*inner
    return np.exp(-np.maximum(squared_distance, 0) / length_scale**2)


def fit_kernel_settings(train, family, settings):
    """Estimate median bandwidths using the current training subset only."""
    params = dict(settings)
    mode = params.pop("scale_mode", "fixed")
    if params.pop("beta_mode", "fixed") == "dimension_offset":
        params["beta"] += train.shape[-1] - 1
    if mode == "fixed":
        return params

    i, j = np.triu_indices(len(train), 1)
    if family == "beta_prime":
        values = stein_divergence(train, train)[i, j]
        key, exponent = "beta", -1
    elif family == "scale_shape":
        volumes = log_volume(train)
        values = np.abs(volumes[i] - volumes[j])
        key, exponent = "length_scale", 1
    elif family == "log_euclidean":
        logs = matrix_log(train)
        values = np.sum((logs[i] - logs[j])**2, axis=(1, 2))
        key, exponent = "length_scale", 0.5
    else:
        raise ValueError(f"No median bandwidth for {family}")
    positive = values[np.isfinite(values) & (values > 1e-12)]
    median = float(np.median(positive)) if len(positive) else 1.0
    params[key] *= median**exponent
    return params


def normalized_gram(train, test, family, settings):
    """Reuse the fitted bandwidth for the training, cross and self-Grams."""
    if family == "ordered_log_spectrum":
        return spectrum_grams(train, test, settings)

    params = fit_kernel_settings(train, family, settings)
    gram = kernel_matrix(train, train, family, **params)
    cross = kernel_matrix(test, train, family, **params)
    self_test = np.array([
        kernel_matrix(x[None], x[None], family, **params)[0, 0] for x in test
    ])
    d = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    e = np.sqrt(np.maximum(self_test, 1e-12))
    gram /= d[:, None] * d[None, :]
    cross /= e[:, None] * d[None, :]
    if not np.all(np.isfinite(gram)) or not np.all(np.isfinite(cross)):
        raise FloatingPointError("Nonfinite kernel values")
    return gram, cross


def spectrum_grams(train, test, settings):
    """Fit the spectral bandwidth on training distances and reuse it for the cross-Gram."""
    features = log_spectrum(train)
    squared = squared_distances_from_features(features, features)
    length = float(settings["length_scale"])
    mode = settings.get("scale_mode", "fixed")
    if mode == "median":
        upper = squared[np.triu_indices(len(squared), 1)]
        positive = upper[np.isfinite(upper) & (upper > 1e-12)]
        median_squared = float(np.median(positive)) if len(positive) else 1.0
        length *= np.sqrt(median_squared)
    elif mode != "fixed":
        raise ValueError(f"Unknown bandwidth scale mode: {mode}")
    cross_squared = squared_distances_from_features(log_spectrum(test), features)
    return np.exp(-squared / length**2), np.exp(-cross_squared / length**2)
