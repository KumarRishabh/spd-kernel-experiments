"""Prepared kernels and input derivatives for the matched all-tuned BO study.

The heat/Matérn and signed Cauchy kernels are complex-cone constructions
restricted to real SPD matrices. They are not real-SPD random-feature kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import gammaln, kve

def _logsinhc(x):
    u = np.abs(x)
    out = np.empty_like(u)
    small = u < 1e-3
    z2 = u[small] ** 2
    out[small] = z2 * (1 / 6 + z2 * (-1 / 180 + z2 / 2835))
    z = u[~small]
    out[~small] = z + np.log(-np.expm1(-2 * z)) - np.log(2 * z)
    return out

def spectral_jacobian(s, gradient=False):
    """Complex-cone Jacobian and its smooth log-spectrum derivative."""
    logj, derivative = np.zeros(s.shape[:-1]), np.zeros_like(s)
    for i in range(s.shape[-1]):
        for j in range(i + 1, s.shape[-1]):
            z = .5 * (s[..., i] - s[..., j])
            logj -= _logsinhc(z)
            if gradient:
                small = np.abs(z) < 1e-3
                slope = np.empty_like(z)
                slope[small] = z[small] * (1/3 + z[small]**2 * (-1/45 + 2*z[small]**2/945))
                slope[~small] = 1 / np.tanh(z[~small]) - 1 / z[~small]
                derivative[..., i] -= .5 * slope
                derivative[..., j] += .5 * slope
    return (np.exp(logj), derivative) if gradient else np.exp(logj)


@lru_cache(maxsize=8)
def cauchy_identity(dimension):
    matrix = np.zeros((dimension, dimension))
    for r in range(dimension):
        for j in range(dimension):
            if (r + j) % 2 == 0:
                matrix[r, j] = (-1)**((r+j)//2) * math.factorial(r+j) / math.factorial(j)
    return float(np.linalg.det(matrix))


def cauchy_radial(s, kappa, gradient=False):
    """Signed determinant/Vandermonde ratio, including coincident spectra.

    Newton divided differences of (1+t²)^-1 and its derivatives are evaluated
    using the poles ±i and complete homogeneous polynomials. No small spectral
    separations, absolute values, or eigenvalue jitter are introduced. Scaling
    by kappa cancels analytically against the identity normalization.
    """
    s = np.asarray(s, float)
    t, d = s / kappa, s.shape[-1]
    poles = 1 / (t - 1j)
    h = np.zeros((*t.shape[:-1], d), complex)
    h[..., 0] = 1
    product = np.ones(t.shape[:-1], complex)
    matrix = np.empty((*t.shape[:-1], d, d))
    if gradient:
        dh = np.zeros((*t.shape[:-1], d, d), complex)
        dp = np.zeros_like(t, dtype=complex)
        dm = np.empty((*t.shape[:-1], d, d, d))
    for j in range(d):
        u = poles[..., j]
        if gradient:
            du = np.zeros_like(t, dtype=complex)
            du[..., j] = -u*u
            dp = dp*u[..., None] + product[..., None]*du
        product = product*u
        for r in range(1, d):
            if gradient:
                dh[..., r, :] += du*h[..., r-1, None] + u[..., None]*dh[..., r-1, :]
            h[..., r] += u*h[..., r-1]
        for r in range(d):
            coefficient = (-1)**(r+j) * math.factorial(r)
            matrix[..., r, j] = coefficient*np.imag(product*h[..., r])
            if gradient:
                dm[..., r, j, :] = coefficient*np.imag(dp*h[..., r, None] + product[..., None]*dh[..., r, :])
    normalizer = cauchy_identity(d)
    radial = np.linalg.det(matrix) / normalizer
    if not gradient:
        return radial
    # Cofactors remain valid when the signed radial value crosses zero.
    cofactors = np.empty_like(matrix)
    for r in range(d):
        for j in range(d):
            minor = np.delete(np.delete(matrix, r, axis=-2), j, axis=-1)
            cofactors[..., r, j] = (-1)**(r+j)*np.linalg.det(minor)
    derivative = np.einsum("...ij,...ijk->...k", cofactors, dm) / (normalizer*kappa)
    return radial, derivative


def matern_radial(r2, nu, ell):
    """Matérn factor and derivative with respect to log length scale."""
    if nu is None:  # Exact heat branch, nu=infinity, not a finite proxy.
        value = np.exp(-r2/(2*ell*ell))
        return value, value*r2/(ell*ell)
    z = np.sqrt(2*nu*r2) / ell
    value, derivative = np.ones_like(z), np.zeros_like(z)
    small = (z < 1e-2) & (nu >= 4.)
    z2 = z[small]**2
    # The Bessel factors separately overflow near coincident inputs at large
    # nu. Their product has this finite local expansion, with O(z^6) error.
    value[small] = 1-z2/(4*(nu-1))+z2*z2/(32*(nu-1)*(nu-2))
    derivative[small] = z2/(2*(nu-1))-z2*z2/(8*(nu-1)*(nu-2))
    positive = (z > 0) & ~small
    zp = z[positive]
    bessel = kve(nu, zp)
    value[positive] = np.exp((1-nu)*np.log(2.) - gammaln(nu) + nu*np.log(zp) + np.log(bessel) - zp)
    derivative[positive] = value[positive]*zp*kve(nu-1, zp)/bessel
    return value, derivative


def spectral_kernel(s, method, parameters, gradient=False):
    r2 = np.sum(s*s, axis=-1)
    jacobian, jacobian_slope = spectral_jacobian(s, True)
    if method == "cauchy":
        if gradient:
            radial, slope = cauchy_radial(s, parameters["kappa"], True)
        else:
            return jacobian*cauchy_radial(s, parameters["kappa"])
    else:
        radial, length_derivative = matern_radial(r2, parameters["nu"], parameters["ell"])
        if not gradient:
            return jacobian*radial
        slope = -np.divide(length_derivative, r2, out=np.zeros_like(r2), where=r2 > 0)[..., None]*s
    value = jacobian*radial
    return value, jacobian[..., None]*(slope + radial[..., None]*jacobian_slope)


def symmetric_roots(points, power):
    eigenvalues, vectors = np.linalg.eigh(points)
    if np.any(eigenvalues <= 0):
        raise ValueError("Expected positive-definite matrices")
    return (vectors*eigenvalues[..., None, :]**power) @ vectors.swapaxes(-1, -2)


def matrix_logs(points):
    eigenvalues, vectors = np.linalg.eigh(points)
    if np.any(eigenvalues <= 0):
        raise ValueError("Expected positive-definite matrices")
    return (vectors*np.log(eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2)


def prepare_kernel(points, method):
    """Compute reusable geometry outside the data constructor."""
    points = np.asarray(points, float)
    if method == "beta_prime":
        logs = np.linalg.slogdet(points)[1]
        stein = np.linalg.slogdet((points[:, None]+points[None])/2)[1] - (logs[:, None]+logs[None])/2
        data = dict(logs=logs, stein=np.maximum(stein, 0.))
    elif method == "log_euclidean":
        logs = matrix_logs(points)
        data = dict(logs=logs, distances=np.sum((logs[:, None]-logs[None])**2, axis=(-1, -2)))
    elif method in ("heat_matern", "cauchy"):
        roots = symmetric_roots(points, -.5)
        relative = roots[None] @ points[:, None] @ roots[None]
        relative = (relative+relative.swapaxes(-1, -2))/2
        spectra = np.log(np.linalg.eigvalsh(relative))
        spectra[np.arange(len(points)), np.arange(len(points))] = 0.
        data = dict(roots=roots, spectra=spectra)
    else:
        raise ValueError(f"Unsupported GP kernel: {method}")
    return KernelGeometry(method, points, data)


@dataclass(eq=False, repr=False)
class KernelGeometry:
    method: str
    points: np.ndarray
    data: dict

    @property
    def dimension(self):
        return self.points.shape[-1]

    def gram(self, parameters, derivatives=False):
        method, data = self.method, self.data
        if method == "beta_prime":
            value = np.exp(-parameters["beta"]*data["stein"])
            partials = dict(beta=-parameters["beta"]*data["stein"]*value)
        elif method == "log_euclidean":
            value = np.exp(-data["distances"]/(2*parameters["ell"]**2))
            partials = dict(ell=value*data["distances"]/parameters["ell"]**2)
        elif method == "heat_matern":
            r2 = np.sum(data["spectra"]**2, axis=-1)
            jacobian = spectral_jacobian(data["spectra"])
            radial, ell_derivative = matern_radial(r2, parameters["nu"], parameters["ell"])
            value, partials = jacobian*radial, dict(ell=jacobian*ell_derivative)
            if derivatives and parameters["nu"] is not None:
                step = 1e-4
                plus = matern_radial(r2, parameters["nu"]*np.exp(step), parameters["ell"])[0]
                minus = matern_radial(r2, parameters["nu"]*np.exp(-step), parameters["ell"])[0]
                partials["nu"] = jacobian*(plus-minus)/(2*step)
        else:
            if derivatives:
                value, slope = spectral_kernel(data["spectra"], method, parameters, True)
                partials = dict(kappa=-np.sum(slope*data["spectra"], axis=-1))
                # J(s) is independent of kappa; remove its spectrum derivative.
                _, jacobian_slope = spectral_jacobian(data["spectra"], True)
                partials["kappa"] += value*np.sum(jacobian_slope*data["spectra"], axis=-1)
            else:
                value, partials = spectral_kernel(data["spectra"], method, parameters), {}
        value = (value+value.T)/2
        np.fill_diagonal(value, 1.)
        if not np.isfinite(value).all():
            raise FloatingPointError("Nonfinite kernel Gram matrix")
        if derivatives:
            for name, partial in partials.items():
                partials[name] = (partial+partial.T)/2
                np.fill_diagonal(partials[name], 0.)
            return value, partials
        return value

    def cross(self, point, parameters, gradient=False):
        method, data = self.method, self.data
        if method == "beta_prime":
            sums = point+self.points
            stein = np.linalg.slogdet(sums/2)[1] - (np.linalg.slogdet(point)[1]+data["logs"])/2
            value = np.exp(-parameters["beta"]*np.maximum(stein, 0.))
            if not gradient:
                return value
            slope = -parameters["beta"]*(np.linalg.inv(sums)-.5*np.linalg.inv(point))
            return value, value[:, None, None]*slope
        if method == "log_euclidean":
            eigenvalues, vectors = np.linalg.eigh(point)
            difference = (vectors*np.log(eigenvalues)) @ vectors.T - data["logs"]
            value = np.exp(-np.sum(difference*difference, axis=(-1, -2))/(2*parameters["ell"]**2))
            if not gradient:
                return value
            mid = (eigenvalues[:, None]+eigenvalues[None])/2
            delta = (eigenvalues[:, None]-eigenvalues[None])/(2*mid)
            factors = np.ones_like(delta)
            mask = np.abs(delta) > 1e-7
            factors[mask] = np.arctanh(delta[mask])/delta[mask]
            factors /= mid
            slope = vectors @ ((vectors.T @ difference @ vectors)*factors) @ vectors.T
            return value, -value[:, None, None]*slope/parameters["ell"]**2
        relative = data["roots"] @ point @ data["roots"]
        eigenvalues, vectors = np.linalg.eigh((relative+relative.swapaxes(-1, -2))/2)
        s = np.log(eigenvalues)
        result = spectral_kernel(s, method, parameters, gradient)
        if not gradient:
            return result
        value, slope = result
        weights = data["roots"] @ vectors
        derivative = (weights*(slope/eigenvalues)[:, None, :]) @ weights.swapaxes(-1, -2)
        return value, (derivative+derivative.swapaxes(-1, -2))/2
