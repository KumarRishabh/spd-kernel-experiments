"""One Gaussian marginal-likelihood fitting policy for every tuned BO kernel."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr

from .right_inverse import _factor


@dataclass(frozen=True)
class Fit:
    kernel: dict
    mean: float
    amplitude: float
    noise: float
    nll: float
    jitter: float
    branch: str
    converged: bool
    iterations: int
    starts: int
    objective_evaluations: int
    target_center: float = 0.
    target_scale: float = 1.


def parameter_branches(method, dimension):
    """Positive free parameters, physical bounds, starts, and fixed branch values."""
    length = ("ell", (.03, 30.), (.1, 1., 10.))
    if method == "beta_prime":
        branches = [(f"beta={beta}", {"beta": float(beta)}, []) for beta in range(1, dimension)]
        beta = ("beta", (dimension - 1 + 1e-4, 60.), (2. * dimension, 30.))
        return branches + [("continuous beta", {}, [beta])]
    if method == "heat_matern":
        nu = ("nu", (.5, 30.), (1.5, 5., 15.))
        return [("finite nu", {}, [nu, length]), ("heat: nu=infinity", {"nu": None}, [length])]
    if method == "cauchy":
        return [("Cauchy", {}, [("kappa", (.03, 30.), (.1, 1., 10.))])]
    if method == "log_euclidean":
        return [("Log-Euclidean", {}, [length])]
    raise ValueError(f"Unsupported tuning method: {method}")


@dataclass(eq=False, repr=False)
class Likelihood:
    geometry: object
    targets: np.ndarray
    fixed: dict
    names: tuple
    identity: np.ndarray
    ones: np.ndarray
    mean_bounds: tuple
    evaluations: int = field(default=0, init=False)

    def evaluate(self, vector, details=False):
        self.evaluations += 1
        amplitude, noise = np.exp(vector[:2])
        kernel = dict(self.fixed, **dict(zip(self.names, np.exp(vector[2:]))))
        if details:
            gram = self.geometry.gram(kernel)
        else:
            gram, partials = self.geometry.gram(kernel, True)
        lower, jitter = _factor(amplitude*gram+noise*self.identity)
        inv_ones = cho_solve((lower, True), self.ones, check_finite=False)
        mean = float(np.clip((inv_ones @ self.targets)/(self.ones @ inv_ones), *self.mean_bounds))
        residual = self.targets-mean
        weights = cho_solve((lower, True), residual, check_finite=False)
        nll = float(.5*residual @ weights + np.log(np.diag(lower)).sum() + .5*len(residual)*np.log(2*np.pi))
        if details:
            return dict(kernel=kernel, mean=mean, amplitude=float(amplitude), noise=float(noise), nll=nll, jitter=jitter)
        sensitivity = cho_solve((lower, True), self.identity, check_finite=False) - np.outer(weights, weights)
        gradient = [.5*amplitude*np.sum(sensitivity*gram), .5*noise*np.trace(sensitivity)]
        gradient.extend(.5*amplitude*np.sum(sensitivity*partials[name]) for name in self.names)
        return nll, np.asarray(gradient)

    def __call__(self, vector):
        try:
            value, gradient = self.evaluate(vector)
            if np.isfinite(value) and np.isfinite(gradient).all():
                return value, gradient
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError):
            pass
        return 1e100, np.zeros(len(vector))


def prepare_likelihood(geometry, targets, fixed, names):
    targets = np.asarray(targets, float)
    center, scale = float(targets.mean()), max(float(targets.std()), 1.)
    return Likelihood(geometry, targets, fixed, tuple(names), np.eye(len(targets)),
                      np.ones(len(targets)), (center-20*scale, center+20*scale))


def standardize_targets(targets):
    """Use observed data only; retain these units until the next GP refit."""
    targets = np.asarray(targets, float)
    center = float(targets.mean())
    scale = float(targets.std(ddof=1))
    if not np.isfinite(scale) or not np.isfinite(targets).all():
        raise ValueError("Targets must have finite variance")
    if scale < 1e-8:
        scale = 1.
    return (targets-center)/scale, center, scale


def fit_parameters(geometry, targets, previous=None, maxiter=200):
    targets, center, scale = standardize_targets(targets)
    variance = max(float(np.var(targets)), 1.)
    initial_noise = max(1e-4*variance, 1e-6)
    candidates, evaluations, attempted = [], 0, 0
    for branch, fixed, free in parameter_branches(geometry.method, geometry.dimension):
        names = tuple(spec[0] for spec in free)
        bounds = np.log([(1e-8, 1e8), (1e-8, 1e3), *(spec[1] for spec in free)])
        lower, upper = bounds.T
        objective = prepare_likelihood(geometry, targets, fixed, names)
        starts = [np.clip(np.log([variance, initial_noise, *values]), lower, upper)
                  for values in product(*(spec[2] for spec in free))]
        if previous is not None and previous.branch == branch:
            values = [previous.amplitude, previous.noise, *(previous.kernel[name] for name in names)]
            starts.append(np.clip(np.log(values), lower, upper))
        for start in starts:
            attempted += 1
            result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                              options=dict(maxiter=maxiter, ftol=1e-8))
            if np.isfinite(result.fun) and result.fun < 1e99:
                candidates.append((objective.evaluate(result.x, details=True), branch,
                                   bool(result.success), int(result.nit)))
        evaluations += objective.evaluations
    if not candidates:
        raise RuntimeError(f"All likelihood fits failed for {geometry.method}")
    detail, branch, converged, iterations = min(candidates, key=lambda row: row[0]["nll"])
    return Fit(**detail, branch=branch, converged=converged, iterations=iterations,
               starts=attempted, objective_evaluations=evaluations,
               target_center=center, target_scale=scale)


def fit_rf_parameters(geometry, targets, previous=None, maxiter=200):
    """Keep the Riemannian Matérn campaign's original likelihood starts."""
    normalized, center, scale = standardize_targets(targets)
    names = ("nu", "ell")
    bounds = np.log([(1e-8, 1e8), (1e-8, 1e3), (.5, 30.), (.03, 30.)])
    starts = [np.log([1., 1e-4, nu, ell]) for nu, ell in product((1.5, 5., 15.), (.1, 1., 10.))]
    if previous is not None:
        starts.append(np.log([previous.amplitude, previous.noise,
                              *(previous.kernel[name] for name in names)]))
    objective = prepare_likelihood(geometry, normalized, {}, names)
    candidates = []
    for start in starts:
        result = minimize(objective, np.clip(start, *bounds.T), jac=True, method="L-BFGS-B",
                          bounds=bounds, options=dict(maxiter=maxiter, ftol=1e-8))
        if np.isfinite(result.fun) and result.fun < 1e99:
            candidates.append((objective.evaluate(result.x, True), bool(result.success), int(result.nit)))
    if not candidates:
        raise RuntimeError("All real-SPD RF likelihood fits failed")
    detail, success, iterations = min(candidates, key=lambda row: row[0]["nll"])
    return Fit(**detail, branch="finite nu", converged=success, iterations=iterations,
               starts=len(starts), objective_evaluations=objective.evaluations,
               target_center=center, target_scale=scale)


def condition(geometry, targets, parameters):
    lower, _ = _factor(parameters.amplitude*geometry.gram(parameters.kernel) + parameters.noise*np.eye(len(targets)))
    normalized = (np.asarray(targets)-parameters.target_center)/parameters.target_scale
    weights = cho_solve((lower, True), normalized-parameters.mean, check_finite=False)
    return Posterior(geometry, parameters, lower, weights)


@dataclass(eq=False, repr=False)
class Posterior:
    geometry: object
    parameters: Fit
    lower: np.ndarray
    weights: np.ndarray
    cache: dict | None = field(default=None, init=False)

    def posterior(self, point, gradient=False):
        key, hp = np.asarray(point, float).tobytes(), self.parameters
        if self.cache is None or self.cache["key"] != key:
            cross = hp.amplitude*self.geometry.cross(point, hp.kernel)
            solved = solve_triangular(self.lower, cross, lower=True, check_finite=False)
            raw_variance = hp.target_scale**2*(hp.amplitude-float(solved @ solved))
            self.cache = dict(key=key, solved=solved,
                mean=float(hp.target_center+hp.target_scale*(hp.mean+cross @ self.weights)),
                raw_variance=raw_variance, variance=max(raw_variance, 1e-14*hp.target_scale**2), derivatives=None)
        state = self.cache
        if not gradient:
            return state["mean"], state["variance"]
        if state["derivatives"] is None:
            _, dk = self.geometry.cross(point, hp.kernel, True)
            mean_derivative = hp.target_scale*hp.amplitude*np.einsum("n,nij->ij", self.weights, dk)
            inverse_cross = solve_triangular(self.lower.T, state["solved"], lower=False, check_finite=False)
            variance_derivative = -2*hp.target_scale**2*hp.amplitude*np.einsum("n,nij->ij", inverse_cross, dk)
            if state["raw_variance"] <= 1e-14*hp.target_scale**2:
                variance_derivative[:] = 0.
            state["derivatives"] = mean_derivative, variance_derivative
        return state["mean"], state["variance"], *state["derivatives"]

    def ei(self, point, best, gradient=False):
        result = self.posterior(point, gradient)
        mean, variance = result[:2]
        sd = math.sqrt(variance)
        standardized = (best-mean)/sd
        cdf = float(ndtr(standardized))
        density = math.exp(-.5*standardized**2)/math.sqrt(2*math.pi)
        value = max((best-mean)*cdf+sd*density, 0.)
        if not gradient:
            return value
        derivative = -cdf*result[2]+density/(2*sd)*result[3]
        if value == 0:
            derivative[:] = 0.
        return value, (derivative+derivative.T)/2
