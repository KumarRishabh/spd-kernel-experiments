"""Intrinsic acquisition optimization on the affine-invariant SPD manifold."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .geometry import (
    affine_invariant_distance,
    exp_map,
    inner_product,
    parallel_transport,
    project_eigenvalues,
    random_spd,
    symmetrize,
    tangent_norm,
)

Array = np.ndarray
ScalarFunction = Callable[[Array], float]
GradientFunction = Callable[[Array], Array]


@dataclass(frozen=True)
class OptimizerSettings:
    raw_samples: int = 256
    num_restarts: int = 5
    max_iterations: int = 50
    gradient_tolerance: float = 1e-4
    line_search_steps: int = 20
    initial_step_size: float = 1.0
    contraction: float = 0.5
    armijo: float = 1e-4
    max_geodesic_step: float = 2.5

    def validate(self) -> None:
        if self.raw_samples < self.num_restarts or self.num_restarts < 1:
            raise ValueError("expected raw_samples >= num_restarts >= 1")
        if self.max_iterations < 1 or self.line_search_steps < 1:
            raise ValueError("iteration limits must be positive")
        if not 0.0 < self.contraction < 1.0:
            raise ValueError("contraction must lie in (0, 1)")


@dataclass(frozen=True)
class OptimizerResult:
    point: Array
    acquisition: float
    total_function_evaluations: int


class _CountedFunction:
    def __init__(self, function: ScalarFunction):
        self.function = function
        self.evaluations = 0

    def __call__(self, point: Array) -> float:
        self.evaluations += 1
        value = float(self.function(point))
        if not math.isfinite(value):
            return -1e100
        return value


def _bounded_step(point: Array, direction: Array, step_size: float, maximum_norm: float) -> tuple[Array, float]:
    norm = tangent_norm(point, direction)
    effective_step = float(step_size)
    if norm * effective_step > maximum_norm:
        effective_step = maximum_norm / max(norm, 1e-15)
    return effective_step * direction, effective_step


def _conjugate_gradient(
    acquisition: _CountedFunction,
    start: Array,
    settings: OptimizerSettings,
    *,
    minimum_eigenvalue: float,
    maximum_eigenvalue: float,
    acquisition_gradient: GradientFunction,
) -> tuple[Array, float]:
    def objective(point: Array) -> float:
        return -acquisition(point)

    point = project_eigenvalues(start, minimum_eigenvalue, maximum_eigenvalue)
    objective_value = objective(point)

    def gradient_at(current: Array) -> Array:
        # The supplied derivative is Euclidean for the acquisition.  Convert
        # it to the AIRM gradient of the minimized negative acquisition.
        euclidean = symmetrize(np.asarray(acquisition_gradient(current), dtype=float))
        if not np.all(np.isfinite(euclidean)):
            raise FloatingPointError("non-finite analytic acquisition gradient")
        return -symmetrize(current @ euclidean @ current)

    gradient = gradient_at(point)
    direction = -gradient
    gradient_norm = tangent_norm(point, gradient)
    converged = gradient_norm <= settings.gradient_tolerance

    for _ in range(settings.max_iterations):
        if converged:
            return point, -objective_value
        slope = inner_product(point, gradient, direction)
        if slope >= 0.0:
            direction = -gradient
            slope = -gradient_norm**2

        accepted = False
        step_size = settings.initial_step_size
        candidate = point
        candidate_value = objective_value
        for _ in range(settings.line_search_steps):
            tangent_step, effective_step = _bounded_step(
                point, direction, step_size, settings.max_geodesic_step
            )
            try:
                trial = project_eigenvalues(
                    exp_map(point, tangent_step), minimum_eigenvalue, maximum_eigenvalue
                )
                trial_value = objective(trial)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                trial_value = 1e100
                trial = point
            if trial_value <= objective_value + settings.armijo * effective_step * slope:
                candidate = trial
                candidate_value = trial_value
                accepted = True
                break
            step_size *= settings.contraction
        if not accepted:
            return point, -objective_value

        new_gradient = gradient_at(candidate)
        transported_gradient = parallel_transport(point, candidate, gradient)
        transported_direction = parallel_transport(point, candidate, direction)
        difference = new_gradient - transported_gradient
        denominator = max(inner_product(point, gradient, gradient), 1e-20)
        beta = max(0.0, inner_product(candidate, new_gradient, difference) / denominator)
        new_direction = -new_gradient + beta * transported_direction
        if inner_product(candidate, new_gradient, new_direction) >= 0.0:
            new_direction = -new_gradient

        displacement = affine_invariant_distance(point, candidate)
        objective_change = abs(objective_value - candidate_value)
        point = candidate
        objective_value = candidate_value
        gradient = new_gradient
        direction = new_direction
        gradient_norm = tangent_norm(point, gradient)
        converged = gradient_norm <= settings.gradient_tolerance or (
            displacement <= 1e-10 and objective_change <= 1e-12
        )

    return point, -objective_value


def optimize_acquisition(
    acquisition: ScalarFunction,
    *,
    dimension: int,
    minimum_eigenvalue: float,
    maximum_eigenvalue: float,
    rng: np.random.Generator,
    settings: OptimizerSettings,
    acquisition_gradient: GradientFunction,
) -> OptimizerResult:
    """Maximize expected improvement using multistart Riemannian CG."""
    settings.validate()
    counted = _CountedFunction(acquisition)
    raw_points = np.asarray(
        [
            random_spd(dimension, minimum_eigenvalue, maximum_eigenvalue, rng)
            for _ in range(settings.raw_samples)
        ]
    )
    raw_values = np.asarray([counted(point) for point in raw_points])
    restart_indices = np.argsort(raw_values)[-settings.num_restarts :][::-1]
    best_point, best_value = None, -math.inf
    for raw_index in restart_indices:
        point, value = _conjugate_gradient(
            counted,
            raw_points[raw_index],
            settings,
            minimum_eigenvalue=minimum_eigenvalue,
            maximum_eigenvalue=maximum_eigenvalue,
            acquisition_gradient=acquisition_gradient,
        )
        if value > best_value:
            best_point, best_value = point, value
    if best_point is None:
        raise RuntimeError("Acquisition optimizer did not finish any starts")
    return OptimizerResult(best_point, best_value, counted.evaluations)
