"""One paired BO or random-search trial, including fresh objective evaluations."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ..run_io import write_json
from .acquisition import prepare_acquisition
from .benchmarks import EmbeddedBenchmark, make_low_dimensional_benchmarks
from .geometry import random_spd
from .gp import condition, fit_parameters, fit_rf_parameters
from .inputs import (
    MAXIMUM_EIGENVALUE, MINIMUM_EIGENVALUE, REFIT_INTERVAL, SPECTRAL_METHOD, TRIAL_TIMEOUT_SECONDS,
    condition_name, make_initial, save_observations,
)
from .kernels import prepare_kernel
from .optimizer import OptimizerSettings, optimize_acquisition
from .rf_kernels import prepare_bank, prepare_geometry as prepare_rf_geometry
from .right_inverse import SpdRightInverse, project_spd
from .spectrum import OrderedSpectrumGeometry

RF_METHOD = "borovitskiy_matern"


@dataclass(frozen=True)
class Trial:
    destination: Path
    dimension: int
    objective: str
    method: str
    trial: int
    seed: int
    evaluations: int
    features: int
    feature_seed: int
    fit_maxiter: int
    optimizer: OptimizerSettings

    @property
    def key(self):
        return condition_name(self.dimension, self.objective), self.method, self.trial


def _propose(spec, observations, targets, projection, parameters, step, rng, bank):
    latent = project_spd(observations, projection)
    started = time.perf_counter()
    if bank is None:
        geometry = (
            OrderedSpectrumGeometry(latent) if spec.method == SPECTRAL_METHOD
            else prepare_kernel(latent, spec.method)
        )
        fit = fit_parameters
    else:
        geometry = prepare_rf_geometry(latent, spec.method, bank)
        started = time.perf_counter()
        fit = fit_rf_parameters
    fit_seconds = 0.
    if step % REFIT_INTERVAL == 0:
        parameters = fit(geometry, targets, parameters, spec.fit_maxiter)
        fit_seconds = time.perf_counter() - started
    model = condition(geometry, targets, parameters)
    inverse = SpdRightInverse.fit(observations, projection, MINIMUM_EIGENVALUE, MAXIMUM_EIGENVALUE)
    acquisition = prepare_acquisition(model, float(targets.min()), inverse, latent)
    started = time.perf_counter()
    if bank is not None:
        # Precompute these features in batches while leaving the solver's RNG untouched.
        clone = np.random.default_rng()
        clone.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
        raw = np.array([
            random_spd(spec.dimension, MINIMUM_EIGENVALUE, MAXIMUM_EIGENVALUE, clone)
            for _ in range(spec.optimizer.raw_samples)
        ])
        geometry.prime_raw_candidates(raw, parameters.kernel)
    proposal = optimize_acquisition(
        acquisition,
        dimension=spec.dimension,
        minimum_eigenvalue=MINIMUM_EIGENVALUE,
        maximum_eigenvalue=MAXIMUM_EIGENVALUE,
        rng=rng,
        settings=spec.optimizer,
        acquisition_gradient=acquisition.gradient,
    )
    acquisition_seconds = time.perf_counter() - started
    if proposal.acquisition < 0 or not acquisition.valid(proposal.point):
        raise RuntimeError("No feasible distinct expected-improvement proposal")
    candidate = inverse.reconstruct(proposal.point)
    np.testing.assert_allclose(projection.T @ candidate @ projection, proposal.point,
                               rtol=2e-10, atol=2e-10)
    minimum_gram = float(np.linalg.eigvalsh(geometry.gram(parameters.kernel)).min())
    if minimum_gram < -1e-8:
        raise FloatingPointError("Materially indefinite kernel Gram matrix")
    diagnostics = dict(
        fit_seconds=fit_seconds,
        acquisition_seconds=acquisition_seconds,
        gram_min_eigenvalue=minimum_gram,
        acquisition_value=proposal.acquisition,
        acquisition_evaluations=proposal.total_function_evaluations,
        acquisition_gradient_calls=acquisition.gradient_calls,
    )
    if spec.method == SPECTRAL_METHOD:
        diagnostics["collision_generalized_gradient_calls"] = geometry.collision_gradient_calls
    return candidate, parameters, diagnostics


def run_trial(spec: Trial):
    with threadpool_limits(limits=1):
        return _run_trial(spec)


def _run_trial(spec: Trial):
    spec.destination.mkdir(parents=True, exist_ok=True)
    condition_key, method, trial = spec.key
    observations, targets, projection = make_initial(
        spec.dimension, spec.objective, trial, spec.seed,
    )
    benchmark = EmbeddedBenchmark(
        make_low_dimensional_benchmarks(spec.dimension)[spec.objective], projection,
    )
    stream = 30 if method == "random" else 2
    rng = np.random.default_rng(np.random.SeedSequence([spec.seed, 0, trial, stream]))
    bank = None
    if method == RF_METHOD:
        bank_seed = int(np.random.SeedSequence([spec.feature_seed, trial]).generate_state(1)[0])
        bank = prepare_bank(spec.dimension, spec.features, bank_seed)
    parameters = None
    initial_best = float(targets.min())
    traces = [dict(step=0, value=None, best_value=initial_best)]
    started = time.perf_counter()
    for step in range(spec.evaluations):
        if time.perf_counter() - started > TRIAL_TIMEOUT_SECONDS:
            raise TimeoutError(f"{spec.key} exceeded its trial time limit")
        iteration_started = time.perf_counter()
        if method == "random":
            candidate = random_spd(observations.shape[-1], MINIMUM_EIGENVALUE, MAXIMUM_EIGENVALUE, rng)
            diagnostics = {}
        else:
            candidate, parameters, diagnostics = _propose(
                spec, observations, targets, projection, parameters, step, rng, bank,
            )
            if step % REFIT_INTERVAL == 0:
                diagnostics["fit"] = asdict(parameters)
        eigenvalues = np.linalg.eigvalsh(candidate)
        if (eigenvalues.min() < MINIMUM_EIGENVALUE - 1e-9
                or eigenvalues.max() > MAXIMUM_EIGENVALUE + 1e-9):
            raise FloatingPointError("BO candidate lies outside the bounded SPD domain")
        value = benchmark(candidate)
        observations = np.concatenate([observations, candidate[None]])
        targets = np.r_[targets, value]
        traces.append(dict(
            step=step + 1,
            best_value=float(targets.min()),
            value=value,
            **diagnostics,
            iteration_seconds=time.perf_counter() - iteration_started,
        ))
    result = dict(
        condition=condition_key,
        method=method,
        trial=trial,
        steps=spec.evaluations,
        initial_best=initial_best,
        final_best=traces[-1]["best_value"],
        elapsed_seconds=time.perf_counter() - started,
    )
    write_json(spec.destination / "trace.json", traces)
    save_observations(spec.destination / "observations.npz", observations, targets, projection)
    write_json(spec.destination / "result.json", result)
    return result
