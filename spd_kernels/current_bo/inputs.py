"""Paper settings and shared seeded initial designs."""

from pathlib import Path

import numpy as np

from .benchmarks import EmbeddedBenchmark, make_low_dimensional_benchmarks
from .geometry import random_spd
from .optimizer import OptimizerSettings
from .right_inverse import random_grassmann

DIMENSIONS = (3, 5)
OBJECTIVES = ("spectral_ackley", "rosenbrock_shifted", "styblinski_tang")
SPECTRAL_METHOD = "ordered_log_spectrum"
METHODS = ("beta_prime", "heat_matern", "cauchy", "random", "log_euclidean", "borovitskiy_matern",
           SPECTRAL_METHOD)
AMBIENT_DIMENSION = 10
MINIMUM_EIGENVALUE = .001
MAXIMUM_EIGENVALUE = 5.
INITIAL_POINTS = 5
PAPER_TRIALS = 20
PAPER_EVALUATIONS = 40
REFIT_INTERVAL = 10
TRIAL_TIMEOUT_SECONDS = 1800.
PAPER_FEATURES = 2048
FIT_MAXITER = 200
DESIGN_SEED = 192020
FEATURE_SEED = 431

OPTIMIZER = OptimizerSettings()


def condition_name(dimension: int, objective: str) -> str:
    return f"hd_spd{dimension}_true_{objective}"


def make_initial(dimension: int, objective: str, trial: int, seed: int):
    # The original campaigns launched each objective separately, so its seed index is zero.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, trial, 0]))
    projection = random_grassmann(AMBIENT_DIMENSION, dimension, rng)
    observations = np.array([
        random_spd(AMBIENT_DIMENSION, MINIMUM_EIGENVALUE, MAXIMUM_EIGENVALUE, rng)
        for _ in range(INITIAL_POINTS)
    ])
    benchmark = EmbeddedBenchmark(make_low_dimensional_benchmarks(dimension)[objective], projection)
    values = np.array([benchmark(point) for point in observations])
    return observations, values, projection


def save_observations(path: Path, observations, values, projection) -> None:
    # A finished result is always written after this file has been atomically committed.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, observations=observations, values=values, projection=projection)
    temporary.replace(path)
