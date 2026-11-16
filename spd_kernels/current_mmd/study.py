"""Paired Monte Carlo power study and process-CPU benchmark for Figure 2."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from hashlib import sha256
from importlib import import_module
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix

from spd_kernels.run_io import environment, read_json, sha256_file, write_json
from . import THREAD_SETTINGS
from .kernels import (
    beta_prime_gram_bank,
    cauchy_gram_bank,
    heat_gram_bank,
    linear_mmd_statistics_from_gram,
    sample_spd_eigenvalue_model,
)
from .matern import MaternBank, sample_draws

NAMES = {
    "max_cauchy": "Gamma",
    "max_beta_prime": "Stein",
    "max_complex_heat": "Complex heat",
    "max_borovitsky": "Real Matérn",
}
MATERN = "max_borovitsky"
CLOSED_FORM_BANKS = {
    "max_cauchy": cauchy_gram_bank,
    "max_beta_prime": beta_prime_gram_bank,
    "max_complex_heat": heat_gram_bank,
}


def design(smoke=False):
    """Preserve the matched grids, scale indices and ordering of the two campaigns."""
    stages = {
        "near_null": {"r_values": [round(.995 + .001*i, 12) for i in range(11)],
                      "r_indices": list(range(11)), "repeats": 2000},
        "broad": {"r_values": [round(.95 + .01*i, 12) for i in range(11) if i != 5],
                  "r_indices": [i for i in range(11) if i != 5], "repeats": 200},
    }
    if smoke:
        stages = {
            "near_null": {"r_values": [.995, 1., 1.005], "r_indices": [0, 5, 10], "repeats": 1},
            "broad": {"r_values": [.95, 1.05], "r_indices": [0, 10], "repeats": 1},
        }
    return {
        "smoke": smoke, "dimension": 3, "sample_size": 8 if smoke else 30,
        "permutations": 19 if smoke else 499, "alpha": .05, "chunk_size": 1 if smoke else 50,
        "seed_base": 20260829, "seed_rule": "seed_base + 10000*r_index + chunk_index",
        "matern_pairs": 32 if smoke else 3000,
        "stages": stages,
        "grids": {
            "max_cauchy": [2.0**x for x in (-1, -2/3, -1/3, 0, .25, .5, .75, 1)],
            "max_beta_prime": [2.1, 2.25, 2.5, 3., 4., 6., 8., 12.],
            "max_complex_heat": [.125, .25, .5, 1., math.sqrt(2), 2., 4., 8.],
            MATERN: [
                {"nu": nu, "lengthscale": length, "feature_seed": 20267829 + 5*i + j}
                for i, nu in enumerate((.5, 1., 1.5, 2., 3., 5., "inf"))
                for j, length in enumerate((.25, .5, 1., 2., 4.))
            ],
        },
        "source_sha256": {
            p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if p.name != "plot.py"
        },
    }


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sample_trial(rng, r, spec):
    n = spec["sample_size"]
    dimension = spec["dimension"]
    x = sample_spd_eigenvalue_model(n, dimension, 30., 31., rng)
    y = sample_spd_eigenvalue_model(n, dimension, 30.*r, 30.*r+1., rng)
    labels = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    labelings = np.empty((spec["permutations"] + 1, 2*n), dtype=int)
    for i in range(spec["permutations"]):
        labelings[i] = rng.permutation(labels)
    labelings[-1] = labels
    return np.concatenate([x, y]), labelings


def linear_contrasts(labelings, n):
    """Encode the four signed Gram entries in each term of Equation (41)."""
    left, right = np.triu_indices(2*n, 1)
    lookup = np.zeros((2*n, 2*n), dtype=int)
    lookup[left, right] = lookup[right, left] = np.arange(len(left))
    count = len(labelings)
    x = np.nonzero(labelings == 0)[1].reshape(count, n)
    y = np.nonzero(labelings == 1)[1].reshape(count, n)
    pairs = n // 2
    x_left, x_right = x[:, :2*pairs:2], x[:, 1:2*pairs:2]
    y_left, y_right = y[:, :2*pairs:2], y[:, 1:2*pairs:2]
    row = np.r_[lookup[x_left, x_right].ravel(), lookup[y_left, y_right].ravel(),
                lookup[x_left, y_right].ravel(), lookup[x_right, y_left].ravel()]
    column = np.tile(np.repeat(np.arange(count), pairs), 4)
    values = np.repeat([1., 1., -1., -1.], count*pairs) / pairs
    return coo_matrix((values, (row, column)), shape=(len(left), count)).tocsr()


def permutation_p_value(statistics):
    return float((1 + np.count_nonzero(statistics[:-1] >= statistics[-1])) / len(statistics))


def evaluate(family, samples, labelings, spec, matern, *, audit=False):
    started = time.perf_counter_ns()
    params = spec["grids"][family]
    if family == MATERN:
        bank = list(matern.grams(samples))
    else:
        bank = CLOSED_FORM_BANKS[family](samples, params)
    bank_done = time.perf_counter_ns()
    n = spec["sample_size"]
    contrasts = linear_contrasts(labelings, n)
    left, right = np.triu_indices(2*n, 1)
    triangle = np.array([gram[left, right] for gram in bank])
    member_statistics = np.asarray(contrasts.T @ triangle.T).T
    maxima = np.max(member_statistics, axis=0)
    if not np.all(np.isfinite(maxima)):
        raise FloatingPointError(f"Nonfinite {family} permutation statistic")
    p = permutation_p_value(maxima)
    critical = float(np.quantile(maxima[:-1], .95))
    ended = time.perf_counter_ns()
    audit_error = 0.
    if audit:
        direct = np.max([linear_mmd_statistics_from_gram(gram, labelings, n, n) for gram in bank], axis=0)
        audit_error = float(np.max(np.abs(direct - maxima)))
        scale = max(float(np.max(np.abs(gram))) for gram in bank)
        np.testing.assert_allclose(maxima, direct, rtol=2e-10, atol=scale*3e-13)
        if p != permutation_p_value(direct):
            raise ValueError(f"Sparse and direct permutation p-values differ for {family}")
    return {
        "kernel": family, "p_value": p, "reject": int(p <= spec["alpha"]),
        "statistic": float(maxima[-1]), "threshold": critical,
        "selected_index": int(np.argmax(member_statistics[:, -1])),
        "kernel_bank_seconds": (bank_done - started) / 1e9,
        "calibration_seconds": (ended - bank_done) / 1e9,
        "elapsed_seconds": (ended - started) / 1e9, "calibration_audit_error": audit_error,
    }


def prepare_draws(output, spec):
    directory = output / "fixed_matern"
    directory.mkdir(exist_ok=True)
    marker = directory / "setup.json"
    if marker.exists():
        setup = read_json(marker)
        if any(sha256_file(directory/name) != value for name, value in setup["array_hashes"].items()):
            raise ValueError("Fixed Matérn draw cache checksum mismatch")
        return setup
    # Keep third-party imports outside benchmark timings.
    import_module("geometric_kernels.spaces")
    import_module("geometric_kernels.feature_maps.probability_densities")
    cpu_start, elapsed_start = time.process_time_ns(), time.perf_counter_ns()
    phases, exponents = sample_draws(spec["grids"][MATERN], spec["matern_pairs"])
    np.save(directory / "phases.npy", phases)
    np.save(directory / "exponents.npy", exponents)
    setup = {
        "process_cpu_seconds": (time.process_time_ns() - cpu_start) / 1e9,
        "setup_seconds": (time.perf_counter_ns() - elapsed_start) / 1e9,
        "array_hashes": {name: sha256_file(directory/name) for name in ("phases.npy", "exponents.npy")},
        "settings": len(spec["grids"][MATERN]), "pairs_per_setting": spec["matern_pairs"],
    }
    write_json(marker, setup)
    return setup


def run_chunk(job):
    """Finish one seeded chunk or validate and reuse its atomic CSV checkpoint."""
    output, spec, stage, r, r_index, chunk = job
    path = output / "chunks" / f"{stage}_r_{r_index:03d}_chunk_{chunk:03d}.csv"
    marker = path.with_suffix(".json")
    if marker.exists():
        if sha256_file(path) != read_json(marker)["csv_sha256"]:
            raise ValueError(f"Invalid MMD checkpoint checksum: {path}")
        return path

    seed = spec["seed_base"] + 10_000*r_index + chunk
    rng = np.random.default_rng(seed)
    matern = MaternBank(output / "fixed_matern")
    rows = []
    families = list(NAMES)
    for rep in range(spec["chunk_size"]):
        samples, labelings = sample_trial(rng, r, spec)
        trial = {
            "stage": stage, "r": r, "chunk_seed": seed, "repetition": rep,
            "samples_sha256": sha256(samples.tobytes()).hexdigest(),
            "labelings_sha256": sha256(labelings.tobytes()).hexdigest(),
        }
        offset = rep % len(families)
        for family in families[offset:] + families[:offset]:
            started = time.process_time_ns()
            result = evaluate(family, samples, labelings, spec, matern)
            cpu_seconds = (time.process_time_ns() - started) / 1e9
            if rep == 0:
                audit = evaluate(family, samples, labelings, spec, matern, audit=True)
                if result["p_value"] != audit["p_value"]:
                    raise ValueError(f"Timed and audited p-values differ for {family} at seed {seed}")
                result["calibration_audit_error"] = audit["calibration_audit_error"]
            rows.append(dict(trial, **result, process_cpu_seconds=cpu_seconds))
    write_csv(path, rows)
    write_json(marker, {"csv_sha256": sha256_file(path)})
    return path


def jobs_for(output, spec):
    for stage, settings in spec["stages"].items():
        chunks, remainder = divmod(settings["repeats"], spec["chunk_size"])
        if remainder:
            raise ValueError("The chunk size must divide the number of replications")
        for r, r_index in zip(settings["r_values"], settings["r_indices"], strict=True):
            for chunk in range(chunks):
                yield output, spec, stage, r, r_index, chunk


def wilson(rejects, trials):
    z = 1.959963984540054
    p = rejects / trials
    denominator = 1 + z*z/trials
    center = (p + z*z/(2*trials)) / denominator
    radius = z*math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / denominator
    return max(0., center - radius), min(1., center + radius)


def summarize(rows, spec):
    by_point, by_scope = defaultdict(list), defaultdict(list)
    for row in rows:
        stage, family = row["stage"], row["kernel"]
        by_point[stage, family, float(row["r"])].append(row)
        by_scope[stage, family].append(row)
        by_scope["full", family].append(row)
    observed, timings = [], []
    for (stage, family, r), group in sorted(by_point.items()):
        n = len(group)
        distinct = {(row["chunk_seed"], row["repetition"]) for row in group}
        if len(distinct) != n or n != spec["stages"][stage]["repeats"]:
            raise ValueError(f"Incomplete or duplicate trials at {stage}/{family}/{r}")
        k = sum(int(row["reject"]) for row in group)
        low, high = wilson(k, n)
        observed.append(dict(kernel=family, r=r, trials=n, rejects=k, rejection_rate=k/n,
                             wilson_low=low, wilson_high=high, source=f"fresh:{stage}"))
    timing_names = ("process_cpu_seconds", "elapsed_seconds", "kernel_bank_seconds", "calibration_seconds")
    for (scope, family), group in sorted(by_scope.items()):
        times = {name: math.fsum(float(row[name]) for row in group) for name in timing_names}
        times["aggregate_test_seconds"] = times.pop("elapsed_seconds")
        timings.append(dict(scope=scope, kernel=NAMES[family], grid_size=len(spec["grids"][family]),
                            tests=len(group), **times))
    return sorted(observed, key=lambda row: (row["kernel"], row["r"])), timings


def run(output, *, smoke=False, resume=False, workers=1):
    """Recompute all four families and keep only same-design checkpoints."""
    if workers < 1:
        raise ValueError("workers must be positive")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".mmd.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another MMD run is writing to {output}") from exc
        return _run(output, design(smoke), workers)


def _run(output, spec, workers):
    runtime = environment(("numpy", "scipy", "geometric-kernels"))
    runtime.update(workers=workers, thread_limits={name: os.environ.get(name) for name in THREAD_SETTINGS})
    for name, value in (("design.json", spec), ("environment.json", runtime)):
        path = output / name
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"MMD resume metadata changed: {name}")
        elif (output / "chunks").exists():
            raise ValueError(f"MMD checkpoint is missing {name}")
        else:
            write_json(path, value)
    (output / "chunks").mkdir(exist_ok=True)
    setup = prepare_draws(output, spec)
    jobs = list(jobs_for(output, spec))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        paths = list(executor.map(run_chunk, jobs))
    rows = [row for path in paths for row in read_csv(path)]
    observed, timings = summarize(rows, spec)
    write_csv(output / "repetitions.csv", rows)
    write_csv(output / "observed_power_rates.csv", observed)
    write_csv(output / "runtime_summary.csv", timings)
    write_json(output / "completion.json", {
        "mode": "smoke" if spec["smoke"] else "full", "datasets": len(rows)//len(NAMES),
        "family_tests": len(rows), "observed_points": len(observed),
        "maximum_direct_calibration_error": max(float(row["calibration_audit_error"]) for row in rows),
        "fixed_draw_setup_process_cpu_seconds": setup["process_cpu_seconds"],
    })
    return observed
