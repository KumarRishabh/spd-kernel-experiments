"""Run or resume the paired Figure 3 campaign."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time

from ..run_io import environment, read_json, sha256_file, write_json
from .inputs import (
    DESIGN_SEED, DIMENSIONS, FEATURE_SEED, FIT_MAXITER, INITIAL_POINTS, METHODS,
    OBJECTIVES, OPTIMIZER, PAPER_EVALUATIONS, PAPER_FEATURES, PAPER_TRIALS,
    REFIT_INTERVAL, condition_name,
)
from .trial import Trial, run_trial


def _run_campaign(output: Path, config: dict, tasks: list[Trial], workers: int):
    config_path = output / "config.json"
    if config_path.exists():
        existing = read_json(config_path)
        if existing != config:
            changed = sorted(key for key in config if config[key] != existing.get(key))
            raise ValueError(f"BO resume requires the same recipe and environment. Changed: {changed}")
    else:
        write_json(config_path, config)

    results, pending = [], []
    for task in tasks:
        destination = task.destination
        result_path = destination / "result.json"
        if result_path.is_file():
            result = read_json(result_path)
            identity = (result["condition"], result["method"], result["trial"])
            if (identity != task.key or result["steps"] != task.evaluations
                    or not (destination / "observations.npz").is_file()):
                raise ValueError(f"Invalid completed BO trial at {destination}")
            results.append(result)
        else:
            if destination.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                interrupted = output / "interrupted" / destination.relative_to(output / "runs")
                interrupted = interrupted.with_name(f"{interrupted.name}_{stamp}")
                interrupted.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(interrupted)
            pending.append(task)

    def status(state: str, **details):
        write_json(output / "status.json", dict(
            state=state, completed=len(results), total=len(tasks), **details,
        ))

    started = time.perf_counter()
    status("running")
    try:
        if workers == 1:
            for result in map(run_trial, pending):
                results.append(result)
                status("running")
        elif pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_trial, task) for task in pending]
                for future in as_completed(futures):
                    results.append(future.result())
                    status("running")
    except Exception as exc:
        status("failed", error=str(exc))
        raise

    results.sort(key=lambda row: (row["condition"], row["method"], row["trial"]))
    write_json(output / "results.json", results)
    status("completed", fresh=len(pending), resumed=len(tasks) - len(pending),
           elapsed_seconds=time.perf_counter() - started)
    return config, results


def run_campaign(output: Path, *, smoke=False, workers=8, resume=False):
    if workers < 1:
        raise ValueError("BO workers must be positive")
    trial_count = 1 if smoke else PAPER_TRIALS
    evaluations = 1 if smoke else PAPER_EVALUATIONS
    features = 8 if smoke else PAPER_FEATURES
    fit_maxiter = 2 if smoke else FIT_MAXITER
    optimizer = (
        replace(OPTIMIZER, raw_samples=4, num_restarts=1, max_iterations=1, line_search_steps=3)
        if smoke else OPTIMIZER
    )
    package = Path(__file__).resolve().parent
    source_files = sorted(package.glob("*.py")) + [
        package.parent / "run_io.py", package.parent / "spectrum.py",
    ]
    config = dict(
        smoke=smoke,
        dimensions=list(DIMENSIONS),
        objectives=list(OBJECTIVES),
        methods=list(METHODS),
        trials=trial_count,
        evaluations=evaluations,
        initial_points=INITIAL_POINTS,
        features=features,
        fit_maxiter=fit_maxiter,
        seed=DESIGN_SEED,
        feature_seed=FEATURE_SEED,
        refit_interval=REFIT_INTERVAL,
        optimizer=asdict(optimizer),
        source_sha256={str(path.relative_to(package.parent)): sha256_file(path) for path in source_files},
        environment=environment(("numpy", "scipy", "threadpoolctl", "geometric-kernels")),
    )
    tasks = [
        Trial(
            output / "runs" / condition_name(dimension, objective) / f"trial_{trial:03d}" / method,
            dimension, objective, method, trial, DESIGN_SEED, evaluations, features,
            FEATURE_SEED, fit_maxiter, optimizer,
        )
        for trial in range(trial_count)
        for dimension in DIMENSIONS
        for objective in OBJECTIVES
        for method in METHODS
    ]
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".bo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another BO campaign is writing to {output}") from exc
        return _run_campaign(output, config, tasks, workers)
