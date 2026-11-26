"""Measure randomized Gram runtimes or render Figure 1 from the November 16 archive."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
from spd_kernels.run_io import SOURCE_ROOT, read_json, write_json
from spd_kernels.runtime import build_kernels, make_spd_sample


def time_one(fn, xs: np.ndarray) -> float:
    start = time.perf_counter()
    gram = fn(xs)
    elapsed = time.perf_counter() - start
    if not np.all(np.isfinite(gram)):
        raise ValueError("non-finite Gram matrix")
    return elapsed


def benchmark(
    dimensions: list[int],
    n_samples: int,
    repeats: int,
    matern_repeats: int,
    matern_max_dim: int | None,
    seed: int,
    include_matern: bool,
    include_sech: bool = True,
    *,
    checkpoints: Path | None = None,
) -> dict:
    kernels = dict(build_kernels(include_matern=include_matern, seed=seed, include_sech=include_sech))
    results = {label: [] for label in kernels}
    orders_by_dimension = {}
    for dim in dimensions:
        repeat_counts = dict.fromkeys(kernels, repeats)
        for label in kernels:
            if label.startswith("Riemannian Matérn"):
                repeat_counts[label] = (
                    0 if matern_max_dim is not None and dim > matern_max_dim else matern_repeats
                )

        checkpoint = checkpoints / f"{dim}.json" if checkpoints is not None else None
        runs = json.loads(checkpoint.read_text()) if checkpoint and checkpoint.exists() else []
        max_repeats = max(repeat_counts.values())
        print(f"N={dim:3d}  starting at {len(runs)}/{max_repeats} repeats", flush=True)
        for repeat in range(len(runs), max_repeats):
            sample_seed, order_seed = np.random.SeedSequence([seed, dim, repeat]).spawn(2)
            matrices = make_spd_sample(np.random.default_rng(sample_seed), n_samples, dim)
            active = [label for label, count in repeat_counts.items() if repeat < count]
            order = np.random.default_rng(order_seed).permutation(active).tolist()
            timings = {}
            for label in order:
                try:
                    timings[label] = time_one(kernels[label], matrices)
                except Exception as exc:
                    raise RuntimeError(f"{label} failed at N={dim}, repeat {repeat + 1}") from exc
            runs.append({"order": order, "timings": timings})
            if checkpoint is not None:
                temporary = checkpoint.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(runs))
                temporary.replace(checkpoint)
            if (repeat + 1) % 5 == 0 or repeat + 1 == max_repeats:
                print(f"N={dim:3d}  {repeat + 1}/{max_repeats} repeats", flush=True)

        orders_by_dimension[str(dim)] = [run["order"] for run in runs]
        for label, repeats_used in repeat_counts.items():
            if repeats_used == 0:
                results[label].append({
                    "dimension": dim,
                    "median_seconds": None,
                    "min_seconds": None,
                    "max_seconds": None,
                    "repeats_used": 0,
                    "failed": False,
                    "skipped": True,
                    "failure_reason": f"skipped above matern_max_dim={matern_max_dim}",
                })
                continue
            timings = [run["timings"][label] for run in runs[:repeats_used]]
            q25, median, q75 = np.quantile(timings, [0.25, 0.5, 0.75])
            row = {
                "dimension": dim,
                "median_seconds": float(median),
                "q25_seconds": float(q25),
                "q75_seconds": float(q75),
                "min_seconds": min(timings),
                "max_seconds": max(timings),
                "seconds": timings,
                "repeats_used": repeats_used,
                "failed": False,
                "skipped": False,
                "failure_reason": "",
            }
            results[label].append(row)
            print(f"N={dim:3d}  {label}: {row['median_seconds']} seconds", flush=True)
    return {
        "n_samples": n_samples,
        "repeats": repeats,
        "matern_repeats": matern_repeats,
        "matern_max_dim": matern_max_dim,
        "seed": seed,
        "include_matern": include_matern,
        "include_sech": include_sech,
        "scale_shape_params": {"beta": "2*N", "length_scale": 1.0, "scale_mode": "fixed"},
        "measured_points_only": True,
        "kernel_order_by_dimension": orders_by_dimension,
        "results": results,
    }


def render_manuscript_reference(output):
    from experiments.runtime_plot import plot

    output.mkdir(parents=True, exist_ok=False)
    data = read_json(SOURCE_ROOT / "reference/runtime/timings.json")
    write_json(output / "timings.json", data)
    figures = output / "figures"
    figures.mkdir()
    plot(data["results"], figures / "figure1.pdf")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="reuse completed repeats from this run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="render the November 16 Figure 1")
    mode.add_argument("--smoke", action="store_true", help="4 samples, N=2,3, one repeat per evaluator")
    parser.add_argument("--config", type=Path, help="benchmark settings JSON, without saved timings")
    parser.add_argument("--dimensions", type=int, nargs="+")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--matern-repeats", type=int)
    parser.add_argument("--matern-max-dim", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-matern", action="store_true")
    parser.add_argument("--skip-sech", action="store_true")
    parser.add_argument("--yscale", choices=["linear", "log"])
    args = parser.parse_args(argv)
    if args.reference:
        if args.resume or args.config is not None or args.skip_matern or args.skip_sech or any(
                getattr(args, name) is not None for name in
                ("dimensions", "samples", "repeats", "matern_repeats", "matern_max_dim", "seed", "yscale")):
            parser.error("--reference uses the November 16 archive")
        render_manuscript_reference(args.output)
        return
    settings_path = args.config or Path(__file__).with_name("runtime_settings.json")
    settings = read_json(settings_path)
    keys = ("dimensions", "n_samples", "repeats", "matern_repeats", "matern_max_dim",
            "seed", "include_matern", "include_sech")
    config = {key: settings[key] for key in keys}
    for argument, key in (("dimensions", "dimensions"), ("samples", "n_samples"),
                          ("repeats", "repeats"), ("matern_repeats", "matern_repeats"),
                          ("matern_max_dim", "matern_max_dim"), ("seed", "seed")):
        value = getattr(args, argument)
        if value is not None:
            config[key] = value
    if args.skip_matern:
        config.update(include_matern=False, matern_max_dim=None)
    if args.skip_sech:
        config["include_sech"] = False
    if args.smoke:
        config.update(n_samples=4, dimensions=[2, 3], repeats=1,
                      matern_repeats=1, include_matern=not args.skip_matern,
                      matern_max_dim=None)
    if (not config["dimensions"] or min(config["dimensions"]) < 1 or
            len(set(config["dimensions"])) != len(config["dimensions"]) or
            any(config[key] < 1 for key in ("n_samples", "repeats", "matern_repeats"))):
        parser.error("dimensions must be positive and distinct, and sample and repeat counts positive")
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(),
        "thread_settings": {
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "scipy", "matplotlib", "geometric-kernels")
                     if name != "geometric-kernels" or config["include_matern"]},
    }
    try:
        from threadpoolctl import threadpool_info
        environment["threadpools"] = threadpool_info()
    except ImportError:
        environment["threadpools"] = None
    from spd_kernels import runtime
    source_sha256 = {
        "experiments/runtime.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "spd_kernels/runtime.py": hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest(),
    }
    protocol = {
        **settings["protocol"],
        "kernel_order": "independently randomized within each dimension and repeat",
        "random_streams": "SeedSequence([seed, dimension, repeat]).spawn(2) for samples and order",
        "quartiles": "25th and 75th empirical percentiles with linear interpolation",
    }
    recipe = dict(config=config, environment=environment, source_sha256=source_sha256, protocol=protocol)
    recipe_path = args.output / "recipe.json"
    checkpoints = args.output / "checkpoints"
    if args.resume:
        if not recipe_path.exists() or json.loads(recipe_path.read_text()) != recipe:
            parser.error("--resume requires the original settings, environment and benchmark sources")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "environment.json").write_text(json.dumps(environment, indent=2))
        (args.output / "config.json").write_text(json.dumps(config, indent=2))
        recipe_path.write_text(json.dumps(recipe, indent=2, sort_keys=True))
    checkpoints.mkdir(exist_ok=True)

    payload = benchmark(**config, checkpoints=checkpoints)
    payload.update(
        dimensions=config["dimensions"], environment=environment, source_sha256=source_sha256,
        yscale=args.yscale or settings.get("yscale", "linear"), protocol=protocol,
    )
    output = args.output / "kernel_runtime_comparison.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)

    from experiments.runtime_plot_current import plot

    plot(payload, args.output / "figures", payload["yscale"])


if __name__ == "__main__":
    main()
