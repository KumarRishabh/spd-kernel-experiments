"""Generate Figure 1 from archived or freshly measured Gram matrices."""

import argparse
import os
import time
from pathlib import Path

from spd_kernels.run_io import SOURCE_ROOT, environment, read_json, sha256_file, write_json

THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

PAPER = {
    "dimensions": [2, 4, 8, 12, 16, 20, 30, 40, 50, 75, 100],
    "samples": 100,
    "repeats": 3,
    "matern_repeats": 1,
    "matern_max_dimension": 50,
    "seed": 2026,
}


def measure(output, *, smoke, resume):
    for key in THREAD_SETTINGS:
        os.environ.setdefault(key, "1")

    import numpy as np
    from threadpoolctl import threadpool_limits

    from spd_kernels import runtime

    settings = dict(PAPER)
    if smoke:
        settings.update(dimensions=[2, 3], samples=4, repeats=1)
    sources = (Path(__file__), Path(runtime.__file__))
    recipe = {
        "settings": settings,
        "environment": environment(("numpy", "scipy", "geometric-kernels", "threadpoolctl")),
        "threads": {key: os.environ[key] for key in THREAD_SETTINGS},
        "source_sha256": {str(path.relative_to(SOURCE_ROOT)): sha256_file(path) for path in sources},
    }
    kernels = runtime.build_kernels(settings["seed"])
    path = output / "timings.json"
    if resume and path.is_file():
        data = read_json(path)
        if data["recipe"] != recipe:
            raise ValueError("runtime checkpoint belongs to a different recipe or environment")
    else:
        data = {"recipe": recipe, "completed_dimensions": [], "results": {key: [] for key, _ in kernels}}

    rng = np.random.default_rng(settings["seed"])
    with threadpool_limits(limits=1):
        for dimension in settings["dimensions"]:
            # Generate each batch upon resume to advance the original RNG stream.
            batches = [runtime.make_spd_sample(rng, settings["samples"], dimension)
                       for _ in range(settings["repeats"])]
            if dimension in data["completed_dimensions"]:
                continue
            for name, gram_fn in kernels:
                is_matern = name in (runtime.MATERN_ONE_LABEL, runtime.MATERN_THREE_HALVES_LABEL)
                if is_matern and dimension > settings["matern_max_dimension"]:
                    continue
                repeats = settings["matern_repeats"] if is_matern else settings["repeats"]
                seconds = []
                for matrices in batches[:repeats]:
                    start = time.perf_counter()
                    gram = gram_fn(matrices)
                    seconds.append(time.perf_counter() - start)
                    if not np.isfinite(gram).all():
                        raise ArithmeticError(f"{name} returned a non-finite Gram at N={dimension}")
                median = float(np.median(seconds))
                data["results"][name].append(
                    {"dimension": dimension, "median_seconds": median, "seconds": seconds}
                )
                print(f"N={dimension:3d}  {name}: {median:.6g} s", flush=True)
            data["completed_dimensions"].append(dimension)
            write_json(path, data)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.reference and args.resume:
        parser.error("--resume applies to fresh measurements")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if args.reference:
        data = read_json(SOURCE_ROOT / "reference" / "runtime" / "timings.json")
        write_json(args.output / "timings.json", data)
    else:
        data = measure(args.output, smoke=args.smoke, resume=args.resume)

    from experiments.runtime_plot import plot

    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    plot(data["results"], figures / "figure1.pdf")


if __name__ == "__main__":
    main()
