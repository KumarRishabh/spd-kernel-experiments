"""Reproduce Figure 2 and the four-family MMD CPU benchmark (Section 6.2)."""

import argparse
import logging
import os
from pathlib import Path
import shutil

from spd_kernels.current_mmd import THREAD_SETTINGS
from spd_kernels.run_io import read_json, sha256_file, write_json

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "mmd"


def reference(output):
    import numpy as np

    from spd_kernels.current_mmd import study

    provenance = read_json(REFERENCE / "provenance.json")
    for filename, metadata in provenance["input_sources"].items():
        if sha256_file(REFERENCE / filename) != metadata["sha256"]:
            raise ValueError(f"Figure 2 reference checksum mismatch: {filename}")

    rows = study.read_csv(REFERENCE / "observed_power_rates.csv")
    spec = study.design()
    expected = {
        (family, r): stage["repeats"]
        for family in study.NAMES for stage in spec["stages"].values() for r in stage["r_values"]
    }
    for row in rows:
        family, r = row["kernel"], float(row["r"])
        n, k = int(row["trials"]), int(row["rejects"])
        if expected.pop((family, r), None) != n or not 0 <= k <= n or float(row["rejection_rate"]) != k/n:
            raise ValueError(f"Invalid reference observation at {family}/{r}")
        np.testing.assert_allclose([float(row["wilson_low"]), float(row["wilson_high"])],
                                   study.wilson(k, n), rtol=0, atol=1e-14)
    if expected:
        raise ValueError("Figure 2 reference observations are incomplete")

    full = {row["kernel"]: row for row in study.read_csv(REFERENCE / "runtime_summary.csv")
            if row["scope"] == "full"}
    cpu_seconds = {}
    for family, name in study.NAMES.items():
        row = full[name]
        if int(row["tests"]) != 24000 or int(row["grid_size"]) != len(spec["grids"][family]):
            raise ValueError(f"Invalid reference timing record for {name}")
        cpu_seconds[name] = float(row["process_cpu_seconds"])
    setup_seconds = read_json(REFERENCE / "fixed_draw_timing.json")["process_cpu_seconds"]
    paper_times = {name: f"{seconds/60:.2f} min" for name, seconds in cpu_seconds.items()}
    paper_times["Real Matérn"] = f"{(cpu_seconds['Real Matérn'] + setup_seconds)/3600:.2f} h"
    if tuple(paper_times.values()) != ("2.42 min", "1.39 min", "1.93 min", "2.85 h"):
        raise ValueError("Archived CPU timings disagree with the paper")

    output.mkdir(parents=True, exist_ok=False)
    for filename in ("observed_power_rates.csv", "runtime_summary.csv", "environment.json",
                     "fixed_draw_timing.json", "provenance.json"):
        shutil.copyfile(REFERENCE / filename, output / filename)
    write_json(output / "completion.json", {
        "mode": "reference", "observed_points": len(rows),
        "paper_process_cpu_times": paper_times, "figure": "Figure 2",
        "fixed_draw_setup_process_cpu_seconds": setup_seconds,
    })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="keep all grids with reduced trial budgets")
    mode.add_argument("--reference", action="store_true", help="render Figure 2 from saved observations")
    parser.add_argument("--workers", type=int, help="parallel numerical chunks (8 full, 1 smoke)")
    parser.add_argument("--resume", action="store_true", help="continue a matching fresh run")
    args = parser.parse_args(argv)
    if args.reference and args.resume:
        parser.error("--resume applies to fresh runs")
    workers = args.workers if args.workers is not None else (1 if args.smoke else 8)
    if workers < 1:
        parser.error("--workers must be positive")
    if not args.reference:
        for key in THREAD_SETTINGS:
            os.environ.setdefault(key, "1")

    from spd_kernels.current_mmd import study
    from spd_kernels.current_mmd.plot import draw_figure

    if args.reference:
        rows = reference(args.output)
    else:
        rows = study.run(args.output, smoke=args.smoke, resume=args.resume, workers=workers)
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    displayed = draw_figure(rows, figures / "figure2.pdf")
    study.write_csv(args.output / "display_interpolants.csv", displayed)


if __name__ == "__main__":
    main()
