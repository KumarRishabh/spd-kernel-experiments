"""Reproduce the figures and table in Section 6 of the paper."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("runtime", "mmd", "bo", "bci")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", choices=("all", *EXPERIMENTS), default="all")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="render the archived results")
    mode.add_argument("--smoke", action="store_true", help="run reduced fresh experiments")
    parser.add_argument("--resume", action="store_true", help="continue an existing fresh run")
    parser.add_argument("--data-dir", type=Path, help="MOABB EEG cache for BCI")
    options = parser.parse_args()
    if options.reference and options.resume:
        parser.error("--resume applies to fresh experiments")
    if options.output.exists() and not options.resume:
        parser.error("choose a new --output directory or use --resume")

    selected = EXPERIMENTS if options.experiment == "all" else (options.experiment,)
    output = options.output.resolve()
    for name in selected:
        destination = output / name if options.experiment == "all" else output
        command = [sys.executable, "-m", f"experiments.{name}", "--output", str(destination)]
        if options.reference:
            command.append("--reference")
        if options.smoke:
            command.append("--smoke")
        if options.resume and destination.exists():
            command.append("--resume")
        if options.data_dir and name == "bci" and not (options.smoke or options.reference):
            command.extend(("--data-dir", str(options.data_dir.resolve())))
        print(f"{name} → {destination}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            parser.exit(1, f"{name} failed (exit {result.returncode}). See the output above.\n")


if __name__ == "__main__":
    main()
