"""Rebuild or rerun the seven-method Bayesian optimization study in Figure 3."""

import argparse
from pathlib import Path

from spd_kernels.current_bo.inputs import PAPER_EVALUATIONS, PAPER_TRIALS

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "bo"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="Rebuild Figure 3 from archived trials")
    mode.add_argument("--smoke", action="store_true", help="Run one reduced-budget trial per curve")
    parser.add_argument("--resume", action="store_true", help="Reuse completed trial checkpoints")
    parser.add_argument("--workers", type=int, default=8, help="Parallel BO trial workers")
    args = parser.parse_args(argv)
    if args.reference and args.resume:
        parser.error("--resume applies to fresh trials")
    if args.output.exists() and not args.resume:
        parser.error("choose a new --output directory or use --resume for fresh trials")

    from spd_kernels.current_bo.report import load_fresh, load_reference, write_report

    if args.reference:
        args.output.mkdir(parents=True)
        rows, checked, record = load_reference(REFERENCE)
        write_report(args.output, rows, PAPER_EVALUATIONS, {
            "mode": "reference", "trials_per_curve": PAPER_TRIALS, "objectives_checked": checked,
        }, reference_record=record)
    else:
        from spd_kernels.current_bo.campaign import run_campaign

        config, trials = run_campaign(
            args.output, smoke=args.smoke, workers=args.workers, resume=args.resume,
        )
        rows, checked = load_fresh(args.output, config, trials)
        write_report(args.output, rows, config["evaluations"], {
            "mode": "smoke" if args.smoke else "fresh",
            "trials_per_curve": config["trials"],
            "objectives_checked": checked,
        })
    print(args.output / "figures" / "figure3.pdf")


if __name__ == "__main__":
    main()
