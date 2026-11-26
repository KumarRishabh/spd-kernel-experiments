"""Reconstruct Table 1 from saved predictions or fit the five BCI kernels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from spd_kernels.current_bci.experiment import (
    C_VALUES, FOLDS, LABELS, SEED, SUBJECTS, kernel_grids, load_subject,
    run_case, synthetic_subject,
)
from spd_kernels.run_io import SOURCE_ROOT, environment, read_json, sha256_file, write_json


REFERENCE = SOURCE_ROOT / "reference" / "bci" / "observations.json"
PACKAGES = ("numpy", "scipy", "scikit-learn", "mne", "moabb", "pyriemann")


def data_hash(data):
    digest = hashlib.sha256()
    for array in data:
        if array.dtype.kind == "O":
            array = array.astype(str)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def write_table(records, output, subjects, folds, *, smoke=False):
    """Recompute accuracies and CV summaries from predictions and scores."""
    indexed = {(row["subject"], row["kernel"]): row for row in records}
    expected = {(subject, family) for subject in subjects for family in LABELS}
    if set(indexed) != expected or len(indexed) != len(records):
        raise ValueError("Expected exactly one record per subject and kernel")

    rows = []
    for family, label in LABELS.items():
        for subject in subjects:
            record = indexed[subject, family]
            pred, truth = np.asarray(record["predictions"]), np.asarray(record["truth"])
            scores = np.asarray(record["fold_scores"])
            trial_count = 12 if smoke else 288
            dimension = 3 if smoke else 22
            if (pred.shape != (trial_count,) or truth.shape != pred.shape
                    or scores.shape != (folds,) or record["dimension"] != dimension):
                raise ValueError(f"Incomplete prediction or CV record for {subject}/{family}")
            metrics = (np.mean(pred == truth), np.mean(scores), np.std(scores))
            np.testing.assert_allclose(
                metrics, [record["test_accuracy"], record["cv_mean"], record["cv_sd"]],
                rtol=0, atol=1e-15,
            )
            accuracy, cv_mean, cv_sd = (100 * value for value in metrics)
            rows.append(dict(kernel=label, subject=subject, test_accuracy_percent=accuracy,
                             cv_mean_percent=cv_mean, cv_sd_percent=cv_sd))

    with (output / "table1.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    shape = (len(LABELS), len(subjects))
    accuracy = np.array([row["test_accuracy_percent"] for row in rows]).reshape(shape)
    cv_mean = np.array([row["cv_mean_percent"] for row in rows]).reshape(shape)
    cv_sd = np.array([row["cv_sd_percent"] for row in rows]).reshape(shape)
    values = np.column_stack([accuracy, accuracy.mean(axis=1)])
    column_ranks = [sorted(set(col), reverse=True) for col in values.T]

    def ranked(value, column):
        rank = column_ranks[column].index(value)
        precision = 2 if column == len(subjects) else 1
        number = f"{value:.{precision}f}"
        if rank == 0:
            return r"\textbf{" + number + "}"
        if rank == 1:
            return r"\underline{" + number + "}"
        return number

    caption = (
        r"Held-out accuracy (\%) on generated EEG epochs." if smoke else
        r"Held-out test accuracy (\%) on BNCI2014-001. "
        r"Smaller entries report the mean and standard deviation across five stratified folds "
        r"of the training session. Bold and underlined values mark the highest and second-highest "
        r"held-out test accuracies in each column."
    )
    latex = [
        r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}",
        r"\label{tab:bci_classification}", r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l*{" + str(len(subjects) + 1) + r"}{c}@{}}",
        r"\toprule",
        r"Kernel & \multicolumn{" + str(len(subjects)) + r"}{c}{Test Accuracy} & Avg. \\",
        r"\cmidrule(lr){2-" + str(len(subjects) + 1) + "}",
        " & " + " & ".join(f"S{s}" for s in subjects) + r" & \\", r"\midrule",
    ]
    for k, label in enumerate(LABELS.values()):
        accuracy_cells = [ranked(value, j) for j, value in enumerate(values[k])]
        cv_cells = [
            r"{\scriptsize $" + f"{mean:.1f}" + r"\pm" + f"{sd:.1f}" + "$}"
            for mean, sd in zip(cv_mean[k], cv_sd[k])
        ]
        latex += [label + " & " + " & ".join(accuracy_cells) + r" \\",
                  " & " + " & ".join(cv_cells) + r" & \\[3pt]"]
    latex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (output / "table1.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")

    return dict(cases=len(records), predictions_checked=sum(len(r["truth"]) for r in records),
                cv_scores_checked=sum(len(r["fold_scores"]) for r in records),
                average_test_accuracy_percent=dict(zip(LABELS.values(), values[:, -1].tolist())))


def reference_run(output):
    records = read_json(REFERENCE)
    grids = kernel_grids()
    for record in records:
        if record["settings"] not in grids[record["kernel"]] or record["c"] not in C_VALUES:
            raise ValueError(f"Unexpected reference setting for {record['kernel']}")
    output.mkdir(parents=True, exist_ok=False)
    report = write_table(records, output, SUBJECTS, FOLDS)
    report.update(mode="reference", reference_sha256=sha256_file(REFERENCE))
    write_json(output / "verification.json", report)
    return report


def fresh_run(output, subjects, data_dir, *, smoke=False, resume=False):
    output.mkdir(parents=True, exist_ok=True)
    folds = 2 if smoke else FOLDS
    c_values = (0.1, 1) if smoke else C_VALUES
    grids = {family: grid[:2] if smoke else grid for family, grid in kernel_grids().items()}
    config = dict(
        mode="synthetic smoke" if smoke else "fresh raw EEG",
        subjects=list(subjects), folds=folds, c_values=list(c_values), grids=grids, seed=SEED,
        data_dir=None if smoke else str(data_dir),
        environment=environment(PACKAGES),
        source_sha256={str(path.relative_to(SOURCE_ROOT)): sha256_file(path) for path in
                       (Path(__file__).resolve(), SOURCE_ROOT / "spd_kernels" / "spectrum.py",
                        *(SOURCE_ROOT / "spd_kernels" / "current_bci").glob("*.py"))},
    )
    config_path = output / "config.json"
    if any(output.iterdir()):
        if not resume or not config_path.is_file():
            raise ValueError("Choose an empty output directory or resume a matching BCI run")
        if read_json(config_path) != config:
            raise ValueError("BCI resume settings, software or code have changed")
    else:
        write_json(config_path, config)
    checkpoints = output / "subjects"
    checkpoints.mkdir(exist_ok=True)

    records = []
    new_fits = 0
    for subject in subjects:
        data = synthetic_subject(SEED + subject) if smoke else load_subject(
            subject, data_dir, output / "mne-home",
        )
        digest = data_hash(data)
        for family, grid in grids.items():
            path = checkpoints / f"s{subject:02d}_{family}.json"
            if path.exists():
                record = read_json(path)
                if (record["input_sha256"] != digest or record["subject"] != subject
                        or record["kernel"] != family):
                    raise ValueError(f"BCI checkpoint does not match subject {subject}/{family}")
            else:
                record = run_case(data, subject, family, grid, c_values, folds)
                record["input_sha256"] = digest
                write_json(path, record)
                new_fits += 1
            records.append(record)
            print(f"Subject {subject}, {family}: {100*record['test_accuracy']:.2f}%", flush=True)
    report = write_table(records, output, subjects, folds, smoke=smoke)
    report.update(mode=config["mode"], new_fits=new_fits, resumed_fits=len(records) - new_fits,
                  full_paper_budget=(not smoke and tuple(subjects) == SUBJECTS))
    write_json(output / "verification.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reference", action="store_true", help="reconstruct from saved predictions")
    modes.add_argument("--smoke", action="store_true", help="fit on small generated EEG epochs")
    parser.add_argument("--resume", action="store_true", help="reuse matching subject/kernel checkpoints")
    parser.add_argument("--subjects", type=int, nargs="+", choices=SUBJECTS)
    parser.add_argument("--data-dir", type=Path, help="MOABB EEG cache (default: a sibling datasets directory)")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.reference:
        if args.resume or args.subjects is not None or args.data_dir is not None:
            parser.error("--reference reconstructs the complete table without fresh-run options")
        report = reference_run(output)
    else:
        subjects = sorted(set(args.subjects)) if args.subjects else ([1] if args.smoke else SUBJECTS)
        data_dir = (args.data_dir or output.parent / "datasets").resolve()
        report = fresh_run(output, subjects, data_dir, smoke=args.smoke, resume=args.resume)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
