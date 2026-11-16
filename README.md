# Invariant kernels on the space of complex covariance matrices

Standalone Python source for the numerical experiments in Section 6 of the
16 November 2026 manuscript by Kumar, Steinert, Mostajeran, and Said.
The release reconstructs Figures 1–3 and Table 1 and also runs the experiments
from fresh simulated samples or raw EEG.

Keep the bundled `reference/` directory with the source code. It contains the
archived inputs for `--reference`. Git excludes generated outputs in `outputs/`
and downloaded EEG in `datasets/`.

## Run

Use Python 3.11 or newer on macOS or Linux. Validation used Python 3.14.3 on
macOS arm64. From this directory, create an environment and install the pinned
dependencies.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
# Rebuild the manuscript figures and table from the included results.
python reproduce.py --reference --output outputs/reference

# Exercise all four numerical workflows with reduced budgets and synthetic EEG.
python reproduce.py --smoke --output outputs/smoke

# Compute new results at the full paper budgets.
python reproduce.py --output outputs/full --data-dir datasets
```

Use a new output directory for each run. To continue an interrupted run,
repeat its command with `--resume`. Checkpoints are saved by matrix dimension
(runtime), simulation chunk (MMD), paired trial and method (BO), or subject and
kernel (BCI). Resume with the same options, code, and software environment.

The full BCI run obtains BNCI2014-001 through MOABB. Set `--data-dir` to an
existing MOABB cache to reuse the recordings. The other three experiments
generate their inputs from seeds. Full BO and MMD runs are substantially more
expensive than their smoke runs. Both default to eight workers for full runs.
Use their module CLIs and `--workers` to set the parallelism explicitly.
Fresh timing measurements depend on the hardware, numerical libraries, and
concurrent workload.

## Find an experiment

Run one experiment with `python reproduce.py NAME --output outputs/NAME`.
Each module also has its own help, for example
`python -m experiments.mmd --help`.

| Paper result | Name and entry point | Full protocol | Output |
| --- | --- | --- | --- |
| §6.1, Figure 1 | `runtime` · [experiments/runtime.py](experiments/runtime.py) | Seven evaluators, 100 × 100 Gram matrices, matrix sizes 2–100, Matérn through size 50 | `figures/figure1.pdf`, `timings.json` |
| §6.2, Figure 2 | `mmd` · [experiments/mmd.py](experiments/mmd.py) | 30 SPD(3) matrices per group, 499 permutations, 24,000 paired datasets, four kernel families | `figures/figure2.pdf`, `observed_power_rates.csv`, `runtime_summary.csv` |
| §6.3, Figure 3 | `bo` · [experiments/bo.py](experiments/bo.py) | Six methods, three objectives in each of SPD(3) and SPD(5), 20 paired trials, five initial points plus 40 evaluations | `figures/figure3.pdf`, `figures/plot_values.csv` |
| §6.4, Table 1 | `bci` · [experiments/bci.py](experiments/bci.py) | Four kernels, nine subjects, 22 channels, four classes, five stratified CV folds and a separate held-out session | `table1.csv`, `table1.tex` |

When running all four experiments, outputs are under subdirectories named for
each experiment. When running one experiment, outputs go directly into its
chosen directory. The LaTeX table uses `graphicx` and `booktabs`.

## Full rerun validation

All four experiments were rerun at the full manuscript budgets.

- **Figure 1 (runtime).** The fresh benchmark completed all 183 Gram matrix
  timings across 73 curve points. Both Matérn variants were slower than the
  deterministic evaluators at every shared dimension. Reference mode
  reproduces the manuscript drawing from the archived timings.
- **Figure 2 (MMD).** All 96,000 tests and all 84 plotted rejection counts
  matched the archive. The regenerated PDF was byte-identical.
- **Figure 3 (BO).** All 720 trials reproduced the archived objective values
  and projected query matrices. All 1,476 median regret values matched. With
  the manuscript's axis limits, the regenerated PDF was byte-identical.
- **Table 1 (BCI).** All 36 fits on raw EEG reproduced 10,368 held-out
  predictions and 180 selected CV fold scores. The fresh CSV and LaTeX
  table were byte-identical to the reference outputs.

## Read the code

Each entry point leads to the numerical code and the renderer for one result.
Start with [the runtime Gram evaluators](spd_kernels/runtime.py) for the
closed-form kernels. For MMD, read the [study](spd_kernels/current_mmd/study.py)
and [kernel banks](spd_kernels/current_mmd/kernels.py). For BCI, read the
[subject protocol](spd_kernels/current_bci/experiment.py) and
[kernel fits](spd_kernels/current_bci/kernels.py). For BO, read the
[campaign](spd_kernels/current_bo/campaign.py) and the
[trial loop](spd_kernels/current_bo/trial.py), then follow the GP, kernel,
and acquisition optimizer calls. Paper settings live at the entry points or in
those files, with the BO budgets and seeds in
[inputs.py](spd_kernels/current_bo/inputs.py).

[Provenance and validation](PROVENANCE.md) identifies the archived inputs, gives
the checks used for this release, and records where the manuscript's wording
differs from the implementation behind the plots.
