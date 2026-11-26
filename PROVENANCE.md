# Provenance and validation

The base release follows the 16 November 2026 manuscript. This revision adds
the 30-repeat runtime protocol, ordered log-spectrum comparisons, and the
fixed-grid Stein BCI rerun. Historical paths identify the audited inputs in
the research checkout.

## Figure 1 · Runtime

Page 14 embeds the plot produced from
`output/two_sample_mmd/runtime_scale_shape_20261102/kernel_runtime_comparison.json`.
The seven curves use identical SPD samples for each repeat. Eigenvalues are
independent uniform draws on [2, 3] with Haar orthogonal eigenvectors.
The deterministic methods use three repeats, and each real Matérn variant
uses one with 3,000 spectral/phase pairs. Timing includes setup for a single
Gram evaluation and excludes sample generation. The figure plots medians.
The §6.1 prose calls the time an average, while the caption specifies the median.

The fresh benchmark includes 30 repeats for each evaluator and plotted size.
Each repeat measures its eligible kernels in random order on the same fresh
sample. The plot reports medians and interquartile ranges. The historical
Stein timing routine fixes its diagonal at one and omits the common
off-diagonal normalization factor. The product-sech evaluator retains its
historical pair constants. BCI and BO have their own Stein routines.

## Figure 2 · Two-sample test

Page 16 uses the observed counts in
`output/two_sample_mmd/matched_grid_power/2026-11-09/observed_power_rates.csv`.
The four grids have 8, 8, 8, and 35 settings. The 11 near-null points use
2,000 repetitions each and the 10 additional broad points use 200 each.
Every relabeling re-maximizes over the same grid. The test uses a plus-one
permutation p-value and rejects at 0.05. Curve interpolation is for display.
The companion CPU campaign reran all 96,000 family tests and recovered all
84 plotted rejection counts. The timing CSV records the one-time Matérn draw
setup separately. The source manuscript snippet includes it in the Matérn CPU
total, which rounds to 2.85 hours either way. See
[the MMD source record](reference/mmd/provenance.json).

The first experimental paragraph of §6.2 describes three families and 200
repetitions. The plotted experiment has four families and the larger
near-null budget above. The curve labeled Gamma uses a two-sided Laplace
spectral profile, with inverse transform proportional to
`1/(κ² + u²)`. Equation (21) describes the inverse transform of a Gamma
density, `(1 − iu/a)^(−p)`. The release retains the evaluated kernel and the
printed legend to reproduce the figure.

## Figure 3 · Bayesian optimization

Page 18 uses the six displayed arms of the campaigns recorded in
[the BO source record](reference/bo/provenance.json). Those arms are Stein,
Complex Matérn/heat, Gamma, random search, Log-Euclidean, and real
Riemannian Matérn. Each paired trial starts with the same projection and
initial points across methods. The figure shows median simple regret on a
log scale.

The updated comparison adds 120 ordered log-spectrum Gaussian trials on the
same initial designs. The reference plot's Gamma line comes from the archived `cauchy` arm with a
signed determinant built from derivatives of `1/(1 + u²)`. The code keeps
that implementation behind the same legend. The vector objectives in the
campaign use Voigt coordinates of the affine-invariant log map at `2I`.
Section 6.3 writes the coordinates as `vect(log u)` and refers to shading.
The plotted asset shows the median lines. The archived panel limits retain
the bounds used to generate that asset.

## Table 1 · BCI

The revised release reconstructs five rows from 12,960 held-out predictions
and 225 CV fold scores. The Stein rerun selected among fixed exponents
0.5, 1, 2, 4, and 8 in the exponential of the negative Stein divergence.
The mean accuracies, in table order, round to 62.89%, 64.27%, 65.74%, 67.82%,
and 42.13%. The means and standard
deviations below the subject accuracies summarize five training-session CV
scores. The percentages on the first line of each row come from the separate
official test session. See [the BCI source record](reference/bci/README.md).

## November 16 baseline checks

The full MMD and BO reruns on 16 November 2026 used the extracted standalone
archive, the original seeds, and four workers per experiment.

| Experiment | Fresh validation |
| --- | --- |
| Runtime | The full rerun measured wall-clock time for 183 Gram matrix evaluations at the same 73 curve points and repeat counts as Figure 1. Both Matérn variants were slower than all five deterministic evaluators at each of the nine shared dimensions in the fresh and archived runs. |
| MMD | All 96,000 tests across 24,000 paired datasets reproduced the sampled matrices, permutation labelings, selected settings, statistics, thresholds, p-values, and decisions. All 84 plotted rejection counts matched exactly. |
| BO | All 720 trials reproduced 32,400 objective values and projected query matrices. All 1,476 median regret values, quartiles, and bootstrap interval endpoints matched exactly. Final method rankings matched in all six conditions. |
| BCI | All 36 fresh fits from cached raw EEG reproduced 10,368 held-out predictions, 180 selected training-session CV fold scores, the winning hyperparameters, and every Table 1 value. Seven nonwinning Log-Euclidean Gaussian settings had different CV scores from the older full sweep. |

The fresh Figure 2 PDF matched the manuscript source PDF byte for byte. The
fresh Figure 3 renderer computes axis limits from the six displayed methods.
Rendering the fresh results with the manuscript's original limits reproduced
its source PDF byte for byte.

The November 16 reference mode reproduced all three original drawings, and
the fresh and reference BCI CSV and LaTeX files were byte-identical. All four
smoke workflows passed from a standalone copy with its reference inputs
removed. The updated release retains the Figure 1 and Figure 2 reference
inputs and adds the revised BO and BCI records described above.
