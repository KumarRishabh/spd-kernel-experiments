# Figure 3 · Bayesian optimization

Run these commands from the release root.

```sh
python -m experiments.bo --reference --output outputs/bo-reference
python -m experiments.bo --smoke --output outputs/bo-smoke
python -m experiments.bo --output outputs/bo-paper
```

Add `--resume` to repeat a fresh command with the same output and recipe.
The Python module writes `figures/figure3.pdf` and the underlying statistics
to `figures/plot_values.csv`. Fresh trials also retain ambient query matrices,
objective values, projection, and an optimization trace under `runs/`.

## Design

The six conditions cross a known projection from SPD(10) to SPD(3) or SPD(5)
with spectral Ackley, shifted Rosenbrock, and Styblinski–Tang.
Each condition uses 20 paired trials per method with five shared initial
evaluations and 40 additional evaluations. The seven methods give 840 paired
trial entries. Smoke mode runs one trial and one additional evaluation for
each of the 42 curves and reduces the likelihood fitting, acquisition, and
random-feature budgets.

GPs fit their parameters by standardized profiled Gaussian marginal likelihood
on the initial and accumulated observations, refitting at steps 0, 10, 20,
and 30. The acquisition is expected improvement optimized under the
affine-invariant metric, subject to feasibility of the reconstructed SPD(10)
candidate. The Riemannian Matérn arm uses a fixed bank of 2,048 paired
spectral and phase proposals per trial. The random-search arm draws independently
from the same bounded SPD(10) design distribution used for the shared initial
points. Figure 3 shows the pointwise median simple regret on logarithmic axes,
with the initial best value at budget zero. The archived 95% bootstrap
intervals determine the axis bounds and are available in the CSV.

## Provenance

`provenance.json` identifies the Figure 3 source embedded on page 18
of the 16 November 2026 manuscript. The archived arrays come from the repository's
November 2026 BO campaigns assembled under `publication/data/hd_gabo/current`.
They contain the six displayed arms, including 32,400 raw objective
observations and the latent matrices at which they were evaluated. The
reference command independently reevaluates all objectives and checks the
1,476 archived trajectory points and their summary statistics. The
`ordered_log_spectrum.npz` archive adds 120 trial trajectories and 5,400
objective values. The reference command checks their shared starting points
and reevaluates their objectives. The revised panel bounds extend the
November 16 bounds to include the ordered log-spectrum medians.

The ordered log-spectrum GP uses the same likelihood fitting policy as the
log-Euclidean GP on the ordered log-eigenvalues of the projected matrices.
Acquisition gradients use the eigenvalue derivatives and average slopes
within numerical collision blocks.

The label **Gamma†** in Figure 3 came from the runs called `cauchy`. Those
runs use the signed normalized confluent determinant based on derivatives
of the inverse Fourier factor `1/(1+t²)`. Equation (21) in the manuscript
gives a different factor derived from a Gamma density. The release retains
the manuscript figure labels in reference mode and uses the numerical kernel
from the underlying campaign when rerunning. The **Stein** curve is the
campaign's `beta_prime` arm.

For Rosenbrock and Styblinski–Tang, the recorded implementation takes Voigt
coordinates of the affine-invariant logarithm at `2I`, which is
`2 log(u/2)`. The manuscript describes the coordinates as entries of
`log(u)`. The archived values match the implemented coordinates. Figure 3
itself contains median curves, while the surrounding prose describes shaded
variability.

The shifted Rosenbrock benchmark follows GaBOtorch. See the included
GaBOtorch MIT notice for attribution.
