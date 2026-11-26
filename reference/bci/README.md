# Table 1 source records

`observations.json` contains 45 subject/kernel records for the revised Table 1
of §6.4, with 288 held-out predictions and five training-session CV
scores per record. It retains the full-precision scores, selected settings
and SVM penalty. The reference command recomputes each displayed metric,
including the population fold SD and the average of unrounded subject
accuracies.

The two log-Euclidean baseline rows were retained from the November 16 release.
All Scale-shape Stein predictions, scores and settings match
`results/bci/alpha_beta_heat_comparison_20261031/computed/subjects/subject_*_scale_shape.json`.
The Stein row uses the November 26 nine-subject rerun with fixed exponents
`beta` in {0.5, 1, 2, 4, 8}. The ordered log-spectrum row comes from the
matched nine-subject comparison, which reproduced the log-Euclidean Gaussian
predictions, selected parameters and CV scores. Their mean held-out accuracies
are 65.74% and 42.13%, respectively.

The raw-EEG command uses BNCI2014-001 through MOABB, with 8–30 Hz filtering,
0.5–2.5 s epochs and independent per-trial OAS covariance on all 22 EEG
channels. It fits the median kernel scales and selects the SVM penalty within
the training session. The test session is used once for final predictions.
The code retains the historical numerical multiplier before OAS. The
Stein exponent `beta` is twice the determinant-ratio exponent in Eq. (35).
The Scale-shape Stein grid uses shape exponents 1 and 22 and varies the
log-volume bandwidth in Eq. (39).
