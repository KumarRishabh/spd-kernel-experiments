"""Fixed seeded SPD(3) Matérn spectral/phase draws and raw feature Grams."""

from pathlib import Path

import numpy as np


def sample_draws(settings, pairs):
    """Recreate the fixed GeometricKernels draw for each grid point."""
    from geometric_kernels.spaces import SymmetricPositiveDefiniteMatrices
    from geometric_kernels.feature_maps.probability_densities import spd_density_sample

    space = SymmetricPositiveDefiniteMatrices(3)
    all_phases, all_exponents = [], []
    for setting in settings:
        rng = np.random.RandomState(setting["feature_seed"])
        rng, phases = space.random_phases(rng, pairs)
        params = {
            "nu": np.array([float(setting["nu"])]),
            "lengthscale": np.array([setting["lengthscale"]]),
        }
        _, spectral = spd_density_sample(
            rng, (pairs,), params, space.degree, space.rho, True
        )
        all_phases.append(np.asarray(phases))
        all_exponents.append(np.asarray(space.rho) + 1j * np.asarray(spectral))
    return np.stack(all_phases), np.stack(all_exponents)


class MaternBank:
    """Share the run's draw arrays read-only across simulation workers."""

    def __init__(self, directory):
        directory = Path(directory)
        self.phases = np.load(directory / "phases.npy", mmap_mode="r")
        self.exponents = np.load(directory / "exponents.npy", mmap_mode="r")

    def grams(self, samples):
        # The first two Gram determinants give the first two squared QR
        # diagonal entries. The sample determinant supplies the third.
        factor = np.linalg.cholesky(samples)
        metric = factor.swapaxes(-1, -2) @ factor
        logdet = np.linalg.slogdet(samples)[1]
        for phases, exponent in zip(self.phases, self.exponents, strict=True):
            q1, q2 = phases[:, :, 0], phases[:, :, 1]
            a = np.einsum("fi,nij,fj->nf", q1, metric, q1, optimize=True)
            b = np.einsum("fi,nij,fj->nf", q2, metric, q2, optimize=True)
            c = np.einsum("fi,nij,fj->nf", q1, metric, q2, optimize=True)
            minor = a * b - c * c
            if np.any(a <= 0) or np.any(minor <= 0):
                raise ValueError("nonpositive QR Gram minor")
            log_a = np.log(a)
            log_minor = np.log(minor)
            log_diagonal = 0.5 * np.stack(
                [log_a, log_minor - log_a, logdet[:, None] - log_minor], axis=-1
            )
            power = np.exp(np.einsum("nfd,fd->nf", log_diagonal, exponent))
            features = np.concatenate([power.real, power.imag], axis=-1)
            yield features @ features.T
