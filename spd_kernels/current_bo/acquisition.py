"""Expected improvement with ambient feasibility and duplicate checks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import matrix_power_spd
from .gp import Posterior
from .right_inverse import SpdRightInverse


def prepare_acquisition(model, best, inverse, observed):
    roots = np.array([matrix_power_spd(point, -.5) for point in observed])
    return Acquisition(model, best, inverse, roots)


@dataclass(eq=False, repr=False)
class Acquisition:
    model: Posterior
    best: float
    inverse: SpdRightInverse
    inverse_roots: np.ndarray
    gradient_calls: int = field(default=0, init=False)
    _valid_cache: tuple | None = field(default=None, init=False)

    def valid(self, point):
        key = np.asarray(point).tobytes()
        if self._valid_cache is None or key != self._valid_cache[0]:
            eigenvalues = np.linalg.eigvalsh(self.inverse_roots @ point @ self.inverse_roots)
            minimum_distance = float(np.sqrt(np.sum(np.log(eigenvalues)**2, axis=1)).min())
            self._valid_cache = key, minimum_distance >= 1e-6 and self.inverse.feasible(point)
        return self._valid_cache[1]

    def __call__(self, point):
        return self.model.ei(point, self.best) if self.valid(point) else -1.

    def gradient(self, point):
        self.gradient_calls += 1
        return self.model.ei(point, self.best, gradient=True)[1] if self.valid(point) else np.zeros_like(point)
