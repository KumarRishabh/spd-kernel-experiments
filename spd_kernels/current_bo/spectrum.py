"""Ordered log-spectrum kernel with derivatives for BO acquisition optimisation."""

from dataclasses import dataclass

import numpy as np

from ..spectrum import log_spectrum, squared_distances_from_features


@dataclass(eq=False)
class OrderedSpectrumGeometry:
    points: np.ndarray

    def __post_init__(self):
        self.points = np.asarray(self.points, float)
        self.features = log_spectrum(self.points)
        self.distances = squared_distances_from_features(self.features, self.features)
        self.collision_gradient_calls = 0

    @property
    def dimension(self):
        return self.points.shape[-1]

    @property
    def method(self):
        """Select the unchanged one-length-scale likelihood fitting policy."""
        return "log_euclidean"

    def gram(self, parameters, derivatives=False):
        ell = parameters["ell"]
        value = np.exp(-.5*self.distances/ell**2)
        if derivatives:
            return value, {"ell": value*self.distances/ell**2}
        return value

    def cross(self, point, parameters, gradient=False):
        ell = parameters["ell"]
        eigenvalues, vectors = np.linalg.eigh((point+point.T)/2)
        if np.any(eigenvalues <= 0):
            raise ValueError("BO query must be positive definite")
        eigenvalues, vectors = eigenvalues[::-1], vectors[:, ::-1]
        difference = np.log(eigenvalues)[None, :] - self.features
        value = np.exp(-.5*np.sum(difference**2, axis=1)/ell**2)
        if not gradient:
            return value
        slopes = -value[:, None]*difference/(ell**2*eigenvalues[None, :])
        # At exact degeneracy the ordinary derivative need not exist. Average
        # slopes only inside numerical collision blocks to remove basis choice.
        gaps = np.abs(np.diff(eigenvalues))
        boundaries = np.r_[0, np.flatnonzero(gaps > 1e-10*np.maximum(eigenvalues[:-1], eigenvalues[1:]))+1, len(eigenvalues)]
        collision = False
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right-left > 1:
                slopes[:, left:right] = slopes[:, left:right].mean(axis=1, keepdims=True)
                collision = True
        self.collision_gradient_calls += int(collision)
        derivative = (vectors[None]*slopes[:, None, :]) @ vectors.T
        return value, (derivative+derivative.swapaxes(-1, -2))/2
