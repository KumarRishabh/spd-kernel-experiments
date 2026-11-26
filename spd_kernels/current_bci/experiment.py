"""Raw EEG preprocessing, training-session selection and held-out prediction."""
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .kernels import normalized_gram


SUBJECTS = tuple(range(1, 10))
FOLDS = 5
SEED = 42
C_VALUES = (0.001, 0.01, 0.1, 1, 10, 100, 1000)
LABELS = {
    "log_euclidean": "Log-Euclidean Gaussian",
    "log_inner": "Log-Euclidean Identity",
    "beta_prime": "Stein",
    "scale_shape": "Scale-shape Stein",
    "ordered_log_spectrum": "Ordered log-Euclidean spectral",
}
SCALE_MODES = ("fixed", "median")


def kernel_grids():
    """Enumerate the manuscript grids in CV tie-breaking order."""
    gaussian_grid = [
        {"length_scale": 1 / np.sqrt(gamma), "scale_mode": mode}
        for gamma in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
        for mode in SCALE_MODES
    ]
    return {
        "log_euclidean": gaussian_grid,
        "log_inner": [{}],
        "beta_prime": [
            {"beta": beta, "scale_mode": "fixed"} for beta in (0.5, 1, 2, 4, 8)
        ],
        "ordered_log_spectrum": gaussian_grid,
        "scale_shape": [
            {"beta": 1, "beta_mode": beta_mode, "length_scale": length, "scale_mode": mode}
            for beta_mode in ("fixed", "dimension_offset")
            for length in (1, 4, "inf")
            for mode in SCALE_MODES
        ],
    }


def covariances_from_epochs(train, labels, test, truth):
    """Independent per-trial OAS, keeping the original 1e6 multiplier."""
    from pyriemann.estimation import Covariances

    estimator = Covariances(estimator="oas")
    return (estimator.fit_transform(train * 1e6), labels,
            estimator.transform(test * 1e6), truth)


def load_subject(subject, data_dir, config_dir):
    """Read the official MOABB training and evaluation sessions."""
    config_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    # Set MNE's process-local configuration root before importing MOABB.
    os.environ["_MNE_FAKE_HOME_DIR"] = str(config_dir)
    os.environ["MNE_DATA"] = str(data_dir)
    os.environ["MNE_DATASETS_BNCI_PATH"] = str(data_dir)

    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    epochs, labels, metadata = MotorImagery(fmin=8, fmax=30, tmin=0.5, tmax=2.5).get_data(
        BNCI2014_001(), subjects=[subject]
    )
    train = np.asarray(metadata.session == "0train")
    test = np.asarray(metadata.session == "1test")
    if train.sum() != 288 or test.sum() != 288 or epochs.shape[1] != 22:
        raise ValueError(f"Unexpected BNCI2014-001 session size or channel count for subject {subject}")
    return covariances_from_epochs(epochs[train], labels[train], epochs[test], labels[test])


def synthetic_subject(seed):
    """Small generated EEG fixture processed through the same OAS path."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(4), 6)
    truth = np.repeat(np.arange(4), 3)

    def epochs(y):
        raw = rng.normal(size=(len(y), 3, 48))
        for i, label in enumerate(y):
            raw[i, label % 3] *= 1.8 + 0.2 * label
        return raw * 1e-6

    return covariances_from_epochs(epochs(labels), labels, epochs(truth), truth)


def predict(gram, labels, cross, c):
    classifier = SVC(C=c, kernel="precomputed", probability=True, random_state=SEED)
    return classifier.fit(gram, labels).predict(cross)


def gram_for_setting(train, test, family, setting):
    settings = dict(setting)
    if settings.get("length_scale") == "inf":
        settings["length_scale"] = np.inf
    return normalized_gram(train, test, family, settings)


def select_parameters(train, labels, family, grid, c_values, folds):
    """Select the first strict maximum mean CV accuracy in grid order."""
    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    splits = list(splitter.split(train, labels))
    records = []
    for setting in grid:
        grams = [gram_for_setting(train[a], train[b], family, setting) for a, b in splits]
        for c in c_values:
            scores = [
                float(np.mean(predict(gram, labels[a], cross, c) == labels[b]))
                for (a, b), (gram, cross) in zip(splits, grams)
            ]
            records.append(dict(settings=setting, c=c, fold_scores=scores,
                                cv_mean=float(np.mean(scores)), cv_sd=float(np.std(scores))))
    return max(records, key=lambda row: row["cv_mean"]), records


def run_case(data, subject, family, grid, c_values, folds):
    train, labels, test, truth = data
    best, sweep = select_parameters(train, labels, family, grid, c_values, folds)
    gram, cross = gram_for_setting(train, test, family, best["settings"])
    pred = predict(gram, labels, cross, best["c"])
    return dict(subject=subject, kernel=family, dimension=train.shape[-1], **best,
                test_accuracy=float(np.mean(pred == truth)), sweep=sweep,
                predictions=pred.tolist(), truth=truth.tolist())
