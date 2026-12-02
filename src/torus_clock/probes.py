"""Linear probes for a phase (an angle), and their scores.

A probe regresses (cos phase, sin phase) on the token vector with ridge regression, and reads the
angle back with atan2. Score = mean cos(error): 1 is perfect, 0 is chance.
"""
from typing import Callable

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler


def wrap(a):
    """Angle to (-pi, pi]: the short way round the circle."""
    return np.angle(np.exp(1j * a))


def to_angle(pred: np.ndarray) -> np.ndarray:
    """(cos, sin) estimates [..., 2] -> angle in [0, 2 pi)."""
    return np.mod(np.arctan2(pred[..., 1], pred[..., 0]), 2 * np.pi)


def fit_probe(X: np.ndarray, phase: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Fit on vectors X [..., dim] with phases [...]. Returns predict: [..., dim] -> [..., 2] (cos, sin)."""
    X, y = X.reshape(-1, X.shape[-1]), phase.reshape(-1)
    scaler = StandardScaler().fit(X)
    reg = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(scaler.transform(X), np.c_[np.cos(y), np.sin(y)])
    return lambda B: reg.predict(scaler.transform(B.reshape(-1, B.shape[-1]))).reshape(*B.shape[:-1], 2)


def probe_score(predict, X: np.ndarray, phase: np.ndarray, period: float) -> tuple[float, float]:
    """Held-out score: mean cos(error), and median |error| in hours (period = 24 or 168)."""
    err = wrap(to_angle(predict(X)) - phase)
    return float(np.mean(np.cos(err))), float(np.median(np.abs(err)) * period / (2 * np.pi))


def probe_table(reps: dict, labels: dict, periods: dict) -> "pd.DataFrame":
    """Score a fresh probe per (representation, phase).

    reps: name -> (X_train, X_test); labels: phase name -> (y_train, y_test); periods: phase name -> hours.
    Returns one row per representation, columns '<phase>' and '<phase> err h'.
    """
    import pandas as pd
    rows = []
    for name, (X_tr, X_te) in reps.items():
        row = {"rep": name}
        for ph, (y_tr, y_te) in labels.items():
            row[ph], row[f"{ph} err h"] = probe_score(fit_probe(X_tr, y_tr), X_te, y_te, periods[ph])
        rows.append(row)
    return pd.DataFrame(rows).set_index("rep")
