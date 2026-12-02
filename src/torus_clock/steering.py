"""Steering the clock: calendar labels, (day, hour) cell means, day-shift edits, and reading a forecast's phase."""
import numpy as np
import torch

from .geometry import phase_bins


def day_of(weekly: np.ndarray) -> np.ndarray:
    """Weekly phase -> day, 0 = Monday ... 6 = Sunday."""
    return phase_bins(weekly, 7)


def hour_of(daily: np.ndarray) -> np.ndarray:
    """Daily phase -> local hour 0..23."""
    return phase_bins(daily, 24)


def cell_means(A: np.ndarray, daily: np.ndarray, weekly: np.ndarray) -> np.ndarray:
    """Average token per (day, hour). A: [..., D], phases: [...]. Returns [7, 24, D]."""
    A = A.reshape(-1, A.shape[-1])
    dd, hh = day_of(weekly.ravel()), hour_of(daily.ravel())
    return np.stack([[A[(dd == d) & (hh == h)].mean(0) for h in range(24)] for d in range(7)])


def day_shift(mu: np.ndarray, from_day, to_day, hour) -> torch.Tensor:
    """Mean-shift vectors that move tokens from from_day to to_day at the same hour.

    mu: [7, 24, D] from cell_means; the index arrays share a shape (e.g. [n, 32]). Use as edit h -> h + shift.
    """
    return torch.tensor(mu[to_day, hour] - mu[from_day, hour], dtype=torch.float32)


def average_week(z: np.ndarray, daily: np.ndarray, weekly: np.ndarray) -> np.ndarray:
    """Average normalised load per (day, hour), [7, 24], from windows z and their phases (same shape)."""
    dd, hh = day_of(weekly), hour_of(daily)
    return np.array([[np.nanmean(z[(dd == d) & (hh == h)]) for h in range(24)] for d in range(7)])


def forecast_phase(f: np.ndarray, period: int = 24, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Phase and amplitude of the period-24 Fourier component of each forecast's first n steps. f: [B, >= n]."""
    seg = f[:, :n] - f[:, :n].mean(1, keepdims=True)
    F = seg @ np.exp(-2j * np.pi * np.arange(n) / period)
    return np.angle(F), np.abs(F)


def circ_mean(a: np.ndarray) -> float:
    """Mean direction of angles (safe across +-pi)."""
    return float(np.angle(np.exp(1j * np.asarray(a)).mean()))


def slope_corr(realised: np.ndarray, intended: np.ndarray) -> tuple[float, float]:
    """realised ~ slope * intended (least squares through 0), and their correlation. NaNs ignored."""
    ok = np.isfinite(realised) & np.isfinite(intended)
    r, i = realised[ok], intended[ok]
    return float((r * i).sum() / (i ** 2).sum()), float(np.corrcoef(r, i)[0, 1])
