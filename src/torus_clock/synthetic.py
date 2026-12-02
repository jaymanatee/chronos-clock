"""Synthetic hourly series with a daily and a weekly cycle, and their true phases."""
import numpy as np

P_DAY, P_WEEK = 24, 168


def make_series(n: int, length: int, noise: float = 0.5, seed: int = 0) -> dict[str, np.ndarray]:
    """x(t) = level + amp * [cos(theta_t) + w cos(omega_t) + trend * t] + amp * noise * eps_t

    theta_t = 2 pi t / 24 + phi0 and omega_t = 2 pi t / 168 + psi0, with independent random
    phi0, psi0 per series, so daily and weekly phase are independent of each other and of
    the position in the window.

    Returns x [n, length], daily_phase and weekly_phase [n, length] in [0, 2 pi),
    amp [n] (overall scale) and weekly_amp [n] (weekly strength relative to daily).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length)[None, :]
    theta = 2 * np.pi * t / P_DAY + rng.uniform(0, 2 * np.pi, (n, 1))
    omega = 2 * np.pi * t / P_WEEK + rng.uniform(0, 2 * np.pi, (n, 1))

    w = rng.uniform(0.3, 1.0, (n, 1))
    trend = rng.normal(0, 0.002, (n, 1))
    amp = rng.lognormal(0, 0.5, (n, 1))
    level = rng.normal(0, 3, (n, 1))

    x = level + amp * (np.cos(theta) + w * np.cos(omega) + trend * t) + amp * noise * rng.normal(size=(n, length))
    return {
        "x": x.astype(np.float32),
        "daily_phase": np.mod(theta, 2 * np.pi),
        "weekly_phase": np.mod(omega, 2 * np.pi),
        "amp": amp[:, 0],
        "weekly_amp": w[:, 0],
    }
