"""Geometry of the clock: phase planes, rotations, and persistent homology of (time of day, day of week) cells."""
import numpy as np
import torch
from ripser import ripser
from sklearn.decomposition import PCA


def phase_bins(phase: np.ndarray, n: int) -> np.ndarray:
    """Phase in [0, 2 pi) -> bin index 0..n-1. With n=24 on a daily phase: the hour; n=7 on a weekly phase: the day."""
    return (phase / (2 * np.pi) * n).astype(int) % n


# ---------------------------------------------------------------- persistent homology

def cell_centroids(A: np.ndarray, daily: np.ndarray, weekly: np.ndarray, n_day: int, n_week: int,
                   shuffle: bool = False, seed: int = 0) -> np.ndarray:
    """Average vector per (daily bin, weekly bin) cell; empty cells are skipped.

    A: [..., D] vectors, daily / weekly: [...] phases. shuffle=True permutes the labels first (null model).
    Returns [n_cells, D].
    """
    A = A.reshape(-1, A.shape[-1])
    db, wb = phase_bins(daily.ravel(), n_day), phase_bins(weekly.ravel(), n_week)
    if shuffle:
        p = np.random.default_rng(seed).permutation(len(db))
        db, wb = db[p], wb[p]
    cell = wb * n_day + db
    return np.stack([A[cell == c].mean(0) for c in np.unique(cell)])


def persistence(C: np.ndarray, rescale: bool = True, maxdim: int = 2) -> list[np.ndarray]:
    """Vietoris-Rips persistence diagrams of a point cloud C [n, D].

    rescale: centre and scale to unit RMS radius, so bar lengths compare across layers (shape unchanged).
    Points are first projected onto the subspace they span (exact: all distances are kept).
    """
    if rescale:
        C = C - C.mean(0)
        C = C / np.sqrt((C ** 2).sum(1).mean())
    if C.shape[1] >= len(C):
        C = PCA(len(C) - 1).fit_transform(C)
    return ripser(C, maxdim=maxdim)["dgms"]


def top_bars(dgms: list[np.ndarray], k: int = 4) -> dict[int, np.ndarray]:
    """The k longest finite bar lengths (death - birth) per dimension, longest first, zero-padded."""
    out = {}
    for dim, dg in enumerate(dgms):
        life = np.sort((dg[:, 1] - dg[:, 0])[np.isfinite(dg[:, 1])])[::-1]
        out[dim] = np.pad(life, (0, max(0, k - len(life))))[:k]
    return out


# ---------------------------------------------------------------- phase planes and rotations

def phase_plane(A: np.ndarray, phase: np.ndarray, n_bins: int = 24):
    """Plane of a phase circle: PCA of the phase-binned centroids.

    Returns U [D, 2] (orthonormal basis), m [D] (centre), and sign (+1/-1) so that a rotation
    by +delta moves the phase forward.
    """
    A, phase = A.reshape(-1, A.shape[-1]), phase.ravel()
    bins = phase_bins(phase, n_bins)
    C = np.stack([A[bins == b].mean(0) for b in range(n_bins)])
    m = C.mean(0)
    U = PCA(2).fit(C - m).components_.T
    xy = (C - m) @ U
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    ctr = (np.arange(n_bins) + 0.5) * 2 * np.pi / n_bins
    sign = 1 if abs(np.exp(1j * (ang - ctr)).mean()) > abs(np.exp(1j * (ang + ctr)).mean()) else -1
    return U, m, sign


def random_plane(dim: int, seed: int) -> np.ndarray:
    """A random orthonormal 2-plane [dim, 2] (control for rotations)."""
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, 2)))[0]


def rotation(U: np.ndarray, m: np.ndarray, sign: int, delta: float):
    """Edit function h -> h + U (R_delta - I) U^T (h - m): rotates the in-plane part, leaves the rest."""
    c, s = np.cos(sign * delta), np.sin(sign * delta)
    M, U, m = (torch.tensor(a, dtype=torch.float32) for a in ([[c - 1, -s], [s, c - 1]], U, m))
    return lambda h: h + ((h - m) @ U @ M.T) @ U.T
