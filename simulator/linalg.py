"""Regularised solvers for  M theta_dot = V  (M real symmetric PSD, often singular)."""
from __future__ import annotations

import numpy as np


def solve_regularized(M: np.ndarray, V: np.ndarray, method: str = "smooth",
                      ac: float = 1e-6, rc: float = 1e-6, lam: float = 1e-3, order: int = 2,
                      rcond: float = 1e-6) -> np.ndarray:
    """Solve M x = V.

    smooth   : smooth spectral cut-off of Medvidovic & Sels used for ansatz I in Santos et al.
               (App. F, Eq. 56):  1/s -> (1/s) / (1 + (lam2/s)^6),  lam2 = max(ac, rc*max s);
               Santos et al. used ac=rc=1e-4; 1e-6 is more accurate and still stable here
    tikhonov : (M + lam I)^{-1} V
    cutoff   : pseudo-inverse with relative cut-off rcond
    shift    : diagonal-shift series  sum_{i<=order} lam^i (M+lam)^{-(i+1)} V  (robust if M is indefinite)
    """
    if M.size == 0:
        return np.zeros(0)
    M = 0.5 * (M + M.T)
    if method == "smooth":
        s, U = np.linalg.eigh(M)
        smax = max(np.max(np.abs(s)), 1e-300)
        lam2 = max(ac, rc * smax)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            inv = np.where(s > 1e-300, (1.0 / s) / (1.0 + (lam2 / s) ** 6), 0.0)
        inv = np.nan_to_num(inv, nan=0.0, posinf=0.0, neginf=0.0)
        return U @ (inv * (U.T @ V))
    if method == "tikhonov":
        return np.linalg.solve(M + lam * np.eye(len(M)), V)
    if method == "cutoff":
        return np.linalg.pinv(M, rcond=rcond, hermitian=True) @ V
    if method == "shift":
        A = M + lam * np.eye(len(M))
        x = np.linalg.solve(A, V)
        out = x.copy()
        for i in range(1, order + 1):
            x = np.linalg.solve(A, x)
            out = out + (lam ** i) * x
        return out
    raise ValueError(method)
