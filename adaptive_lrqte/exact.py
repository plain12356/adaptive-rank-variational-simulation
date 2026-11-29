"""Exact Lindblad reference dynamics and state-comparison metrics."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, sqrtm

from .models import OpenSystem


def lindblad_rhs(model: OpenSystem, t: float, rho: np.ndarray) -> np.ndarray:
    heff = model.Heff_sparse(t)
    hr = heff @ rho
    out = -1j * hr + 1j * hr.conj().T          # -i Heff rho + i rho Heff^dag  (rho Hermitian)
    for c, g in model.jump_sparse():
        cr = c @ rho
        out += g * (c @ cr.conj().T)            # c (c rho)^dag = c rho c^dag
    return out


def exact_dynamics(model: OpenSystem, rho0: np.ndarray, times: Sequence[float],
                   rtol: float = 1e-9, atol: float = 1e-11, method: str = "DOP853") -> np.ndarray:
    """Integrate the Lindblad equation; returns array (len(times), dim, dim)."""
    dim = rho0.shape[0]

    def f(t, y):
        return lindblad_rhs(model, t, y.reshape(dim, dim)).ravel()

    times = np.asarray(times, dtype=float)
    sol = solve_ivp(f, (times[0], times[-1]), rho0.astype(complex).ravel(), t_eval=times,
                    rtol=rtol, atol=atol, method=method)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(len(times), dim, dim)


def basis_density(n: int, bits: str) -> np.ndarray:
    psi = np.zeros(1 << n, dtype=complex)
    psi[int(bits, 2)] = 1.0
    return np.outer(psi, psi.conj())


# ----------------------------------------------------------------------
# metrics between the exact state rho (dim x dim, normalised) and the low-rank state
#   sigma = sum_x lam_x |psi_x><psi_x|,  lam = alpha/sum(alpha), {psi_x} orthonormal
# ----------------------------------------------------------------------
def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    w = np.linalg.eigvalsh(0.5 * ((rho - sigma) + (rho - sigma).conj().T))
    return 0.5 * float(np.sum(np.abs(w)))


def fidelity_lowrank(rho: np.ndarray, Psi: np.ndarray, lam: np.ndarray) -> float:
    """Uhlmann fidelity F(rho, sigma) = (Tr sqrt(sqrt(sigma) rho sqrt(sigma)))^2 using the low rank of sigma."""
    keep = lam > 0
    P = Psi[:, keep]
    s = np.sqrt(lam[keep])
    K = (s[:, None] * (P.conj().T @ rho @ P)) * s[None, :]
    w = np.linalg.eigvalsh(0.5 * (K + K.conj().T))
    return float(np.sum(np.sqrt(np.clip(w, 0, None))) ** 2)


def fidelity_dense(rho: np.ndarray, sigma: np.ndarray) -> float:
    sr = sqrtm(rho)
    return float(np.real(np.trace(sqrtm(sr @ sigma @ sr))) ** 2)


def bures_distance_sq(F: float) -> float:
    return 2.0 * (1.0 - np.sqrt(max(min(F, 1.0), 0.0)))


def von_neumann(lam: np.ndarray) -> float:
    lam = np.asarray(lam, dtype=float)
    lam = lam[lam > 1e-300]
    return float(-np.sum(lam * np.log(lam)))


def spectrum(rho: np.ndarray) -> np.ndarray:
    return np.sort(np.clip(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)), 0, None))[::-1]


def oracle_rank(rho: np.ndarray, eps: float = 1e-3) -> int:
    """Smallest r with sum of discarded eigenvalues <= eps  (= trace distance of best rank-r truncation)."""
    w = spectrum(rho)
    tail = np.cumsum(w[::-1])[::-1]     # tail[r] = sum_{i>=r} w_i
    for r in range(1, len(w) + 1):
        if r >= len(w) or tail[r] <= eps:
            return r
    return len(w)


class ExactCache:
    """Exact rho(t) on a uniform grid t_k = k*dt_grid, k = 0..K, returned normalised."""

    def __init__(self, model: OpenSystem, rho0: np.ndarray, T: float, dt_grid: float, **kw):
        self.dt = dt_grid
        K = int(round(T / dt_grid))
        self.times = np.arange(K + 1) * dt_grid
        self.rhos = exact_dynamics(model, rho0, self.times, **kw)

    def __call__(self, t: float) -> np.ndarray:
        k = int(round(t / self.dt))
        if abs(k * self.dt - t) > 1e-9 * max(1.0, abs(t)) or k >= len(self.times):
            raise KeyError(f"t={t} not on exact grid")
        r = self.rhos[k]
        return r / np.real(np.trace(r))
