"""Open-system models: Hamiltonian (possibly time dependent) + Lindblad jump operators."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from .paulis import PauliSum, pauli_mul

Coef = Union[float, Callable[[float], float]]


def chain_edges(n: int, periodic: bool = False) -> List[Tuple[int, int]]:
    e = [(i, i + 1) for i in range(n - 1)]
    if periodic and n > 2:
        e.append((n - 1, 0))
    return e


def square_edges(lx: int, ly: int) -> List[Tuple[int, int]]:
    """Open-boundary square lattice, site index = x*ly + y."""
    e = []
    for x in range(lx):
        for y in range(ly):
            s = x * ly + y
            if x + 1 < lx:
                e.append((s, (x + 1) * ly + y))
            if y + 1 < ly:
                e.append((s, x * ly + y + 1))
    return e


@dataclass
class OpenSystem:
    n: int
    h_parts: List[Tuple[PauliSum, Coef]]
    jumps: List[Tuple[PauliSum, float]]
    edges: List[Tuple[int, int]] = field(default_factory=list)
    name: str = "model"

    def __post_init__(self):
        self._h_sparse = [(op.to_sparse(), c) for op, c in self.h_parts]
        self._c_sparse = [(op.to_sparse(), g) for op, g in self.jumps]
        dim = 1 << self.n
        self._nh = sp.csr_matrix((dim, dim), dtype=complex)
        for c, g in self._c_sparse:
            self._nh = self._nh + g * (c.conj().T @ c)
        self._nh = self._nh.tocsr()
        self.time_dependent = any(callable(c) for _, c in self.h_parts)
        self._cache_t = None

    # ------------------------------------------------------------------
    @staticmethod
    def _val(c: Coef, t: float) -> float:
        return c(t) if callable(c) else c

    def H_sparse(self, t: float = 0.0) -> sp.csr_matrix:
        dim = 1 << self.n
        out = sp.csr_matrix((dim, dim), dtype=complex)
        for m, c in self._h_sparse:
            out = out + self._val(c, t) * m
        return out.tocsr()

    def Heff_sparse(self, t: float = 0.0) -> sp.csr_matrix:
        """H - (i/2) sum_k gamma_k c_k^dag c_k."""
        if self._cache_t is not None and (not self.time_dependent or self._cache_t == t):
            return self._cache_heff
        heff = (self.H_sparse(t) - 0.5j * self._nh).tocsr()
        self._cache_t, self._cache_heff = t, heff
        return heff

    def jump_sparse(self):
        return self._c_sparse

    def H_paulisum(self, t: float = 0.0, tol: float = 1e-13) -> PauliSum:
        out = PauliSum(self.n)
        for op, c in self.h_parts:
            out += op * self._val(c, t)
        return out.simplify(tol)

    # ------------------------------------------------------------------
    def liouvillian_pauli_terms(self, t: float = 0.0, tol: float = 1e-13):
        """L[rho] = sum_r c_r P_r rho Q_r  as a list of (c_r, P_r, Q_r)."""
        n = self.n
        ident = "I" * n
        acc = {}

        def add(c, p, q):
            if abs(c) > tol:
                acc[(p, q)] = acc.get((p, q), 0.0) + c

        for lab, h in self.H_paulisum(t, tol=tol).terms.items():
            add(-1j * h, lab, ident)
            add(+1j * h, ident, lab)
        for op, g in self.jumps:
            cd = op.dagger()
            for p, a in op.terms.items():
                for q, b in cd.terms.items():
                    add(g * a * b, p, q)
            cdc = cd.product(op, tol=tol)
            for p, a in cdc.terms.items():
                add(-0.5 * g * a, p, ident)
                add(-0.5 * g * a, ident, p)
        return [(c, p, q) for (p, q), c in acc.items() if abs(c) > tol]

    # ------------------------------------------------------------------
    def magnetization(self, axis: str) -> PauliSum:
        out = PauliSum(self.n)
        for j in range(self.n):
            out += PauliSum.single(self.n, j, axis, 1.0 / self.n)
        return out


# ----------------------------------------------------------------------
# concrete models
# ----------------------------------------------------------------------
def dissipative_tfim(
    n: int | None = None,
    edges: Sequence[Tuple[int, int]] | None = None,
    J: float = 1.0,
    h: Coef = 0.5,
    gamma: float = 1.0,
    dissipator: str = "decay",
    gamma_deph: float = 0.0,
    nth: float = 0.0,
    name: str | None = None,
) -> OpenSystem:
    """H = J sum_<ij> Z_i Z_j + h(t) sum_i X_i  with jumps

    dissipator = "decay"     : c_i = sigma_i^-            (rate gamma)
               = "dephasing" : c_i = Z_i                  (rate gamma)
               = "thermal"   : sigma^- at gamma(nth+1), sigma^+ at gamma*nth
    ``gamma_deph`` adds extra Z_i dephasing on top of the chosen dissipator.
    """
    if edges is None:
        edges = chain_edges(n)
    if n is None:
        n = 1 + max(max(e) for e in edges)
    zz = PauliSum(n)
    for i, j in edges:
        zz += PauliSum.two(n, i, "Z", j, "Z", 1.0)
    xf = PauliSum(n)
    for i in range(n):
        xf += PauliSum.single(n, i, "X", 1.0)
    h_parts = [(zz, J), (xf, h)]
    jumps = []
    for i in range(n):
        if dissipator == "decay":
            jumps.append((PauliSum.sigma_minus(n, i), gamma))
        elif dissipator == "dephasing":
            jumps.append((PauliSum.single(n, i, "Z"), gamma))
        elif dissipator == "thermal":
            jumps.append((PauliSum.sigma_minus(n, i), gamma * (nth + 1.0)))
            if nth > 0:
                jumps.append((PauliSum.sigma_plus(n, i), gamma * nth))
        else:
            raise ValueError(dissipator)
        if gamma_deph > 0:
            jumps.append((PauliSum.single(n, i, "Z"), gamma_deph))
    return OpenSystem(n=n, h_parts=h_parts, jumps=jumps, edges=list(edges),
                      name=name or f"dTFIM_{dissipator}_n{n}")


def pulse(h_max: float, t_on: float, t_off: float) -> Callable[[float], float]:
    """sin^2 pulse of the transverse field between t_on and t_off, zero otherwise."""
    def f(t):
        if t <= t_on or t >= t_off:
            return 0.0
        return h_max * np.sin(np.pi * (t - t_on) / (t_off - t_on)) ** 2
    return f


def linear_ramp(h0: float, h1: float, t0: float, t1: float) -> Callable[[float], float]:
    def f(t):
        if t <= t0:
            return h0
        if t >= t1:
            return h1
        return h0 + (h1 - h0) * (t - t0) / (t1 - t0)
    return f


def dissipative_landau_zener(v: float = 1.0, delta: float = 0.5, gamma: float = 0.2, t0: float = -10.0) -> OpenSystem:
    """Single-qubit LZ sweep  H = (v (t+t0)/2) Z + (delta/2) X  with sigma^- decay (time origin shifted)."""
    z = PauliSum.single(1, 0, "Z", 1.0)
    x = PauliSum.single(1, 0, "X", 1.0)
    return OpenSystem(n=1, h_parts=[(z, lambda t: 0.5 * v * (t + t0)), (x, 0.5 * delta)],
                      jumps=[(PauliSum.sigma_minus(1, 0), gamma)], name="dLZ")
