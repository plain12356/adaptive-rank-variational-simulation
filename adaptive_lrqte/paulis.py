"""Pauli-string algebra and fast statevector application.

Conventions
-----------
* ``n`` qubits, basis index ``b`` in ``[0, 2**n)``.
* Bit-string ``format(b, f"0{n}b")``: character ``j`` is qubit ``j`` (qubit 0 is the
  most significant bit).  This matches ``np.kron(P_0, P_1, ..., P_{n-1})``.
* Single-qubit states: ``|0> = (1, 0)``, ``|1> = (0, 1)``; ``Z|1> = -|1>``.
* ``sigma^- = |1><0| = (X - iY)/2`` (it annihilates ``|1>``), so with the paper's
  convention "spin down" = ``|1>`` and the all-down state is ``|11...1>``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, Tuple

import numpy as np
import scipy.sparse as sp

_SINGLE = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

# single-qubit products  a*b = phase * c
_MUL = {}
for a in "IXYZ":
    for b in "IXYZ":
        m = _SINGLE[a] @ _SINGLE[b]
        for c in "IXYZ":
            ph = np.trace(_SINGLE[c].conj().T @ m) / 2
            if abs(ph) > 1e-12:
                _MUL[(a, b)] = (complex(np.round(ph, 12)), c)


def pauli_mul(p: str, q: str) -> Tuple[complex, str]:
    """Return (phase, r) with P Q = phase * R."""
    phase = 1.0 + 0j
    out = []
    for a, b in zip(p, q):
        ph, c = _MUL[(a, b)]
        phase *= ph
        out.append(c)
    return phase, "".join(out)


@lru_cache(maxsize=None)
def _pauli_action(label: str):
    """Return (perm, phase) with (P v)[c] = phase[c] * v[perm[c]]."""
    n = len(label)
    dim = 1 << n
    xmask = 0
    zmask = 0
    ny = 0
    for j, ch in enumerate(label):
        bit = 1 << (n - 1 - j)
        if ch in "XY":
            xmask |= bit
        if ch in "ZY":
            zmask |= bit
        if ch == "Y":
            ny += 1
    idx = np.arange(dim, dtype=np.int64)
    src = idx ^ xmask
    # P|b> = i^{ny} (-1)^{popcount(b & zmask)} |b ^ xmask>, b = src
    pc = np.zeros(dim, dtype=np.int64)
    t = src & zmask
    while np.any(t):
        pc += t & 1
        t >>= 1
    phase = (1j ** ny) * np.where(pc % 2 == 0, 1.0, -1.0)
    return src, phase.astype(complex), xmask, zmask


def pauli_apply(label: str, v: np.ndarray) -> np.ndarray:
    """Apply Pauli string to vector(s); ``v`` has shape (dim,) or (dim, m) or (..., dim, m)."""
    perm, phase, _, _ = _pauli_action(label)
    if v.ndim == 1:
        return phase * v[perm]
    if v.ndim == 2:
        return phase[:, None] * v[perm, :]
    return phase[:, None] * v[..., perm, :]


def pauli_is_diagonal(label: str) -> bool:
    return all(c in "IZ" for c in label)


def pauli_diag(label: str) -> np.ndarray:
    perm, phase, xmask, _ = _pauli_action(label)
    assert xmask == 0
    return phase.real.copy()


def pauli_matrix(label: str) -> np.ndarray:
    m = np.array([[1.0 + 0j]])
    for ch in label:
        m = np.kron(m, _SINGLE[ch])
    return m


def pauli_sparse(label: str) -> sp.csr_matrix:
    perm, phase, _, _ = _pauli_action(label)
    dim = len(perm)
    # row c, col perm[c]
    return sp.csr_matrix((phase, (np.arange(dim), perm)), shape=(dim, dim))


class PauliSum:
    """Operator  sum_P coeff_P * P  stored as an ordered dict label -> complex coefficient."""

    def __init__(self, n: int, terms: Dict[str, complex] | Iterable[Tuple[str, complex]] | None = None):
        self.n = n
        self.terms: Dict[str, complex] = {}
        if terms is None:
            return
        items = terms.items() if isinstance(terms, dict) else terms
        for lab, c in items:
            self.add(lab, c)

    # --- construction -------------------------------------------------
    def add(self, label: str, coeff: complex):
        assert len(label) == self.n, (label, self.n)
        self.terms[label] = self.terms.get(label, 0.0) + complex(coeff)
        return self

    @staticmethod
    def single(n: int, site: int, ch: str, coeff: complex = 1.0) -> "PauliSum":
        lab = ["I"] * n
        lab[site] = ch
        return PauliSum(n, {"".join(lab): coeff})

    @staticmethod
    def two(n: int, i: int, a: str, j: int, b: str, coeff: complex = 1.0) -> "PauliSum":
        lab = ["I"] * n
        lab[i] = a
        lab[j] = b
        return PauliSum(n, {"".join(lab): coeff})

    @staticmethod
    def sigma_minus(n: int, site: int) -> "PauliSum":
        """|1><0| on ``site``  = (X - iY)/2."""
        s = PauliSum.single(n, site, "X", 0.5)
        s += PauliSum.single(n, site, "Y", -0.5j)
        return s

    @staticmethod
    def sigma_plus(n: int, site: int) -> "PauliSum":
        """|0><1| on ``site`` = (X + iY)/2."""
        s = PauliSum.single(n, site, "X", 0.5)
        s += PauliSum.single(n, site, "Y", 0.5j)
        return s

    # --- algebra ------------------------------------------------------
    def copy(self) -> "PauliSum":
        return PauliSum(self.n, dict(self.terms))

    def __iadd__(self, other: "PauliSum"):
        for lab, c in other.terms.items():
            self.add(lab, c)
        return self

    def __add__(self, other: "PauliSum"):
        out = self.copy()
        out += other
        return out

    def __mul__(self, scalar: complex):
        return PauliSum(self.n, {k: v * scalar for k, v in self.terms.items()})

    __rmul__ = __mul__

    def __matmul__(self, other: "PauliSum") -> "PauliSum":
        return self.product(other)

    def product(self, other: "PauliSum", tol: float = 1e-13) -> "PauliSum":
        """Multiply Pauli expansions, dropping only coefficients at or below tol."""
        out = PauliSum(self.n)
        for p, a in self.terms.items():
            for q, b in other.terms.items():
                ph, r = pauli_mul(p, q)
                out.add(r, a * b * ph)
        return out.simplify(tol)

    def dagger(self) -> "PauliSum":
        return PauliSum(self.n, {k: np.conj(v) for k, v in self.terms.items()})

    def simplify(self, tol: float = 1e-13) -> "PauliSum":
        self.terms = {k: v for k, v in self.terms.items() if abs(v) > tol}
        return self

    # --- representations ---------------------------------------------
    def to_sparse(self) -> sp.csr_matrix:
        dim = 1 << self.n
        out = sp.csr_matrix((dim, dim), dtype=complex)
        for lab, c in self.terms.items():
            out = out + c * pauli_sparse(lab)
        return out.tocsr()

    def to_dense(self) -> np.ndarray:
        return self.to_sparse().toarray()

    def apply(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v, dtype=complex)
        for lab, c in self.terms.items():
            out += c * pauli_apply(lab, v)
        return out

    def labels(self):
        return list(self.terms.keys())

    def __len__(self):
        return len(self.terms)

    def __repr__(self):
        return "PauliSum(" + ", ".join(f"{v:.3g}*{k}" for k, v in self.terms.items()) + ")"


def bitstring(b: int, n: int) -> str:
    return format(b, f"0{n}b")


def index_of(bits: str) -> int:
    return int(bits, 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
