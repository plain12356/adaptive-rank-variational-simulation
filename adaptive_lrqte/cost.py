"""Quantum-cost model: number of distinct Hadamard-test circuits (one real number each).

Counts follow the primitive amplitudes actually needed by the estimator in ``primitives.py``
(see Santos et al., App. C/D, and Table 1):

  G   <psi_a|d_k psi_b>, a,b active          antisymmetric in (a,b) up to conj -> N * Ra^2 circuits
  Q   Re<d_k psi_a|d_j psi_a>, k<j           diagonal k=j is 1/4 for Pauli generators -> Ra*N(N-1)/2
  A   <psi_x|P|psi_q>, x in S, q active      for every non-identity Pauli P of L   -> nP*(2*R*Ra - Ra)
  B   <d_k psi_a|P|psi_q>, a,q active        for every non-identity left Pauli of L -> 2*N*nPl*Ra^2
  L2  Tr(L[rho]^2) (checkpoints only)        Pauli products Q_r P_s               -> nPP*Ra^2 (Re only)
  F   flux of one candidate c                jump Paulis  <psi_c|P|psi_a>          -> 2*nPj*Ra
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import OpenSystem
from .paulis import pauli_mul


@dataclass
class PauliCounts:
    nP: int     # distinct non-identity Paulis appearing in L (left or right)
    nPl: int    # distinct non-identity left Paulis
    nPP: int    # distinct non-identity Pauli products Q_r P_s
    nPj: int    # distinct non-identity Paulis in the jump operators


def pauli_counts(model: OpenSystem, t: float = 0.0) -> PauliCounts:
    terms = model.liouvillian_pauli_terms(t)
    ident = "I" * model.n
    left = {p for _, p, _ in terms if p != ident}
    right = {q for _, _, q in terms if q != ident}
    prods = set()
    for _, p, q in terms:
        for _, p2, q2 in terms:
            prods.add(pauli_mul(q, p2)[1])
    prods.discard(ident)
    pj = set()
    for op, _ in model.jumps:
        pj |= {l for l in op.terms if l != ident}
    return PauliCounts(nP=len(left | right), nPl=len(left), nPP=len(prods), nPj=len(pj))


def circuits_per_eval(N: int, R: int, Ra: int, pc: PauliCounts) -> int:
    g = N * Ra * Ra
    q = Ra * N * (N - 1) // 2
    a = pc.nP * (2 * R * Ra - Ra)
    b = 2 * N * pc.nPl * Ra * Ra
    return int(g + q + a + b)


def circuits_trace_L2(Ra: int, pc: PauliCounts) -> int:
    return int(pc.nPP * Ra * Ra)


def circuits_flux(n_candidates: int, Ra: int, pc: PauliCounts) -> int:
    return int(2 * pc.nPj * Ra * n_candidates)
