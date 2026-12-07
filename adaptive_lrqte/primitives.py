"""Hardware-faithful estimator: M, V, Tr L^2 and fluxes assembled from Hadamard-test primitives.

Every primitive is a matrix element  <b0|b1>  of two circuit branches, with real and imaginary parts in
[-1, 1]; a Hadamard test with N shots returns  2 k/N - 1,  k ~ Binomial(N, (1 + x)/2)  for each part.
The families (Santos et al. App. D, our ``qiskit_circuits.py`` builds the actual circuits):

  T[k,a,b] = <x_a|U_{k:1}^dag P_k U_{k:1}|x_b>               G = <psi_a|d_k psi_b> = (-i/2) T
  Q[k,j,a] = Re <x_a|Ut_k^dag Ut_j|x_a>                        Re<d_k psi_a|d_j psi_a> = Q/4
  A^P[x,q] = <psi_x|P|psi_q>                                   (P from the Pauli form of L)
  B^P[k,a,q] = <x_a|U_{k:1}^dag P_k U_{N:k+1}^dag P U|x_q>     <d_k psi_a|P|psi_q> = (i/2) B

With ``shots=None`` the estimator is exact and reproduces ``LowRankEngine`` (tested).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .engine import EvalResult, LowRankEngine
from .linalg import solve_regularized
from .paulis import pauli_apply, pauli_mul


class PrimitiveEstimator:
    def __init__(self, shots: Optional[int] = None, unbiased_flux: bool = True,
                 solver: str = "smooth", solver_kw: Optional[dict] = None):
        """Default regulariser: smooth spectral cut-off at ac = rc = 1/sqrt(shots) (drops the negative
        eigenvalues that noisy M acquires; Tikhonov/diagonal shift fail when M is indefinite)."""
        self.shots = shots
        self.unbiased_flux = unbiased_flux
        self.solver = solver
        if solver_kw is None:
            c = 1e-6 if shots is None else max(1e-6, 1.0 / np.sqrt(shots))
            solver_kw = {"ac": c, "rc": c} if solver == "smooth" else {"lam": c}
        self.solver_kw = solver_kw
        self.eng: Optional[LowRankEngine] = None
        self.rng = np.random.default_rng(0)

    def bind(self, eng: LowRankEngine, rng):
        self.eng = eng
        self.rng = rng

    # ------------------------------------------------------------------
    def _noisy_real(self, x: np.ndarray, shots: Optional[int] = None) -> np.ndarray:
        N = self.shots if shots is None else shots
        if N is None:
            return np.asarray(x, dtype=float)
        p = np.clip((1.0 + np.asarray(x, dtype=float)) / 2.0, 0.0, 1.0)
        return 2.0 * self.rng.binomial(N, p) / N - 1.0

    def _noisy(self, z: np.ndarray, real_only_mask=None, shots=None) -> np.ndarray:
        if (self.shots if shots is None else shots) is None:
            return np.asarray(z, dtype=complex)
        re = self._noisy_real(np.real(z), shots)
        im = self._noisy_real(np.imag(z), shots)
        out = re + 1j * im
        if real_only_mask is not None:
            out = np.where(real_only_mask, re + 0j, out)
        return out

    def _noisy_hermitian(self, H: np.ndarray) -> np.ndarray:
        """Sample upper triangle (diag real) of a Hermitian amplitude matrix, mirror the rest."""
        if self.shots is None:
            return H
        R = H.shape[0]
        out = self._noisy(H)
        iu = np.tril_indices(R, -1)
        out[iu] = np.conj(out.T[iu])
        d = np.arange(R)
        out[d, d] = self._noisy_real(np.real(np.diag(H)))
        return out

    # ------------------------------------------------------------------
    # measurement back-end (override in QiskitEstimator).  Inputs are the exact amplitudes.
    # ------------------------------------------------------------------
    def measure_A(self, P, states, exact):          # Hermitian matrix <psi_x|P|psi_q>, x,q in states
        return self._noisy_hermitian(exact)

    def measure_T(self, exact):                     # (N, Ra, Ra), T[k,b,a] = conj(T[k,a,b])
        if self.shots is None:
            return exact
        N, Ra, _ = exact.shape
        Tn = self._noisy(exact)
        iu = np.tril_indices(Ra, -1)
        d = np.arange(Ra)
        for k in range(N):
            Tk = Tn[k]
            Tk[iu] = np.conj(Tk.T[iu])
            Tk[d, d] = self._noisy_real(np.real(np.diag(exact[k])))
        return Tn

    def measure_Q(self, exact):                     # (N, N, Ra) real symmetric, unit diagonal
        if self.shots is None:
            return exact
        out = exact.copy()
        N = exact.shape[0]
        iu = np.triu_indices(N, 1)
        for i in range(exact.shape[2]):
            q = out[:, :, i]
            vals = self._noisy_real(q[iu])
            q[iu] = vals
            q.T[iu] = vals
            q[np.arange(N), np.arange(N)] = 1.0
        return out

    def measure_B(self, P, exact):                  # (N, Ra, Ra) complex
        return self._noisy(exact)

    def measure_jump(self, P, rows, exact, shots):  # (len(rows), Ra): <psi_c|P|psi_a>
        return self._noisy(exact, shots=shots)

    # ------------------------------------------------------------------
    def evaluate(self, basis, alpha, theta, t, residual=False, flux=False) -> EvalResult:
        eng = self.eng
        A = eng.ansatz
        model = eng.model
        basis = list(basis)
        alpha = np.asarray(alpha, dtype=float)
        active = alpha > 0
        a = alpha[active]
        Ra, R = int(active.sum()), len(basis)
        act_pos = np.nonzero(active)[0]
        Psi_act, dPsi = A.states_and_derivatives(theta, [b for b, m in zip(basis, active) if m])
        Psi = np.empty((A.dim, R), dtype=complex)
        Psi[:, active] = Psi_act
        if np.any(~active):
            Psi[:, ~active] = A.states(theta, [b for b, m in zip(basis, active) if not m])
        N = A.num_parameters
        terms = model.liouvillian_pauli_terms(t)
        ident = "I" * model.n
        paulis = sorted({p for _, p, _ in terms} | {q for _, _, q in terms})
        left = sorted({p for _, p, _ in terms if p != ident})

        # ---- A^P on S x S (Hermitian) --------------------------------------------
        self._ctx = dict(theta=np.asarray(theta, float), basis=basis,
                         act_basis=[b for b, m in zip(basis, active) if m])
        Amat = {}
        for P in paulis:
            if P == ident:
                Amat[P] = np.eye(R, dtype=complex)
            else:
                Amat[P] = self.measure_A(P, basis, Psi.conj().T @ pauli_apply(P, Psi))

        # ---- V_alpha ----------------------------------------------------------------
        V_alpha = np.zeros(R)
        for c, P, Qp in terms:
            AP = Amat[P][:, act_pos]           # (R, Ra)  <psi_x|P|psi_q>
            AQ = Amat[Qp][act_pos, :]          # (Ra, R)  <psi_q|Q|psi_x>
            V_alpha += np.real(c * np.einsum("xq,q,qx->x", AP, a, AQ))

        # ---- G (T family) and M -----------------------------------------------------
        T = self.measure_T(2j * np.einsum("da,dkb->kab", Psi_act.conj(), dPsi))      # T = 2i G
        G = -0.5j * T
        aa = np.outer(a, a)
        t1 = 2.0 * np.real(np.einsum("jab,kba,ab->jk", G, G, aa))
        Qx = np.zeros((N, N, Ra))
        for i in range(Ra):
            Qx[:, :, i] = 4.0 * np.real(dPsi[:, :, i].conj().T @ dPsi[:, :, i])   # Re<x|Ut_k^dag Ut_j|x>
        Qx = self.measure_Q(Qx)
        t2 = 2.0 * np.einsum("jka,a->jk", Qx / 4.0, a ** 2)
        M = t1 + t2

        # ---- B family and V_theta -----------------------------------------------------
        V_theta = np.zeros(N)
        Bmat = {}
        for P in left:
            PPsi = pauli_apply(P, Psi_act)
            B = -2j * np.einsum("dka,dq->kaq", dPsi.conj(), PPsi)        # <d_k psi_a|P|psi_q> = (i/2) B
            Bmat[P] = 0.5j * self.measure_B(P, B)
        for c, P, Qp in terms:
            if P == ident:
                Bk = np.conj(np.transpose(G, (0, 2, 1)))                   # <d_k psi_a|psi_q> = conj(G[k,q,a])
            else:
                Bk = Bmat[P]
            AQ = Amat[Qp][np.ix_(act_pos, act_pos)]                        # <psi_q|Q|psi_a>
            V_theta += 2.0 * np.real(c * np.einsum("kaq,q,qa,a->k", Bk, a, AQ, a))

        theta_dot = solve_regularized(M, V_theta, self.solver, **self.solver_kw)
        alpha_dot = V_alpha.copy() if eng.trace_mode == "free" else V_alpha - np.mean(V_alpha)
        out = EvalResult(alpha_dot=alpha_dot, theta_dot=theta_dot, V_alpha=V_alpha, V_theta=V_theta, M=M,
                         Psi=Psi, active=active)
        out.extras.update(dict(Psi_act=Psi_act, a_act=a, dPsi=dPsi, cache=eng._L_cache(Psi_act, a, t)))

        if residual:
            prods = {}
            trL2 = 0.0
            Aact = {}
            for c1, P1, Q1 in terms:
                for c2, P2, Q2 in terms:
                    ph1, L1 = pauli_mul(Q1, P2)
                    ph2, L2 = pauli_mul(Q2, P1)
                    for Lb in (L1, L2):
                        if Lb not in Aact:
                            if Lb == ident:
                                Aact[Lb] = np.eye(Ra, dtype=complex)
                            else:
                                Aact[Lb] = self.measure_A(Lb, self._ctx["act_basis"],
                                                          Psi_act.conj().T @ pauli_apply(Lb, Psi_act))
                    trL2 += np.real(c1 * c2 * ph1 * ph2 *
                                    np.einsum("ab,ba,a,b->", Aact[L1], Aact[L2], a, a))
            out.trL2 = float(trL2)
            out.residual = float(trL2 - 2 * V_alpha @ alpha_dot + alpha_dot @ alpha_dot
                                 - 2 * V_theta @ theta_dot + theta_dot @ M @ theta_dot)
            x = np.linalg.pinv(0.5 * (M + M.T), rcond=1e-6, hermitian=True) @ V_theta
            out.residual_opt = float(trL2 - V_alpha @ V_alpha - V_theta @ x)
        if flux:
            out.flux = self.fluxes(basis, Psi_act, a, theta)
        return out

    # ------------------------------------------------------------------
    def _jump_amplitudes(self, Psi_act, theta, rows=None):
        """amp[k][c, a] = <psi_c|c_k|psi_a> estimated from noisy Pauli amplitudes."""
        eng = self.eng
        amps = []
        for op, g in eng.model.jumps:
            acc = [0.0, 0.0] if self.unbiased_flux and self.shots is not None else [0.0]
            for P, coef in op.terms.items():
                Y = eng.ansatz.apply_Udag(theta, pauli_apply(P, Psi_act))      # <c|U^dag P U|a>
                rws = np.arange(eng.ansatz.dim) if rows is None else np.asarray(rows)
                Y = Y[rws]
                for i in range(len(acc)):
                    sh = None if self.shots is None else (self.shots // len(acc))
                    acc[i] = acc[i] + coef * self.measure_jump(P, rws, Y, sh)
            amps.append((acc, g))
        return amps

    def fluxes(self, basis, Psi_act, a, theta) -> np.ndarray:
        f = np.zeros(self.eng.ansatz.dim)
        for acc, g in self._jump_amplitudes(Psi_act, theta):
            if len(acc) == 2:   # unbiased |z|^2 estimate from two independent halves
                f += g * np.real(acc[0] * np.conj(acc[1])) @ a
            else:
                f += g * (np.abs(acc[0]) ** 2) @ a
        f[np.asarray(basis, dtype=int)] = 0.0
        return f

    def inflow_members(self, basis, alpha, theta, Psi_act, a_act, cache) -> np.ndarray:
        rows = np.asarray(basis, dtype=int)
        act = np.asarray(alpha) > 0
        act_pos = np.cumsum(act) - 1
        out = np.zeros(len(basis))
        for acc, g in self._jump_amplitudes(Psi_act, theta, rows=rows):
            if len(acc) == 2:
                w2 = np.real(acc[0] * np.conj(acc[1]))
            else:
                w2 = np.abs(acc[0]) ** 2
            for x in range(len(basis)):
                w = a_act.copy()
                if act[x]:
                    w[act_pos[x]] = 0.0
                out[x] += g * w2[x] @ w
        return out
