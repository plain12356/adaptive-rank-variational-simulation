"""McLachlan equations of motion for the shared-circuit low-rank ansatz (ansatz I).

    rho(alpha, theta) = sum_{x in S} alpha_x U(theta)|x><x|U(theta)^dag ,   |psi_x> = U|x>

Exact (statevector) evaluation of every quantity used by the adaptive-rank algorithm:

* alpha_dot_x = V_x = <psi_x| L[rho] |psi_x>               (M_{alpha alpha} = 1, M_{alpha theta} = 0)
* M_{kj} = 2 Re sum_{ab} a_a a_b <psi_a|d_j psi_b><psi_b|d_k psi_a> + 2 sum_a a_a^2 Re<d_k psi_a|d_j psi_a>
* V_k    = 2 Re sum_a a_a <d_k psi_a| L[rho] |psi_a>
* Tr(L[rho]^2) from the factorisation L[rho] = W C W^dag with W = [Psi, H_eff Psi, c_1 Psi, ...]
* McLachlan residual D^2 = Tr L^2 - 2 V.beta_dot + beta_dot^T M beta_dot
* candidate fluxes V_c = sum_k g_k sum_a a_a |<psi_c|c_k|psi_a>|^2   for every c outside S

Only components with alpha > 0 enter M, V_theta and L[rho]; zero-weight components (just added)
cost nothing beyond their alpha_dot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .ansatz import PauliGateAnsatz
from .linalg import solve_regularized
from .models import OpenSystem
from .paulis import PauliSum


@dataclass
class EvalResult:
    alpha_dot: np.ndarray            # (R,)
    theta_dot: np.ndarray            # (N,)
    V_alpha: np.ndarray
    V_theta: np.ndarray
    M: np.ndarray
    Psi: np.ndarray                  # (dim, R) all components
    active: np.ndarray               # bool (R,)
    trL2: Optional[float] = None
    residual: Optional[float] = None         # D^2 at the chosen (alpha_dot, theta_dot)
    residual_opt: Optional[float] = None     # D^2 with exact pseudo-inverse (diagnostic)
    flux: Optional[np.ndarray] = None        # (dim,) V_c for c not in S (entries for c in S set to 0)
    extras: Dict = field(default_factory=dict)


class LowRankEngine:
    def __init__(self, model: OpenSystem, ansatz: PauliGateAnsatz, solver: str = "smooth",
                 solver_kw: Optional[dict] = None, trace_mode: str = "free",
                 derivative_batch_size: Optional[int] = None):
        """trace_mode: 'free' (alpha_dot = V_alpha, trace leaks, observables renormalised; Santos et al.)
                       'lagrange' (trace-preserving: alpha_dot = V_alpha - mean(V_alpha) over active comps)"""
        self.model = model
        self.ansatz = ansatz
        self.solver = solver
        self.solver_kw = solver_kw or {}
        self.trace_mode = trace_mode
        if derivative_batch_size is not None and derivative_batch_size <= 0:
            raise ValueError("derivative_batch_size must be positive or None")
        self.derivative_batch_size = derivative_batch_size

    # ------------------------------------------------------------------
    @staticmethod
    def metric_block(dA: np.ndarray, dB: np.ndarray, Psi: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Tr(d_A rho  d_B rho) for derivative sets dA (dim,Na,R), dB (dim,Nb,R) of the active components."""
        D, Na, R = dA.shape
        Nb = dB.shape[1]
        PH = Psi.conj().T
        OA = (PH @ dA.reshape(D, Na * R)).reshape(R, Na, R)          # OA[a,k,b] = <psi_a|dA_k psi_b>
        OB = OA if dB is dA else (PH @ dB.reshape(D, Nb * R)).reshape(R, Nb, R)
        aa = np.outer(alpha, alpha)
        t1 = 2.0 * np.real(np.einsum("ajb,bka,ab->jk", OA, OB, aa, optimize=True))
        t2 = np.zeros((Na, Nb))
        for a in range(R):
            t2 += (alpha[a] ** 2) * np.real(dA[:, :, a].conj().T @ dB[:, :, a])
        return t1 + 2.0 * t2

    def apply_L(self, Y: np.ndarray, Psi: np.ndarray, alpha: np.ndarray, t: float, cache=None) -> np.ndarray:
        """L[rho] Y for rho = Psi diag(alpha) Psi^dag."""
        if cache is None:
            cache = self._L_cache(Psi, alpha, t)
        Bh, Bk = cache["Bh"], cache["Bk"]
        out = -1j * Bh @ (alpha[:, None] * (Psi.conj().T @ Y))
        out += 1j * Psi @ (alpha[:, None] * (Bh.conj().T @ Y))
        for (B, g) in Bk:
            out += g * B @ (alpha[:, None] * (B.conj().T @ Y))
        return out

    def _L_cache(self, Psi, alpha, t):
        heff = self.model.Heff_sparse(t)
        Bh = heff @ Psi
        Bk = [(c @ Psi, g) for c, g in self.model.jump_sparse()]
        return {"Bh": Bh, "Bk": Bk}

    def trace_L2(self, Psi, alpha, cache) -> float:
        R = Psi.shape[1]
        blocks = [Psi, cache["Bh"]] + [B for B, _ in cache["Bk"]]
        W = np.concatenate(blocks, axis=1)
        nb = len(blocks)
        C = np.zeros((nb * R, nb * R), dtype=complex)
        Da = np.diag(alpha).astype(complex)
        C[R:2 * R, 0:R] = -1j * Da          # -i Bh D Psi^dag
        C[0:R, R:2 * R] = 1j * Da           # +i Psi D Bh^dag
        for i, (_, g) in enumerate(cache["Bk"]):
            s = (2 + i) * R
            C[s:s + R, s:s + R] = g * Da
        Gm = W.conj().T @ W
        CG = C @ Gm
        return float(np.real(np.trace(CG @ CG)))

    # ------------------------------------------------------------------
    def evaluate(self, basis: Sequence[int], alpha: np.ndarray, theta: np.ndarray, t: float,
                 residual: bool = False, flux: bool = False) -> EvalResult:
        A = self.ansatz
        basis = list(basis)
        alpha = np.asarray(alpha, dtype=float)
        active = alpha > 0.0
        act_idx = [b for b, m in zip(basis, active) if m]
        a_act = alpha[active]

        # Statevectors are cheap compared with all tangent vectors, so keep Psi_act
        # but optionally build derivatives in batches to cap peak memory at large n/Ra.
        if self.derivative_batch_size is None:
            Psi_act, dPsi = A.states_and_derivatives(theta, act_idx)
        else:
            Psi_act = A.states(theta, act_idx)
            dPsi = None
        Psi = np.empty((A.dim, len(basis)), dtype=complex)
        Psi[:, active] = Psi_act
        if np.any(~active):
            Psi[:, ~active] = A.states(theta, [b for b, m in zip(basis, active) if not m])

        cache = self._L_cache(Psi_act, a_act, t)
        LPsi = self.apply_L(Psi, Psi_act, a_act, t, cache)
        V_alpha = np.real(np.einsum("da,da->a", Psi.conj(), LPsi))
        LPsi_act = LPsi[:, active]
        if dPsi is not None:
            V_theta = 2.0 * np.real(np.einsum("dka,da,a->k", dPsi.conj(), LPsi_act, a_act, optimize=True))
            M = self.metric_block(dPsi, dPsi, Psi_act, a_act)
        else:
            N = A.num_parameters
            Ra = len(act_idx)
            OA = np.zeros((Ra, N, Ra), dtype=complex)
            t2 = np.zeros((N, N), dtype=float)
            V_theta = np.zeros(N, dtype=float)
            bs = min(self.derivative_batch_size, max(1, Ra))
            PH = Psi_act.conj().T
            for b0 in range(0, Ra, bs):
                b1 = min(Ra, b0 + bs)
                _, dB = A.states_and_derivatives(theta, act_idx[b0:b1])
                B = b1 - b0
                if N:
                    OA[:, :, b0:b1] = (PH @ dB.reshape(A.dim, N * B)).reshape(Ra, N, B)
                    V_theta += 2.0 * np.real(np.einsum("dkb,db,b->k", dB.conj(),
                                                       LPsi_act[:, b0:b1], a_act[b0:b1], optimize=True))
                    for j in range(B):
                        Dj = dB[:, :, j]
                        t2 += (a_act[b0 + j] ** 2) * np.real(Dj.conj().T @ Dj)
            aa = np.outer(a_act, a_act)
            t1 = 2.0 * np.real(np.einsum("ajb,bka,ab->jk", OA, OA, aa, optimize=True))
            M = t1 + 2.0 * t2
        theta_dot = solve_regularized(M, V_theta, self.solver, **self.solver_kw)

        if self.trace_mode == "free":
            alpha_dot = V_alpha.copy()
        elif self.trace_mode == "lagrange":
            alpha_dot = V_alpha - np.mean(V_alpha)
        else:
            raise ValueError(self.trace_mode)

        out = EvalResult(alpha_dot=alpha_dot, theta_dot=theta_dot, V_alpha=V_alpha, V_theta=V_theta,
                         M=M, Psi=Psi, active=active)
        out.extras["dPsi"] = dPsi
        out.extras["act_idx"] = act_idx
        out.extras["theta"] = np.asarray(theta, dtype=float).copy()
        out.extras["Psi_act"] = Psi_act
        out.extras["a_act"] = a_act
        out.extras["cache"] = cache
        out.extras["LPsi_act"] = LPsi_act

        if residual:
            trL2 = self.trace_L2(Psi_act, a_act, cache)
            out.trL2 = trL2
            out.residual = float(trL2 - 2 * V_alpha @ alpha_dot + alpha_dot @ alpha_dot
                                 - 2 * V_theta @ theta_dot + theta_dot @ M @ theta_dot)
            x = np.linalg.pinv(0.5 * (M + M.T), rcond=1e-10, hermitian=True) @ V_theta
            out.residual_opt = float(trL2 - V_alpha @ V_alpha - V_theta @ x)
        if flux:
            out.flux = self.fluxes(basis, Psi_act, a_act, theta, cache)
        return out

    # ------------------------------------------------------------------
    def fluxes(self, basis, Psi_act, a_act, theta, cache) -> np.ndarray:
        """V_c = <psi_c|L[rho]|psi_c> = sum_k g_k sum_a a_a |<c|U^dag c_k U|a>|^2 for all c (zeroed on S)."""
        Bk = cache["Bk"]
        if not Bk:
            return np.zeros(self.ansatz.dim)
        Y = np.concatenate([B for B, _ in Bk], axis=1)
        Y = self.ansatz.apply_Udag(theta, Y)
        R = Psi_act.shape[1]
        f = np.zeros(self.ansatz.dim)
        for i, (_, g) in enumerate(Bk):
            f += g * (np.abs(Y[:, i * R:(i + 1) * R]) ** 2) @ a_act
        f[np.asarray(basis, dtype=int)] = 0.0
        return f

    def inflow_members(self, basis, alpha, theta, Psi_act, a_act, cache) -> np.ndarray:
        """For x in S: sum_k g_k sum_{a != x} alpha_a |<psi_x|c_k|psi_a>|^2  (flux that would leak if x were dropped)."""
        Bk = cache["Bk"]
        R = len(basis)
        out = np.zeros(R)
        if not Bk:
            return out
        Psi = self.ansatz.states(theta, basis)
        act = np.asarray(alpha) > 0
        act_pos = np.cumsum(act) - 1
        for (B, g) in Bk:
            amp = np.abs(Psi.conj().T @ B) ** 2            # (R, Ra): |<psi_x|c psi_a>|^2
            for x in range(R):
                w = a_act.copy()
                if act[x]:
                    w[act_pos[x]] = 0.0
                out[x] += g * amp[x] @ w
        return out

    def flux_of(self, c: int, Psi_act, a_act, theta) -> float:
        """Flux into a single candidate (hardware-style screening of one state)."""
        psi_c = self.ansatz.states(theta, [c])[:, 0]
        val = 0.0
        for C, g in self.model.jump_sparse():
            amp = psi_c.conj() @ (C @ Psi_act)
            val += g * float(np.sum(a_act * np.abs(amp) ** 2))
        return val

    # ------------------------------------------------------------------
    def growth_scores(self, ev: EvalResult, theta: np.ndarray, pool: Sequence[str],
                      cond: float = 1e-10) -> np.ndarray:
        """Exact residual reduction from appending exp(-i phi P/2) (phi=0) at the end of U, for each P.

        Schur complement:  dD^2 = (V_P - m^T M^+ V_th)^2 / (M_PP - m^T M^+ m)
        """
        Psi_act = ev.extras["Psi_act"]
        a = ev.extras["a_act"]
        dPsi = ev.extras["dPsi"]
        if dPsi is None:
            _, dPsi = self.ansatz.states_and_derivatives(ev.extras["theta"], ev.extras["act_idx"])
        LPsi = ev.extras["LPsi_act"]
        from .paulis import pauli_apply
        W = np.stack([-0.5j * pauli_apply(P, Psi_act) for P in pool], axis=1)   # (dim, Np, R)
        m = self.metric_block(dPsi, W, Psi_act, a)                              # (N, Np)
        D, Np, R = W.shape
        Ow = (Psi_act.conj().T @ W.reshape(D, Np * R)).reshape(R, Np, R)
        aa = np.outer(a, a)
        mpp = 2 * np.real(np.einsum("akb,bka,ab->k", Ow, Ow, aa, optimize=True)) + \
            2 * np.real(np.einsum("dka,dka,a->k", W.conj(), W, a ** 2, optimize=True))
        Vp = 2.0 * np.real(np.einsum("dka,da,a->k", W.conj(), LPsi, a, optimize=True))
        Mp = np.linalg.pinv(0.5 * (ev.M + ev.M.T), rcond=cond, hermitian=True)
        num = Vp - m.T @ (Mp @ ev.V_theta)
        den = mpp - np.einsum("kp,kl,lp->p", m, Mp, m)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(den > 1e-10 * max(1.0, np.max(np.abs(mpp))), num ** 2 / den, 0.0)
        return score

    # ------------------------------------------------------------------
    @staticmethod
    def expectation(ev_or_Psi, alpha: np.ndarray, op: PauliSum) -> float:
        Psi = ev_or_Psi.Psi if isinstance(ev_or_Psi, EvalResult) else ev_or_Psi
        vals = np.real(np.einsum("da,da->a", Psi.conj(), op.apply(Psi)))
        return float(np.dot(alpha, vals) / np.sum(alpha))


def density_matrix(Psi: np.ndarray, alpha: np.ndarray, normalize: bool = True) -> np.ndarray:
    rho = (Psi * alpha[None, :]) @ Psi.conj().T
    if normalize:
        rho /= np.sum(alpha)
    return rho


def residual_operator_factors(eng: LowRankEngine, ev: EvalResult, basis, alpha):
    """Factor the residual operator r = rho_dot(variational) - L[rho] as r = Y G Y^dag.

    Columns of Y: [Psi (all R comps), v_a = sum_k thdot_k d_k psi_a, Psi_act, H_eff Psi_act, c_k Psi_act...].
    """
    alpha = np.asarray(alpha, float)
    act = alpha > 0
    a = alpha[act]
    Ra, R = int(act.sum()), len(basis)
    Psi_act = ev.extras["Psi_act"]
    dPsi = ev.extras["dPsi"]                                           # (dim, N, Ra) or None
    if dPsi is not None:
        V = np.einsum("dka,k->da", dPsi, ev.theta_dot) if dPsi.shape[1] else np.zeros_like(Psi_act)
    else:
        V = np.zeros_like(Psi_act)
        act_idx = ev.extras["act_idx"]
        theta = ev.extras["theta"]
        bs = min(eng.derivative_batch_size or max(1, Ra), max(1, Ra))
        for b0 in range(0, Ra, bs):
            b1 = min(Ra, b0 + bs)
            _, dB = eng.ansatz.states_and_derivatives(theta, act_idx[b0:b1])
            if dB.shape[1]:
                V[:, b0:b1] = np.einsum("dkb,k->db", dB, ev.theta_dot, optimize=True)
    cache = ev.extras["cache"]
    blocks = [ev.Psi, V, Psi_act, cache["Bh"]] + [B for B, _ in cache["Bk"]]
    Y = np.concatenate(blocks, axis=1)
    off = np.cumsum([0] + [b.shape[1] for b in blocks])
    G = np.zeros((Y.shape[1], Y.shape[1]), dtype=complex)
    G[np.arange(R), np.arange(R)] = ev.alpha_dot
    iV, iP, iH = off[1], off[2], off[3]
    Da = np.diag(a).astype(complex)
    G[iV:iV + Ra, iP:iP + Ra] = Da                                     # |v_a><psi_a|
    G[iP:iP + Ra, iV:iV + Ra] = Da                                     # |psi_a><v_a|
    G[iH:iH + Ra, iP:iP + Ra] = 1j * Da                                # -( -i Bh D Psi^dag )
    G[iP:iP + Ra, iH:iH + Ra] = -1j * Da                               # -( +i Psi D Bh^dag )
    for i, (_, g) in enumerate(cache["Bk"]):
        s = off[4 + i]
        G[s:s + Ra, s:s + Ra] = -g * Da                                # -( g c Psi D Psi^dag c^dag )
    return Y, G


def residual_trace_norm(eng: LowRankEngine, ev: EvalResult, basis, alpha) -> tuple:
    """Return (||r||_1 exact, ||r||_2, rank bound) for the residual operator of the current step."""
    Y, G = residual_operator_factors(eng, ev, basis, alpha)
    Q, Rr = np.linalg.qr(Y)
    K = Rr @ G @ Rr.conj().T
    w = np.linalg.eigvalsh(0.5 * (K + K.conj().T))
    # Psi_act is a subset of the columns already present in Psi, so it does not
    # enlarge the column span.  A hardware-known structural bound is therefore
    # R + (K+2) Ra: Psi, velocity, H_eff Psi, and K jump blocks.
    R = len(basis)
    Ra = int(np.sum(np.asarray(alpha) > 0))
    Kjump = len(eng.model.jumps)
    rank_bound = min(Y.shape[0], R + (Kjump + 2) * Ra)
    return float(np.sum(np.abs(w))), float(np.sqrt(np.sum(w ** 2))), rank_bound
