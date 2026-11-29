"""Checks of the engine against brute force and of the identities of the proposal (Sec. 2, step 3)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from adaptive_lrqte import (AdaptiveConfig, ExactCache, LowRankEngine, basis_density, chain_edges,
                            dissipative_tfim, layered_ansatz, operator_pool, run, square_edges)
from adaptive_lrqte.engine import density_matrix
from adaptive_lrqte.exact import exact_dynamics, trace_distance
from adaptive_lrqte.models import linear_ramp, OpenSystem
from adaptive_lrqte.paulis import PauliSum
from bruteforce import fd_drho, lindblad_dense, rho_of


def _instance(seed=0, n=4, dissipator="decay", deph=0.3, td=False):
    rng = np.random.default_rng(seed)
    h = linear_ramp(0.2, 1.3, 0.0, 1.0) if td else 0.5
    m = dissipative_tfim(n, J=1.0, h=h, gamma=0.7, dissipator=dissipator, gamma_deph=deph, nth=0.3)
    A = layered_ansatz(n, chain_edges(n), 2, single=("X", "Y"))
    th = rng.normal(size=A.num_parameters)
    basis = [15, 14, 13, 11, 7][: min(5, 1 << n)]
    al = np.array([0.6, 0.2, 0.1, 0.05, 0.0])
    return m, A, th, basis, al


@pytest.mark.parametrize("diss", ["decay", "dephasing", "thermal"])
@pytest.mark.parametrize("td", [False, True])
def test_engine_vs_bruteforce(diss, td):
    m, A, th, basis, al = _instance(1, dissipator=diss, td=td)
    t = 0.37
    eng = LowRankEngine(m, A, solver="cutoff", solver_kw={"rcond": 1e-12})
    ev = eng.evaluate(basis, al, th, t, residual=True, flux=True)
    rho = rho_of(A, basis, al, th)
    L = lindblad_dense(m, rho, t)
    dr = fd_drho(A, basis, al, th)
    Mb = np.array([[np.trace(a @ b).real for b in dr] for a in dr])
    Vb = np.array([np.trace(a @ L).real for a in dr])
    assert np.allclose(Mb, ev.M, atol=1e-8)
    assert np.allclose(Vb, ev.V_theta, atol=1e-8)
    Va = np.array([(ev.Psi[:, i].conj() @ L @ ev.Psi[:, i]).real for i in range(len(basis))])
    assert np.allclose(Va, ev.V_alpha, atol=1e-12)
    assert abs(np.trace(L @ L).real - ev.trL2) < 1e-10
    drho = sum(ev.alpha_dot[i] * np.outer(ev.Psi[:, i], ev.Psi[:, i].conj()) for i in range(len(basis)))
    drho = drho + sum(ev.theta_dot[k] * dr[k] for k in range(len(dr)))
    assert abs(np.linalg.norm(drho - L) ** 2 - ev.residual) < 1e-8
    Pall = A.states(th, list(range(16)))
    f = np.array([(Pall[:, c].conj() @ L @ Pall[:, c]).real for c in range(16)])
    f[basis] = 0
    assert np.allclose(f, ev.flux, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_addition_identity_and_leakage(seed):
    """D^2_{S+c} = D^2_S - V_c^2  and  Gamma_leak = sum_{c not in S} V_c."""
    m, A, th, basis, al = _instance(seed)
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, al, th, 0.0, residual=True, flux=True)
    leak = -ev.V_alpha.sum()
    assert abs(leak - ev.flux.sum()) < 1e-12
    for c in range(16):
        if c in basis:
            continue
        ev2 = eng.evaluate(basis + [c], np.append(al, 0.0), th, 0.0, residual=True)
        assert abs(ev2.residual_opt - (ev.residual_opt - ev.flux[c] ** 2)) < 1e-10
        assert abs(ev2.V_alpha[-1] - ev.flux[c]) < 1e-12


def test_residual_splitting():
    """D^2 = D^2_circuit + sum_c V_c^2 with D^2_circuit the residual with every basis state available."""
    m, A, th, basis, al = _instance(3)
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, al, th, 0.0, residual=True, flux=True)
    rest = [c for c in range(16) if c not in basis]
    evall = eng.evaluate(basis + rest, np.concatenate([al, np.zeros(len(rest))]), th, 0.0, residual=True)
    assert abs(ev.residual_opt - (evall.residual_opt + np.sum(ev.flux ** 2))) < 1e-10
    assert np.sum(ev.flux ** 2) <= ev.flux.sum() ** 2 + 1e-15


def test_removal_trace_distance():
    m, A, th, basis, al = _instance(4)
    al = np.array([0.5, 0.3, 0.15, 0.05, 0.02])
    Psi = A.states(th, basis)
    lam = al / al.sum()
    rho = density_matrix(Psi, al)
    for x in range(len(basis)):
        a2 = al.copy(); a2[x] = 0
        rho2 = density_matrix(Psi, a2)
        assert abs(trace_distance(rho, rho2) - lam[x]) < 1e-12


def test_growth_scores_exact():
    m, A, th, basis, al = _instance(5)
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, al, th, 0.0, residual=True)
    pool = operator_pool(4, chain_edges(4))[:12]
    sc = eng.growth_scores(ev, th, pool)
    for P, s in zip(pool, sc):
        A2 = A.copy(); A2.append(P)
        ev2 = LowRankEngine(m, A2).evaluate(basis, al, np.append(th, 0.0), 0.0, residual=True)
        assert abs((ev.residual_opt - ev2.residual_opt) - s) < 1e-7


def test_exact_dynamics_vs_qutip():
    qutip = pytest.importorskip("qutip")
    n = 3
    m = dissipative_tfim(n, J=1.0, h=0.5, gamma=1.0, gamma_deph=0.2)
    rho0 = basis_density(n, "111")
    times = np.linspace(0, 2, 11)
    ours = exact_dynamics(m, rho0, times)
    H = qutip.Qobj(m.H_sparse().toarray())
    cops = [np.sqrt(g) * qutip.Qobj(c.toarray()) for c, g in m.jump_sparse()]
    res = qutip.mesolve(H, qutip.Qobj(rho0), times, c_ops=cops, options={"atol": 1e-12, "rtol": 1e-10})
    for r1, r2 in zip(ours, res.states):
        assert np.abs(r1 - r2.full()).max() < 1e-7


def test_amplitude_damping_is_exact():
    """Single qubit, H=0, sigma^- decay from |0>: adaptive run must add |1> and follow exp(-gamma t)."""
    m = OpenSystem(n=1, h_parts=[(PauliSum.single(1, 0, "X"), 0.0)],
                   jumps=[(PauliSum.sigma_minus(1, 0), 0.8)])
    A = layered_ansatz(1, [], 1)
    res = run(m, A, [0], [1.0], np.zeros(A.num_parameters), 2.0, 0.01,
              adaptive=AdaptiveConfig(check_every=1, check_every_fast=1, discovery="exact", max_add=1))
    lam0 = res.alpha[res.basis.index(0)] / res.alpha.sum()
    assert sorted(res.basis) == [0, 1]
    assert abs(lam0 - np.exp(-0.8 * 2.0)) < 2e-3      # |1> is added after the first step (leaked weight)


def test_fixed_full_rank_matches_exact():
    """With the full basis and a trivial circuit, pure dephasing+decay without H is reproduced exactly."""
    n = 2
    m = dissipative_tfim(n, J=0.0, h=0.0, gamma=0.5, gamma_deph=0.3)
    A = layered_ansatz(n, chain_edges(n), 1)
    basis = list(range(4))
    al = np.array([1.0, 0, 0, 0])
    ex = ExactCache(m, basis_density(n, "00"), 1.0, 0.05)
    res = run(m, A, basis, al, np.zeros(A.num_parameters), 1.0, 0.01, exact=ex, metrics_every=5)
    assert np.nanmax(res.arr("trace_dist")) < 1e-6
