"""Residual operator factorisation and the trace-norm certificate."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from adaptive_lrqte import (AdaptiveConfig, ExactCache, LowRankEngine, basis_density, chain_edges,
                            dissipative_tfim, layered_ansatz, pulse, run)
from adaptive_lrqte.engine import residual_trace_norm
from bruteforce import fd_drho, lindblad_dense, rho_of


def test_residual_trace_norm_matches_dense():
    rng = np.random.default_rng(2)
    n = 3
    m = dissipative_tfim(n, J=1.0, h=0.7, gamma=0.8, gamma_deph=0.2)
    A = layered_ansatz(n, chain_edges(n), 2, single=("X", "Y"))
    th = rng.normal(size=A.num_parameters)
    basis = [7, 6, 5, 3]
    al = np.array([0.6, 0.25, 0.15, 0.0])
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, al, th, 0.0, residual=True)
    dr = fd_drho(A, basis, al, th)
    rdot = sum(ev.alpha_dot[i] * np.outer(ev.Psi[:, i], ev.Psi[:, i].conj()) for i in range(len(basis)))
    rdot = rdot + sum(ev.theta_dot[k] * dr[k] for k in range(len(dr)))
    r = rdot - lindblad_dense(m, rho_of(A, basis, al, th))
    t1, t2, rb = residual_trace_norm(eng, ev, basis, al)
    assert abs(t1 - np.abs(np.linalg.eigvalsh(r)).sum()) < 1e-7
    assert abs(t2 ** 2 - ev.residual) < 1e-7
    assert t1 <= np.sqrt(rb) * t2 + 1e-12


def test_certificate_bounds_trace_distance():
    n = 4
    m = dissipative_tfim(n, J=1.0, h=pulse(0.75, 0.0, 2.0), gamma=1.0)
    A = layered_ansatz(n, chain_edges(n), 2, single=("X", "Y"))
    T, dt = 4.0, 0.01
    ex = ExactCache(m, basis_density(n, "1111"), T, 5 * dt)
    for cfg in (None, AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3)):
        b = [15] if cfg else [15, 14, 13, 11, 7]
        a = [1.0] + [0.0] * (len(b) - 1)
        r = run(m, A, b, a, np.zeros(A.num_parameters), T, dt, adaptive=cfg, exact=ex, metrics_every=5,
                record_every=5)
        td, cert, hw = r.arr("trace_dist"), r.arr("cert"), r.arr("cert_hw")
        assert np.all(td <= cert + 1e-9), (td - cert).max()
        assert np.all(cert <= hw + 1e-12)


def test_positivity_projection_is_recorded_and_added_to_certificate():
    """Accepted endpoint clipping is an explicit trace-norm cost, not a hidden projection."""
    n = 1
    m = dissipative_tfim(n, J=0.0, h=0.0, gamma=10.0)
    A = layered_ansatz(n, chain_edges(n), 0)
    r = run(m, A, [0, 1], [0.1, 0.9], np.zeros(0), T=0.2, dt=0.2, integrator="euler")
    assert abs(r.rec["clip_mass"][-1] - 0.1) < 1e-12
    assert any(e.get("kind") == "positivity_projection" for e in r.events)
    # The projection changes the unnormalised state by 0.1 in trace norm; after
    # projection the trace is 1.1, so the normalised certificate contribution is 0.1/1.1.
    assert r.rec["cert"][-1] >= 0.1 / 1.1 - 1e-12


def test_residual_rank_bound_uses_redundant_active_block_tightening():
    n = 3
    m = dissipative_tfim(n, J=1.0, h=0.4, gamma=0.7)
    A = layered_ansatz(n, chain_edges(n), 1, single=("X", "Y"))
    basis = [7, 6, 5]
    alpha = np.array([0.7, 0.3, 0.0])
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, alpha, np.zeros(A.num_parameters), 0.0, residual=True)
    _, _, rb = residual_trace_norm(eng, ev, basis, alpha)
    R, Ra, K = len(basis), int(np.sum(alpha > 0)), len(m.jumps)
    assert rb == min(1 << n, R + (K + 2) * Ra)
