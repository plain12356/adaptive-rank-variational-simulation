"""Feasibility check: weight-proportional shot allocation for one McLachlan step.

States: adaptive pulse runs (n = 6, same model/ansatz as exp_pulse.py) stopped at t = 1, 2, 4.
For each state we compare, at equal TOTAL shots per evaluation, two allocations of shots over the
real-valued Hadamard-test measurements that build M, V_theta, V_alpha:

  uniform  : every measurement gets the same number of shots (the scheme in primitives.py)
  weighted : N_i = N_min + (B - N_min E) w_i / sum w,   w from the mixture weights only
             (T, B families: alpha_a alpha_b;  Q family: alpha_a^2;  A family: alpha_x + alpha_q)

Error metric: HS norm of the error in the state rate drho/dt, i.e.
  sqrt( dthd^T M dthd + |d alpha_dot|^2 )   (M_{alpha theta} = 0),
relative to the exact-primitive solution with the SAME regulariser (so only the allocation differs).
"""
import argparse
import time

import numpy as np

from common import *
from adaptive_lrqte import pulse
from adaptive_lrqte.primitives import PrimitiveEstimator
from adaptive_lrqte.engine import LowRankEngine

n = 6
REG = dict(ac=1e-3, rc=1e-3)


class AllocEstimator(PrimitiveEstimator):
    """mode 'record': run exactly and record per-measurement weights (in call order).
       mode 'sample': consume a list of shot-count arrays in the same order."""

    def __init__(self):
        super().__init__(shots=None, solver="smooth", solver_kw=dict(REG))
        self.mode = "record"
        self.rec = []
        self.queue = []
        self.alpha_full = None

    # --- helpers --------------------------------------------------------------
    def _w_pairs(self, wa, wb, mask_upper):
        return np.add.outer(wa, wb) if mask_upper == "sum" else np.outer(wa, wb)

    def _take(self, shape):
        N = self.queue.pop(0)
        assert N.shape == shape, (N.shape, shape)
        return N

    def _sample(self, x, N):
        p = np.clip((1.0 + x) / 2.0, 0.0, 1.0)
        return 2.0 * self.rng.binomial(N, p) / N - 1.0

    def _herm(self, exact, W):
        """Hermitian matrix: upper off-diag Re & Im, diag Re.  W: weight matrix (R,R)."""
        R = exact.shape[0]
        iu = np.triu_indices(R, 1)
        d = np.arange(R)
        if self.mode == "record":
            self.rec += [W[iu], W[iu], W[d, d]]
            return exact
        out = exact.copy()
        re = self._sample(np.real(exact[iu]), self._take((len(iu[0]),)))
        im = self._sample(np.imag(exact[iu]), self._take((len(iu[0]),)))
        out[iu] = re + 1j * im
        out[(iu[1], iu[0])] = re - 1j * im
        out[d, d] = self._sample(np.real(exact[d, d]), self._take((R,)))
        return out

    # --- measurement hooks ------------------------------------------------------
    def measure_A(self, P, states, exact):
        idx = [self._ctx["basis"].index(s) for s in states]
        w = self.alpha_full[idx]
        return self._herm(exact, np.add.outer(w, w))

    def measure_T(self, exact):
        a = self._a
        W = np.outer(a, a)
        out = exact.copy()
        for k in range(exact.shape[0]):
            out[k] = self._herm(exact[k], W)
        return out

    def measure_Q(self, exact):
        Nn, _, Ra = exact.shape
        iu = np.triu_indices(Nn, 1)
        out = exact.copy()
        for i in range(Ra):
            if self.mode == "record":
                self.rec.append(np.full(len(iu[0]), self._a[i] ** 2))
                continue
            vals = self._sample(exact[:, :, i][iu], self._take((len(iu[0]),)))
            q = out[:, :, i]
            q[iu] = vals
            q.T[iu] = vals
        return out

    def measure_B(self, P, exact):
        a = self._a
        W = np.broadcast_to(np.outer(a, a), exact.shape).ravel()
        if self.mode == "record":
            self.rec += [W.copy(), W.copy()]
            return exact
        re = self._sample(np.real(exact).ravel(), self._take(W.shape))
        im = self._sample(np.imag(exact).ravel(), self._take(W.shape))
        return (re + 1j * im).reshape(exact.shape)

    # --- driver -------------------------------------------------------------------
    def eval_with(self, basis, alpha, theta, t, alloc=None):
        self.alpha_full = np.asarray(alpha, float)
        self._a = self.alpha_full[self.alpha_full > 0]
        if alloc is None:
            self.mode, self.rec = "record", []
        else:
            self.mode, self.queue = "sample", [x.copy() for x in alloc]
        ev = self.evaluate(basis, alpha, theta, t)
        assert not self.queue
        return ev


def allocate(rec, budget, scheme, nmin=1):
    E = sum(len(w) for w in rec)
    if scheme == "uniform":
        s = max(1, int(round(budget / E)))
        return [np.full(len(w), s, dtype=np.int64) for w in rec]
    wall = np.concatenate(rec)
    extra = max(0.0, budget - nmin * E)
    N = nmin + extra * wall / wall.sum()
    N = np.maximum(nmin, np.round(N)).astype(np.int64)
    out, i = [], 0
    for w in rec:
        out.append(N[i:i + len(w)])
        i += len(w)
    return out


def rate_error(ev, ref):
    dth = ev.theta_dot - ref.theta_dot
    da = ev.alpha_dot - ref.alpha_dot
    return float(np.sqrt(max(0.0, dth @ ref.M @ dth) + da @ da))


def rate_norm(ref):
    return float(np.sqrt(max(0.0, ref.theta_dot @ ref.M @ ref.theta_dot) + ref.alpha_dot @ ref.alpha_dot))


def get_states(times=(1.0, 2.0, 4.0)):
    m = dissipative_tfim(n, J=1.0, h=pulse(0.75, 0.0, 2.0), gamma=1.0)
    A = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
    ref = (1 << n) - 1
    out = []
    for T in times:
        cfg = AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3)
        r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), T, 0.02, adaptive=cfg,
                metrics_every=50, record_every=50, solver_kw=dict(ac=1e-6, rc=1e-6))
        out.append(dict(t=T, basis=list(r.basis), alpha=np.array(r.alpha), theta=np.array(r.theta)))
    return m, A, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repetitions", nargs="?", type=int, default=20,
                        help="Independent noise repetitions per allocation and budget")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--figure7a-grid", action="store_true",
                       help="Use all 16 pulse checkpoints at Jt = 0.5, 1.0, ..., 8.0")
    group.add_argument("--times", nargs="+", type=float, help="Use these pulse checkpoints")
    args = parser.parse_args()
    reps = args.repetitions
    if reps < 1:
        parser.error("repetitions must be positive")
    if args.times and any(not np.isfinite(t) or t <= 0 for t in args.times):
        parser.error("checkpoint times must be finite and positive")
    times = np.arange(0.5, 8.5, 0.5) if args.figure7a_grid else args.times
    filename = "shot_alloc_n6.pkl" if times is None else "shot_alloc_checkpoints_n6.pkl"
    t0 = time.time()
    m, A, states = get_states() if times is None else get_states(times)
    print(f"states ready ({time.time()-t0:.0f}s)", flush=True)
    eng = LowRankEngine(m, A)
    results = []
    for st in states:
        est = AllocEstimator()
        est.bind(eng, np.random.default_rng(1))
        b, al, th, t = st["basis"], st["alpha"], st["theta"], st["t"]
        refev = est.eval_with(b, al, th, t)
        rec = est.rec
        E = sum(len(w) for w in rec)
        a = al[al > 0]
        P = float(a @ a)
        wall = np.concatenate(rec)
        pred = E * (wall ** 2).sum() / wall.sum() ** 2
        norm = rate_norm(refev)
        print(f"t={t}: R={len(b)} Ra={len(a)} purity={P:.3f} measurements E={E} "
              f"predicted linear gain={pred:.1f}  |rho_dot|={norm:.3e}", flush=True)
        row = dict(t=t, R=len(b), Ra=len(a), purity=P, E=E, pred_gain=pred, rate_norm=norm,
                   alpha=a, curves={})
        for scheme in ("uniform", "weighted"):
            curve = []
            for spm in (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6):
                B = spm * E
                alloc = allocate(rec, B, scheme)
                errs = [rate_error(est.eval_with(b, al, th, t, alloc), refev) for _ in range(reps)]
                curve.append((B, float(np.sqrt(np.mean(np.square(errs))))))
                print(f"   {scheme:8s} shots/meas={spm:.0e} rms err={curve[-1][1]:.3e} "
                      f"(rel {curve[-1][1]/norm:.2e})  ({time.time()-t0:.0f}s)", flush=True)
            row["curves"][scheme] = curve
        results.append(row)
    save(dict(n=n, reg=REG, reps=reps, results=results), filename)
