"""Trajectory-level test of weight-proportional shot allocation (pulse model, adaptive rank).

Every McLachlan evaluation gets the same total shot budget  B = spm * E  (E = number of real-valued
Hadamard-test measurements in that evaluation).  'uniform' spends spm shots on each; 'weighted' spreads B
in proportion to the mixture weights (see exp_shot_alloc.py).  Jump-sampling (flux) measurements use spm
shots in both schemes.  Same regulariser (smooth cut-off at 1/sqrt(spm)) and same noise-scaled adaptive
thresholds in both schemes, so the only difference is where the shots go.

usage: python exp_shot_alloc_traj.py n [nproc]
"""
import sys
from multiprocessing import Pool

from common import *
from adaptive_lrqte import pulse
from exp_shot_alloc import AllocEstimator, allocate

n = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ != "exp_shot_alloc_traj" else 6
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 and __name__ != "exp_shot_alloc_traj" else 2
T, dt, me = float(__import__('os').environ.get('TEND', 8.0)), 0.02, 5
SPM = [1e4, 1e5, 1e6]
SEEDS = [0, 1, 2]


class TrajAlloc(AllocEstimator):
    def __init__(self, scheme, spm, reg=None):
        super().__init__()
        self.scheme, self.spm = scheme, spm
        self.shots = int(spm)                       # used only by the (uniform) jump-sampling hooks
        c = 1.0 / np.sqrt(spm) if reg is None else reg
        self.solver_kw = dict(ac=c, rc=c)
        self.total_shots = 0.0  # legacy field for the allocated McLachlan measurements
        self.screening_shots = 0

    def measure_jump(self, P, rows, exact, shots):
        # PrimitiveEstimator measures the real and imaginary parts for every entry.
        self.screening_shots += 2 * exact.size * shots
        return super().measure_jump(P, rows, exact, shots)

    def shot_counts(self):
        return dict(update_shots=int(self.total_shots), screening_shots=int(self.screening_shots),
                    shots_including_screening=int(self.total_shots) + int(self.screening_shots))

    def _herm(self, exact, W):                      # tolerate inactive members (alpha = 0)
        return super()._herm(exact, W)

    def evaluate(self, basis, alpha, theta, t, residual=False, flux=False):
        self.alpha_full = np.asarray(alpha, float)
        self._a = self.alpha_full[self.alpha_full > 0]
        if residual:
            self.mode, self.rec = "record", []
            PrimitiveEstimator_evaluate(self, basis, alpha, theta, t, residual, False)
        else:
            self.rec = fast_rec(self.eng, basis, self.alpha_full, self._a, theta, t)
        E = sum(len(w) for w in self.rec)
        alloc = allocate(self.rec, self.spm * E, self.scheme)
        self.total_shots += float(sum(a.sum() for a in alloc))
        self.mode, self.queue = "sample", alloc
        ev = PrimitiveEstimator_evaluate(self, basis, alpha, theta, t, residual, flux)
        assert not self.queue
        return ev


def fast_rec(eng, basis, alpha_full, a, theta, t):
    """Per-measurement weights in the exact call order of PrimitiveEstimator.evaluate (residual=False)."""
    model, Nn, Ra, R = eng.model, eng.ansatz.num_parameters, len(a), len(basis)
    terms = model.liouvillian_pauli_terms(t)
    ident = "I" * model.n
    paulis = sorted({p for _, p, _ in terms} | {q for _, _, q in terms})
    left = sorted({p for _, p, _ in terms if p != ident})
    rec = []
    iuR, dR = np.triu_indices(R, 1), np.arange(R)
    WA = np.add.outer(alpha_full, alpha_full)
    for P in paulis:
        if P != ident:
            rec += [WA[iuR], WA[iuR], WA[dR, dR]]
    iua, da = np.triu_indices(Ra, 1), np.arange(Ra)
    WT = np.outer(a, a)
    for k in range(Nn):
        rec += [WT[iua], WT[iua], WT[da, da]]
    nq = Nn * (Nn - 1) // 2
    for i in range(Ra):
        rec.append(np.full(nq, a[i] ** 2))
    WB = np.broadcast_to(WT, (Nn, Ra, Ra)).ravel()
    for P in left:
        rec += [WB.copy(), WB.copy()]
    return rec


from adaptive_lrqte.primitives import PrimitiveEstimator
PrimitiveEstimator_evaluate = PrimitiveEstimator.evaluate


def trajectory_counts(estimator):
    if estimator is None:
        return dict(total_shots=0, update_shots=0, screening_shots=0, shots_including_screening=0)
    return dict(total_shots=estimator.total_shots, **estimator.shot_counts())


def job(args):
    scheme, spm, seed = args[:3]
    reg = args[3] if len(args) > 3 else None
    m = dissipative_tfim(n, J=1.0, h=pulse(0.75, 0.0, 2.0), gamma=1.0)
    A = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    noise = 1.0 / np.sqrt(spm)
    cfg = AdaptiveConfig(leak_rel_thresh=max(3e-3, 5 * noise), balance_kappa=0.3,
                         remove_thresh=max(1e-3, 2 * noise), remove_budget=max(1e-2, 10 * noise))
    est = None if scheme == 'exact' else TrajAlloc(scheme, spm, reg)
    t0 = time.time()
    r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), T, dt, adaptive=cfg, exact=ex,
            metrics_every=me, record_every=me, shot_estimator=est, always_diagnostics=False, seed=seed,
            solver_kw=None if reg is None else dict(ac=reg, rc=reg))
    return dict(scheme=scheme, spm=spm, seed=seed, reg=reg, **trajectory_counts(est),
                summary=summarize(r, dt * me), run=strip(r), wall=time.time() - t0)


if __name__ == "__main__":
    jobs = [(s, spm, sd) for spm in SPM for sd in SEEDS for s in ("uniform", "weighted")]
    out = []
    t0 = time.time()
    with Pool(NPROC) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['scheme']:8s} spm={res['spm']:.0e} seed={res['seed']}: "
                  f"meanTD={s['mean_td']:.3e} maxTD={s['max_td']:.3e} Rmax={s['R_max']} "
                  f"shots={res['total_shots']:.2e} ({res['wall']:.0f}s, total {time.time()-t0:.0f}s)", flush=True)
            save(dict(n=n, T=T, dt=dt, results=out), f"shot_alloc_traj_n{n}.pkl")
