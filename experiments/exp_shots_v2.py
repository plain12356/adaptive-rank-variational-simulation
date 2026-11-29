"""Finite-shot robustness (primitive-level binomial noise identical to Hadamard-test statistics).

4-site dissipative TFIM chain, J=gamma=1, h=0.5.  Compare fixed rank R = n+1 with adaptive rank whose
thresholds are set above the statistical error of the measured weights.
"""
import sys
from multiprocessing import Pool

from common import *
from adaptive_lrqte.primitives import PrimitiveEstimator

n = 4
T, dt, me = 4.0, 0.02, 5
SHOTS = [None, 100000, 10000, 2000]
SEEDS = [0, 1, 2]
NL = 2


def job(args):
    shots, seed, kind = args
    m = dissipative_tfim(n, J=1.0, h=0.5, gamma=1.0)
    e = chain_edges(n)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, NL, single=("X", "Y"))
    est = PrimitiveEstimator(shots=shots)          # smooth cut-off at 1/sqrt(shots)
    th0 = np.zeros(A.num_parameters)
    if kind == "fixed":
        b = hamming_ordered_basis(n, ref, n + 1)
        a = np.zeros(n + 1); a[0] = 1
        r = run(m, A, b, a, th0, T, dt, exact=ex, metrics_every=me, record_every=me, shot_estimator=est,
                always_diagnostics=False, seed=seed)
    else:
        noise = 0.0 if shots is None else 1.0 / np.sqrt(shots)
        cfg = AdaptiveConfig(leak_rel_thresh=max(1e-2, 5 * noise), balance_kappa=0.3,
                             remove_thresh=max(1e-3, 2 * noise), remove_budget=max(1e-2, 10 * noise))
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=cfg, exact=ex, metrics_every=me, record_every=me,
                shot_estimator=est, always_diagnostics=False, seed=seed)
    return dict(shots=shots, seed=seed, kind=kind, summary=summarize(r, dt * me), run=strip(r))


if __name__ == "__main__":
    jobs = [(s, sd, k) for s in SHOTS for sd in (SEEDS if s is not None else [0]) for k in ["fixed", "adaptive"]]
    out = []
    t0 = time.time()
    with Pool(1) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] shots={res['shots']} seed={res['seed']} {res['kind']}: meanTD={s['mean_td']:.2e} "
                  f"maxTD={s['max_td']:.2e} Rmax={s['R_max']} circ={s['circuits']:.2e} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(results=out), "shots_v2.pkl")
