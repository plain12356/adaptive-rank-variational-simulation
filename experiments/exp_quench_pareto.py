"""Accuracy against cost in the six-qubit quench, fixed and adaptive rank (Supplementary Figure 1, Table 1, Figure 3).

Dissipative TFIM chain, J=1, h in {0.5, 1.0}, gamma in {0.5, 1, 2}, all spins down at t=0.
Usage:  python exp_quench_pareto.py [n] [T]
"""
import sys
from multiprocessing import Pool

from common import *

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
T = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
dt, me = 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
NL = 4
FIXED_R = [1, 4, n + 1, 10, 16, 22, 32]
ADAPT = [(lt, kap) for lt in [3e-2, 1e-2, 3e-3, 1e-3] for kap in [None, 0.3]]
GRID = [(g, h) for h in [0.5, 1.0] for g in [0.5, 1.0, 2.0]]


def job(args):
    g, h, kind, par = args
    e = chain_edges(n)
    m = dissipative_tfim(n, J=1.0, h=h, gamma=g)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, NL, single=("X", "Y"))
    th0 = np.zeros(A.num_parameters)
    obs = {"sz": m.magnetization("Z"), "sx": m.magnetization("X")}
    if kind == "fixed":
        R = par
        b = hamming_ordered_basis(n, ref, R)
        a = np.zeros(R); a[0] = 1.0
        r = run(m, A, b, a, th0, T, dt, observables=obs, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW)
    else:
        lt, kap = par
        cfg = AdaptiveConfig(leak_rel_thresh=lt, balance_kappa=kap)
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=cfg, observables=obs, exact=ex, metrics_every=me,
                record_every=me, solver_kw=SOLVER_KW)
    from simulator.exact import oracle_rank
    orc = [oracle_rank(ex(t), 1e-3) for t in r.rec["t"]]
    return dict(g=g, h=h, kind=kind, par=par, summary=summarize(r, dt * me), run=strip(r), oracle=orc)


if __name__ == "__main__":
    jobs = [(g, h, "fixed", R) for g, h in GRID for R in FIXED_R] + \
           [(g, h, "adaptive", p) for g, h in GRID for p in ADAPT]
    t0 = time.time()
    with Pool(WORKERS) as pool:
        out = []
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] g={res['g']} h={res['h']} {res['kind']} {res['par']}: "
                  f"meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} circ={s['circuits']:.2e} "
                  f"Rmax={s['R_max']} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(n=n, T=T, dt=dt, NL=NL, results=out), f"quench_pareto_n{n}.pkl")
