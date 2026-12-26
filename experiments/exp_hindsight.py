"""Fixed-rank pulse baseline with a hindsight basis (Figure 3).

Phase A: adaptive pulse runs (default thresholds) recording every state's normalised weight over time.
Phase B: fixed-rank runs whose basis = the reference + the states with the largest time-integrated weight
         in the adaptive run (best fixed basis knowable in hindsight), for several R.
"""
import sys
from multiprocessing import Pool

from exp_scaling import *  # noqa

BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def adaptive_ranking(n):
    scen = "pulse"
    m = dissipative_tfim(n, J=1.0, h=SCEN[scen]["h"], gamma=1.0)
    ex = MappedExact(scen, n)
    me = int(round(grid_dt(n) / dt))
    A = layered_ansatz(n, chain_edges(n), NL, single=("X", "Y"))
    ref = (1 << n) - 1
    r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), SCEN[scen]["T"], dt, adaptive=AdaptiveConfig(**BASE),
            exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW, always_diagnostics=False,
            record_weights=True)
    t = np.array(r.rec["t"])
    states = sorted({b for w in r.rec["weights"] for b in w})
    integ = {}
    for b in states:
        w = np.array([ws.get(b, 0.0) for ws in r.rec["weights"]])
        integ[b] = float(np.trapezoid(w, t))
    order = [ref] + sorted([b for b in states if b != ref], key=lambda b: -integ[b])
    return dict(n=n, order=order, integ=integ, Rmax=int(max(r.rec["R"])), summary=summarize(r, dt * me))


def fixed_job(args):
    n, R, basis = args
    scen = "pulse"
    m = dissipative_tfim(n, J=1.0, h=SCEN[scen]["h"], gamma=1.0)
    ex = MappedExact(scen, n)
    me = int(round(grid_dt(n) / dt))
    A = layered_ansatz(n, chain_edges(n), NL, single=("X", "Y"))
    a = np.zeros(R); a[0] = 1.0
    r = run(m, A, basis[:R], a, np.zeros(A.num_parameters), SCEN[scen]["T"], dt, exact=ex, metrics_every=me,
            record_every=me, solver_kw=SOLVER_KW, always_diagnostics=False)
    return dict(n=n, R=R, basis=basis[:R], summary=summarize(r, dt * me))


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 6, 8, 10]
    for n in ns:
        ensure_exact("pulse", n)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        ranks = list(pool.imap_unordered(adaptive_ranking, sorted(ns, reverse=True)))
    out = dict(ranks=ranks, fixed=[])
    save(out, "hindsight.pkl")
    for rk in ranks:
        print(f"phase A n={rk['n']}: states used={len(rk['order'])} Rmax={rk['Rmax']} "
              f"meanTD={rk['summary']['mean_td']:.3e} circ={rk['summary']['circuits']:.3e} ({time.time()-t0:.0f}s)", flush=True)
    jobs = []
    for rk in ranks:
        U, Rm = len(rk["order"]), rk["Rmax"]
        Rs = sorted({max(2, Rm // 2), Rm, min(U, (3 * Rm) // 2), U})
        jobs += [(rk["n"], R, rk["order"]) for R in Rs if R <= U]
    jobs.sort(key=lambda j: (4.0 ** j[0]) * j[1], reverse=True)
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(fixed_job, jobs)):
            out["fixed"].append(res)
            save(out, "hindsight.pkl")
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] hindsight fixed n={res['n']} R={res['R']}: meanTD={s['mean_td']:.3e} "
                  f"circ={s['circuits']:.3e} ({time.time()-t0:.0f}s)", flush=True)
