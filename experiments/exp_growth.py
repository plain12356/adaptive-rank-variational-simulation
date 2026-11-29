"""Rank + depth adaptivity at matched accuracy (driven pulse, chains n = 4..10).

growth : adaptive rank + residual-driven circuit growth, starting from 2 layers (R_x R_y R_zz)
adapt6 : adaptive rank, fixed 6-layer circuit
fixed6 : fixed rank on the hindsight basis (from data/hindsight.pkl), 6 layers, R = 3/4 and 1 x adaptive peak
Results go to data/growth.pkl; the 4-layer fixed points already in scaling.pkl / hindsight.pkl join the baseline
envelope in the analysis.
"""
import sys
from multiprocessing import Pool

from exp_scaling import *  # noqa
from adaptive_lrqte import operator_pool

BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def setup(n, layers):
    m = dissipative_tfim(n, J=1.0, h=SCEN["pulse"]["h"], gamma=1.0)
    ex = MappedExact("pulse", n)
    me = int(round(grid_dt(n) / dt))
    A = layered_ansatz(n, chain_edges(n), layers, single=("X", "Y"))
    return m, ex, me, A


def gjob(args):
    kind, n, R, basis = args
    T = SCEN["pulse"]["T"]
    ref = (1 << n) - 1
    if kind == "growth":
        m, ex, me, A = setup(n, 2)
        cfg = AdaptiveConfig(**BASE, grow_circuit=True, growth_pool=operator_pool(n, chain_edges(n)), check_every=4)
        r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), T, dt, adaptive=cfg, exact=ex, metrics_every=me,
                record_every=me, solver_kw=SOLVER_KW, always_diagnostics=False)
    elif kind == "adapt6":
        m, ex, me, A = setup(n, 6)
        r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), T, dt, adaptive=AdaptiveConfig(**BASE), exact=ex,
                metrics_every=me, record_every=me, solver_kw=SOLVER_KW, always_diagnostics=False)
    else:
        m, ex, me, A = setup(n, 6)
        a = np.zeros(R); a[0] = 1.0
        r = run(m, A, basis[:R], a, np.zeros(A.num_parameters), T, dt, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW, always_diagnostics=False)
    return dict(kind=kind, n=n, R=R, summary=summarize(r, dt * me), run=strip(r))


def cost(j):
    kind, n, R, _ = j
    w = {"growth": 14, "adapt6": 14, "fixed6": R}[kind] * (2.25 if kind != "growth" else 2.0)
    return (4.0 ** n) * w


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 6, 8, 10]
    hs = load("hindsight.pkl")
    ranks = {rk["n"]: rk for rk in hs["ranks"]}
    jobs = []
    for n in ns:
        jobs += [("growth", n, None, None), ("adapt6", n, None, None)]
        rk = ranks[n]
        for R in sorted({(3 * rk["Rmax"]) // 4, rk["Rmax"]}):
            jobs.append(("fixed6", n, R, rk["order"]))
    jobs.sort(key=cost, reverse=True)
    out = []
    t0 = time.time()
    with Pool(2) as pool:
        for i, res in enumerate(pool.imap_unordered(gjob, jobs)):
            out.append(res)
            save(dict(results=out), "growth.pkl")
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['kind']:6s} n={res['n']} R={res['R']}: meanTD={s['mean_td']:.3e} circ={s['circuits']:.3e} "
                  f"Rmax={s['R_max']} Rmean={s['R_mean']:.1f} Nth={s['N_theta']} ({time.time()-t0:.0f}s)", flush=True)
