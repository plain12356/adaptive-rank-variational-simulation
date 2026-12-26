"""Fixed-rank quench baseline with a hindsight basis (Figure 3).

Same procedure as exp_hindsight.py for the pulse: a default adaptive run ranks the states by time-integrated
weight, then fixed runs keep the reference and the highest-ranked states for R = 1/2, 3/4 and 1 times the peak R.
"""
import sys
from multiprocessing import Pool

from exp_scaling import *  # noqa

BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def simulate(n, basis, cfg=None):
    m = dissipative_tfim(n, J=1.0, h=SCEN["quench"]["h"], gamma=1.0)
    me = int(round(grid_dt(n) / dt))
    A = layered_ansatz(n, chain_edges(n), NL, single=("X", "Y"))
    a = np.zeros(len(basis)); a[0] = 1.0
    r = run(m, A, basis, a, np.zeros(A.num_parameters), SCEN["quench"]["T"], dt, adaptive=cfg,
            exact=MappedExact("quench", n), metrics_every=me, record_every=me, solver_kw=SOLVER_KW,
            always_diagnostics=False, record_weights=cfg is not None)
    return r, summarize(r, dt * me)


def rank_states(rec, ref):
    """Labels ordered by time-integrated normalised weight, reference first. Removes the weights from rec."""
    weights, t = rec.pop("weights"), np.array(rec["t"])
    states = sorted({b for w in weights for b in w} | {ref})
    integ = {b: float(np.trapezoid([w.get(b, 0.0) for w in weights], t)) for b in states}
    return [ref] + sorted([b for b in states if b != ref], key=lambda b: -integ[b]), integ


def adaptive_job(n):
    ref = (1 << n) - 1
    r, s = simulate(n, [ref], AdaptiveConfig(**BASE))
    record = strip(r)
    order, integ = rank_states(record["rec"], ref)
    return (dict(n=n, order=order, integ=integ, Rmax=s["R_max"], summary=s),
            dict(scen="quench", n=n, kind="adaptive", par=BASE, summary=s, run=record))


def fixed_job(args):
    n, basis = args
    r, s = simulate(n, basis)
    return dict(scen="quench", n=n, kind="hindsight", par=len(basis), basis=basis, summary=s, run=strip(r))


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 6, 8, 10]
    for n in ns:
        ensure_exact("quench", n)
    with Pool(WORKERS) as pool:
        first = pool.map(adaptive_job, sorted(ns, reverse=True), chunksize=1)
        out = dict(ranks=[f[0] for f in first], results=[f[1] for f in first])
        jobs = [(k["n"], k["order"][:R]) for k in out["ranks"]
                for R in (k["Rmax"], 3 * k["Rmax"] // 4, k["Rmax"] // 2)]
        for res in pool.imap_unordered(fixed_job, jobs):
            out["results"].append(res)
            s = res["summary"]
            print(f"quench hindsight n={res['n']} R={res['par']}: meanTD={s['mean_td']:.3e} circ={s['circuits']:.3e}", flush=True)
    save(out, "hindsight_quench.pkl")
