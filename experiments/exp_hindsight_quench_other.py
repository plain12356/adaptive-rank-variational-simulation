"""Hindsight basis for the six-qubit quenches at other fields and decay rates (Table 1).

Same procedure as exp_hindsight_quench.py. The adaptive runs repeat those in quench_pareto_n6.pkl
to record the state weights. If the support of peak size is less accurate than the adaptive run, one support
that is a quarter larger is added. It is filled with the unvisited states closest to the reference.
"""
from multiprocessing import Pool

from common import *
from exp_hindsight_quench import rank_states

dt, EVERY, REF = 0.02, 5, 63
CASES = [(0.5, 0.5), (0.5, 2.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0)]


def simulate(h, g, basis, cfg=None):
    m = dissipative_tfim(6, J=1.0, h=h, gamma=g)
    A = layered_ansatz(6, chain_edges(6), 4, single=("X", "Y"))
    a = np.zeros(len(basis)); a[0] = 1.0
    r = run(m, A, basis, a, np.zeros(A.num_parameters), 5.0, dt, adaptive=cfg,
            exact=ExactCache(m, basis_density(6, "1" * 6), 5.0, dt * EVERY), metrics_every=EVERY, record_every=EVERY,
            solver_kw=dict(ac=1e-6, rc=1e-6), always_diagnostics=False, record_weights=cfg is not None)
    return strip(r), summarize(r, dt * EVERY)


def adaptive_job(case):
    h, g = case
    record, s = simulate(h, g, [REF], AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3))
    order, integ = rank_states(record["rec"], REF)
    return dict(h=h, g=g, order=order, integ=integ, Rmax=s["R_max"], summary=s, run=record)


def fixed_job(args):
    h, g, basis = args
    record, s = simulate(h, g, basis)
    return dict(h=h, g=g, kind="hindsight", par=len(basis), basis=basis, summary=s, run=record)


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        adaptive = pool.map(adaptive_job, CASES, chunksize=1)
        jobs = [(k["h"], k["g"], k["order"][:R]) for k in adaptive
                for R in (k["Rmax"], 3 * k["Rmax"] // 4, k["Rmax"] // 2)]
        fixed = pool.map(fixed_job, jobs, chunksize=1)
        larger = []
        for k in adaptive:
            peak = next(r for r in fixed if (r["h"], r["g"], r["par"]) == (k["h"], k["g"], k["Rmax"]))
            if peak["summary"]["mean_td"] > k["summary"]["mean_td"]:
                unvisited = [b for b in hamming_ordered_basis(6, REF, 64) if b not in k["order"]]
                larger.append((k["h"], k["g"], (k["order"] + unvisited)[:min(64, 5 * k["Rmax"] // 4)]))
        fixed += pool.map(fixed_job, larger, chunksize=1)
    for r in fixed:
        s = r["summary"]
        print(f"h={r['h']} gamma={r['g']} R={r['par']}: meanTD={s['mean_td']:.3e} circ={s['circuits']:.3e}", flush=True)
    save(dict(adaptive=adaptive, results=fixed), "hindsight_quench_other.pkl")
