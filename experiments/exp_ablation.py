"""Ablations of the adaptive protocol (Supplementary Table 4): switch components off one at a time.

Scenarios: quench (h=0.5, gamma=1) and pulse (see exp_pulse.py).  The base protocol uses
leak_rel_thresh=3e-3, balance_kappa=0.3.
"""
import sys
from multiprocessing import Pool

from common import *
from adaptive_lrqte import pulse

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
dt, me = 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
NL = 4
BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)
VARIANTS = {
    "full protocol": {},
    "no entropy scheduler": dict(use_entropy_scheduler=False),
    "entropy-only trigger": dict(use_leak_trigger=False),
    "no removal": dict(use_removal=False),
    "no inflow guard": dict(inflow_guard=False),
    "no pool expansion": dict(use_pool_expansion=False),
    "exact discovery (all 2^n)": dict(discovery="exact"),
    "jump-sampling discovery": dict(discovery="sample", sample_shots=4000),
    "no balance (kappa=None)": dict(balance_kappa=None),
}
SCEN = {
    "quench": dict(h=0.5, gamma=1.0, T=5.0),
    "pulse": dict(h=pulse(0.75, 0.0, 2.0), gamma=1.0, T=8.0),
}


def job(args):
    scen, name = args
    sc = SCEN[scen]
    m = dissipative_tfim(n, J=1.0, h=sc["h"], gamma=sc["gamma"])
    e = chain_edges(n)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), sc["T"], dt * me)
    A = layered_ansatz(n, e, NL, single=("X", "Y"))
    cfg = AdaptiveConfig(**{**BASE, **VARIANTS[name]})
    r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), sc["T"], dt, adaptive=cfg, exact=ex,
            metrics_every=me, record_every=me, solver_kw=SOLVER_KW, seed=1)
    adds = [ev for ev in r.events if ev["kind"] == "add"]
    rems = [ev for ev in r.events if ev["kind"] == "remove"]
    s = summarize(r, dt * me)
    s.update(n_add=len(adds), n_remove=len(rems), t_first_add=(adds[0]["t"] if adds else np.nan))
    return dict(scen=scen, name=name, summary=s, run=strip(r))


if __name__ == "__main__":
    jobs = [(s, v) for s in SCEN for v in VARIANTS]
    out = []
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['scen']:7s} {res['name']:28s} meanTD={s['mean_td']:.2e} "
                  f"maxTD={s['max_td']:.2e} circ={s['circuits']:.2e} Rmax={s['R_max']} adds={s['n_add']} "
                  f"rems={s['n_remove']} t1={s['t_first_add']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(n=n, results=out), f"ablation_n{n}.pkl")
