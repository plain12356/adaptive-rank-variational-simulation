"""Residual splitting  D^2 = D^2_circuit + sum_c V_c^2  as a resource diagnostic, and circuit growth.

(a) time traces of D^2, rank part sum_c V_c^2, circuit part and Gamma_leak^2 for a rank-limited and a
    circuit-limited configuration;
(b) adaptive rank + residual-driven circuit growth (AVQDS-like pool) vs fixed-depth adaptive-rank runs.
"""
from multiprocessing import Pool

from common import *
from adaptive_lrqte import operator_pool

n = 6
T, dt, me = 5.0, 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def job(args):
    name, spec = args
    m = dissipative_tfim(n, J=1.0, h=0.5, gamma=1.0)
    e = chain_edges(n)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, spec["Nl"], single=spec.get("single", ("X", "Y")))
    th0 = np.zeros(A.num_parameters)
    if spec["kind"] == "fixed":
        R = spec["R"]
        b = hamming_ordered_basis(n, ref, R)
        a = np.zeros(R); a[0] = 1
        r = run(m, A, b, a, th0, T, dt, exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW)
    else:
        cfg = AdaptiveConfig(**{**BASE, **spec.get("cfg", {})})
        if cfg.grow_circuit:
            cfg.growth_pool = operator_pool(n, e)
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=cfg, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW)
    return dict(name=name, spec=spec, summary=summarize(r, dt * me), run=strip(r))


JOBS = [
    ("rank-limited: Nl=6 XY, R=1", dict(kind="fixed", Nl=6, R=1)),
    ("rank-limited: Nl=6 XY, R=4", dict(kind="fixed", Nl=6, R=4)),
    ("circuit-limited: Nl=1 X, adaptive R", dict(kind="adaptive", Nl=1, single=("X",), cfg=dict(balance_kappa=None))),
    ("adaptive R, Nl=2", dict(kind="adaptive", Nl=2)),
    ("adaptive R, Nl=4", dict(kind="adaptive", Nl=4)),
    ("adaptive R, Nl=6", dict(kind="adaptive", Nl=6)),
    ("adaptive R + growth from Nl=2", dict(kind="adaptive", Nl=2, cfg=dict(grow_circuit=True, check_every=4))),
    ("adaptive R + growth from Nl=3", dict(kind="adaptive", Nl=3, cfg=dict(grow_circuit=True, check_every=4))),
]

if __name__ == "__main__":
    out = []
    t0 = time.time()
    with Pool(2) as pool:
        for i, res in enumerate(pool.imap_unordered(job, JOBS)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(JOBS)}] {res['name']:38s} meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} "
                  f"circ={s['circuits']:.2e} Rmax={s['R_max']} Nth={s['N_theta']} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(results=out), "splitting.pkl")
