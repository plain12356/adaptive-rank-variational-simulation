"""Residual splitting  D^2 = D^2_circuit + sum_c V_c^2  (Figure 4).

Time traces of D^2, the rank part sum_c V_c^2, the circuit part and Gamma_leak^2 for a
rank-limited and a circuit-limited configuration of the six-qubit quench.
The third run repeats the first with the default adaptive support (values quoted in the text).

Usage: python exp_splitting.py [quench|pulse]. The pulse runs give the comparison values in the text.
"""
import sys
from multiprocessing import Pool

from common import *
from simulator import pulse

n = 6
SCEN = sys.argv[1] if len(sys.argv) > 1 else "quench"
FIELD, T = {"quench": (0.5, 5.0), "pulse": (pulse(0.75, 0.0, 2.0), 8.0)}[SCEN]
dt, me = 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
BASE = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def job(args):
    name, spec = args
    m = dissipative_tfim(n, J=1.0, h=FIELD, gamma=1.0)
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
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=cfg, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW)
    return dict(name=name, spec=spec, summary=summarize(r, dt * me), run=strip(r))


JOBS = [
    ("rank-limited: Nl=6 XY, R=1", dict(kind="fixed", Nl=6, R=1)),
    ("circuit-limited: Nl=1 X, adaptive R", dict(kind="adaptive", Nl=1, single=("X",), cfg=dict(balance_kappa=None))),
    ("adaptive R, Nl=6", dict(kind="adaptive", Nl=6)),
]

if __name__ == "__main__":
    out = []
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, JOBS)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(JOBS)}] {res['name']:38s} meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} "
                  f"circ={s['circuits']:.2e} Rmax={s['R_max']} Nth={s['N_theta']} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(results=out), "splitting.pkl" if SCEN == "quench" else "splitting_pulse.pkl")
