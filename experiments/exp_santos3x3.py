"""Direct comparison with Santos, Song & Savona (Quantum 9, 1620): 3x3 dissipative TFIM,
J = gamma = 1, h = 0.5, all spins down, open boundaries.

Runs: their ansatz (R_x + R_zz layers) with fixed R = 10 (Hamming basis, their Fig. 3 setting),
and the adaptive-rank protocol with the same circuit; plus both with an R_x R_y R_zz circuit.
"""
import sys
from multiprocessing import Pool

from common import *

LX, LY = 3, 3
n = LX * LY
T = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
dt, me = 0.02, 10
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
NL = 4


def job(args):
    single, kind = args
    e = square_edges(LX, LY)
    m = dissipative_tfim(edges=e, J=1.0, h=0.5, gamma=1.0)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, NL, single=single)
    th0 = np.zeros(A.num_parameters)
    obs = {"sz": m.magnetization("Z"), "sx": m.magnetization("X")}
    if kind == "fixed":
        b = hamming_ordered_basis(n, ref, 10)
        a = np.zeros(10); a[0] = 1
        r = run(m, A, b, a, th0, T, dt, observables=obs, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW)
    else:
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3),
                observables=obs, exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW)
    from adaptive_lrqte.exact import oracle_rank
    orc = [oracle_rank(ex(t), 1e-3) for t in r.rec["t"]]
    return dict(single=single, kind=kind, summary=summarize(r, dt * me), run=strip(r), oracle=orc)


if __name__ == "__main__":
    jobs = [(s, k) for s in [("X",), ("X", "Y")] for k in ["fixed", "adaptive"]]
    out = []
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['single']} {res['kind']}: maxInf={s['max_infid']:.2e} meanTD={s['mean_td']:.2e} "
                  f"maxTD={s['max_td']:.2e} intB={s['int_bures']:.2e} Rmax={s['R_max']} circ={s['circuits']:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    save(dict(T=T, results=out), "santos3x3.pkl")
