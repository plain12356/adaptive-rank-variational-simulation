"""Where low rank stops working: Z-dephasing drives the state towards the maximally mixed state, so the
needed rank grows with time (and exponentially with n).  Includes the setting of the original notebook
(Z dephasing, gamma=0.2).
"""
from multiprocessing import Pool

from common import *
from adaptive_lrqte.exact import oracle_rank

n = 6
T, dt, me = 5.0, 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)


def job(args):
    g, kind, par = args
    m = dissipative_tfim(n, J=1.0, h=0.5, gamma=g, dissipator="dephasing")
    e = chain_edges(n)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, 4, single=("X", "Y"))
    th0 = np.zeros(A.num_parameters)
    if kind == "fixed":
        b = hamming_ordered_basis(n, ref, par)
        a = np.zeros(par); a[0] = 1
        r = run(m, A, b, a, th0, T, dt, exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW)
    else:
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3, R_max=par),
                exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW)
    orc = {eps: [oracle_rank(ex(t), eps) for t in r.rec["t"]] for eps in (1e-2, 1e-3)}
    return dict(g=g, kind=kind, par=par, summary=summarize(r, dt * me), run=strip(r), oracle=orc)


if __name__ == "__main__":
    jobs = [(g, "fixed", R) for g in (0.2, 1.0) for R in (n + 1, 16, 32)] + \
           [(g, "adaptive", Rm) for g in (0.2, 1.0) for Rm in (16, 64)]
    out = []
    t0 = time.time()
    with Pool(2) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] g={res['g']} {res['kind']} {res['par']}: meanTD={s['mean_td']:.2e} "
                  f"maxTD={s['max_td']:.2e} Rmax={s['R_max']} circ={s['circuits']:.2e} ({time.time()-t0:.0f}s)", flush=True)
    save(dict(results=out), "dephasing.pkl")
