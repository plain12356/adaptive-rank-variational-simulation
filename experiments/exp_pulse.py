"""Driven burst of entropy followed by relaxation (proposal: non-adiabatic driving).

H(t) = J sum Z_i Z_{i+1} + h(t) sum X_i,   h(t) = h_max sin^2(pi t / t_p) for 0 < t < t_p, 0 afterwards,
c_i = sigma_i^- at rate gamma.  The state starts pure (all down), mixes during/after the pulse and relaxes
back to the pure all-down steady state, so the needed rank rises and falls.
"""
import sys
from multiprocessing import Pool

from common import *
from adaptive_lrqte import pulse
from adaptive_lrqte.exact import oracle_rank

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
GAMMA = 1.0
HMAX, TP, T = 0.75, 2.0, 8.0
dt, me = 0.02, 5
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
NL = 4


def model():
    return dissipative_tfim(n, J=1.0, h=pulse(HMAX, 0.0, TP), gamma=GAMMA, name=f"pulse_n{n}")


def job(args):
    kind, par = args
    m = model()
    e = chain_edges(n)
    ref = (1 << n) - 1
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    A = layered_ansatz(n, e, NL, single=("X", "Y"))
    th0 = np.zeros(A.num_parameters)
    obs = {"sz": m.magnetization("Z"), "sx": m.magnetization("X")}
    if kind == "fixed":
        b = hamming_ordered_basis(n, ref, par)
        a = np.zeros(par); a[0] = 1.0
        r = run(m, A, b, a, th0, T, dt, observables=obs, exact=ex, metrics_every=me, record_every=me,
                solver_kw=SOLVER_KW)
    else:
        cfg = AdaptiveConfig(**par)
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=cfg, observables=obs, exact=ex, metrics_every=me,
                record_every=me, solver_kw=SOLVER_KW)
    orc = {eps: [oracle_rank(ex(t), eps) for t in r.rec["t"]] for eps in (1e-2, 1e-3)}
    return dict(kind=kind, par=par, summary=summarize(r, dt * me), run=strip(r), oracle=orc)


if __name__ == "__main__":
    jobs = [("fixed", R) for R in [1, n + 1, 16, 22, 32]]
    for lt in [1e-2, 3e-3]:
        jobs.append(("adaptive", dict(leak_rel_thresh=lt, balance_kappa=0.3)))
        jobs.append(("adaptive", dict(leak_rel_thresh=lt, balance_kappa=0.3, use_removal=False)))
    t0 = time.time()
    out = []
    with Pool(2) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['kind']} {res['par']}: meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} "
                  f"circ={s['circuits']:.2e} Rmax={s['R_max']} Rmean={s['R_mean']:.1f} ({time.time()-t0:.0f}s)",
                  flush=True)
    save(dict(n=n, T=T, dt=dt, gamma=GAMMA, hmax=HMAX, tp=TP, results=out), f"pulse_n{n}.pkl")
