"""System-size scaling of the cost saving of adaptive rank.

pulse  : h(t) = 0.75 sin^2(pi t/2) for 0<t<2, gamma = 1, T = 8   (rank rises and falls; main test)
quench : h = 0.5, gamma = 1, T = 5                               (control)
Chains n = 4, 6, 8, 10; R_x R_y R_zz circuit with 4 layers; dt = 0.02; regulariser 1e-6.
Exact references are computed once per (scenario, n) and memory-mapped by the workers.
"""
import sys
from multiprocessing import Pool

from common import *
from adaptive_lrqte import pulse
from adaptive_lrqte.exact import exact_dynamics, oracle_rank

dt = 0.02
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
NL = 4
SCEN = {"pulse": dict(h=pulse(0.75, 0.0, 2.0), T=8.0), "quench": dict(h=0.5, T=5.0)}
FIXED = {
    ("pulse", 4): [5, 8, 11, 16], ("pulse", 8): [9, 16, 24, 37], ("pulse", 10): [11, 22, 33],
    ("quench", 4): [5, 8, 11, 16], ("quench", 8): [9, 16, 24, 37],
}
ADAPT = [dict(leak_rel_thresh=3e-3, balance_kappa=0.3), dict(leak_rel_thresh=1e-2, balance_kappa=0.3)]


def grid_dt(n):
    return 0.2 if n >= 10 else 0.1


def exact_path(scen, n):
    return os.path.join(DATA, f"exact_{scen}_n{n}.npy")


def ensure_exact(scen, n):
    p = exact_path(scen, n)
    if os.path.exists(p):
        return
    m = dissipative_tfim(n, J=1.0, h=SCEN[scen]["h"], gamma=1.0)
    g = grid_dt(n)
    times = np.arange(int(round(SCEN[scen]["T"] / g)) + 1) * g
    t0 = time.time()
    rhos = exact_dynamics(m, basis_density(n, "1" * n), times)
    np.save(p, rhos)
    print(f"exact {scen} n={n}: {time.time()-t0:.0f}s", flush=True)


class MappedExact:
    def __init__(self, scen, n):
        self.r = np.load(exact_path(scen, n), mmap_mode="r")
        self.g = grid_dt(n)

    def __call__(self, t):
        k = int(round(t / self.g))
        assert abs(k * self.g - t) < 1e-9
        r = np.array(self.r[k])
        return r / np.real(np.trace(r))


def job(args):
    scen, n, kind, par = args
    m = dissipative_tfim(n, J=1.0, h=SCEN[scen]["h"], gamma=1.0)
    ref = (1 << n) - 1
    ex = MappedExact(scen, n)
    me = int(round(grid_dt(n) / dt))
    A = layered_ansatz(n, chain_edges(n), NL, single=("X", "Y"))
    th0 = np.zeros(A.num_parameters)
    T = SCEN[scen]["T"]
    if kind == "fixed":
        b = hamming_ordered_basis(n, ref, par)
        a = np.zeros(par); a[0] = 1
        r = run(m, A, b, a, th0, T, dt, exact=ex, metrics_every=me, record_every=me, solver_kw=SOLVER_KW,
                always_diagnostics=False)
    else:
        r = run(m, A, [ref], [1.0], th0, T, dt, adaptive=AdaptiveConfig(**par), exact=ex, metrics_every=me,
                record_every=me, solver_kw=SOLVER_KW, always_diagnostics=False)
    orc = [oracle_rank(ex(t), 1e-3) for t in r.rec["t"]]
    return dict(scen=scen, n=n, kind=kind, par=par, summary=summarize(r, dt * me), run=strip(r), oracle=orc)


def est_cost(j):
    scen, n, kind, par = j
    R = par if kind == "fixed" else 10
    return (4.0 ** n) * R * (1.6 if scen == "pulse" else 1.0)


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 8, 10]
    jobs = []
    for (scen, n), Rs in FIXED.items():
        if n in ns:
            jobs += [(scen, n, "fixed", R) for R in Rs] + [(scen, n, "adaptive", p) for p in ADAPT]
    for scen, n in sorted({(j[0], j[1]) for j in jobs}, key=lambda x: x[1]):
        ensure_exact(scen, n)
    jobs.sort(key=est_cost, reverse=True)
    out = []
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            out.append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] {res['scen']} n={res['n']} {res['kind']} {res['par']}: meanTD={s['mean_td']:.2e} "
                  f"maxTD={s['max_td']:.2e} circ={s['circuits']:.2e} Rmax={s['R_max']} Rmean={s['R_mean']:.1f} "
                  f"orc_max={max(res['oracle'])} ({time.time()-t0:.0f}s)", flush=True)
            save(dict(results=out), "scaling.pkl")
