"""3x3 lattice (R_x R_y R_zz, 4 layers): removal-budget variants vs fixed R = 10."""
from common import *
LX = LY = 3; n = 9; T = 6.0; dt = 0.02; me = 10
e = square_edges(LX, LY); m = dissipative_tfim(edges=e, J=1.0, h=0.5, gamma=1.0)
ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
A = layered_ansatz(n, e, 4, single=("X", "Y"))
base = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)
out = []
for name, extra in [("cumulative 1e-2 (old)", {}), ("cumulative 2e-3", dict(remove_budget=2e-3)),
                    ("window 2e-3 per 2/J", dict(remove_budget=2e-3, remove_window=2.0))]:
    r = run(m, A, [(1 << n) - 1], [1.0], np.zeros(A.num_parameters), T, dt, adaptive=AdaptiveConfig(**base, **extra),
            exact=ex, metrics_every=me, record_every=me, solver_kw=dict(ac=1e-6, rc=1e-6), always_diagnostics=False)
    s = summarize(r, dt * me)
    print(f"{name:24s} meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} maxInf={s['max_infid']:.2e} circ={s['circuits']:.2e} "
          f"Rmax={s['R_max']} R_final={r.rec['R'][-1]} purity={r.rec['purity'][-1]:.4f} exact={r.rec['purity_exact'][-1]:.4f}", flush=True)
    out.append(dict(name=name, summary=s, run=strip(r)))
save(dict(results=out), "removal_fix_3x3.pkl")
