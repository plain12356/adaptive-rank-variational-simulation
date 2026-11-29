"""A posteriori trace-norm accuracy certificate.

TD(rho_var(t)/tau, rho_exact(t)) <= [ int_0^t ||r||_1 ds + sum_{removed x} alpha_x ] / tau(t),
r = d/dt rho_var - L[rho_var].  Proof: Duhamel + trace-norm contractivity of any Lindblad propagator.
'cert'    : ||r||_1 computed exactly from the factorisation r = Y G Y^dag (statevector)
'cert_hw' : ||r||_1 <= sqrt(rank) * D with D^2 the McLachlan residual (hardware-computable)
'err_bound' (Santos et al. App. E.2, Zoufal et al.) : int D dt; an HS-norm bound, which is not
            rigorous here because sigma^- dissipation is not HS-contractive for n >= 4.
"""
import sys

from common import *
from adaptive_lrqte import pulse

dt = 0.02
SOLVER_KW = dict(ac=1e-6, rc=1e-6)
SCEN = {"pulse": dict(h=pulse(0.75, 0.0, 2.0), T=8.0), "quench": dict(h=0.5, T=5.0)}

if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 6]
    out = []
    for n in ns:
        for scen, sc in SCEN.items():
            m = dissipative_tfim(n, J=1.0, h=sc["h"], gamma=1.0)
            ex = ExactCache(m, basis_density(n, "1" * n), sc["T"], dt * 5)
            A = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
            ref = (1 << n) - 1
            for kind in ("fixed", "adaptive"):
                if kind == "fixed":
                    b = hamming_ordered_basis(n, ref, n + 1); a = np.zeros(n + 1); a[0] = 1
                    r = run(m, A, b, a, np.zeros(A.num_parameters), sc["T"], dt, exact=ex, metrics_every=5,
                            record_every=5, solver_kw=SOLVER_KW)
                else:
                    r = run(m, A, [ref], [1.0], np.zeros(A.num_parameters), sc["T"], dt,
                            adaptive=AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3), exact=ex,
                            metrics_every=5, record_every=5, solver_kw=SOLVER_KW)
                td, ce, hw = r.arr("trace_dist"), r.arr("cert"), r.arr("cert_hw")
                ok = td > 1e-4
                print(f"n={n} {scen:6s} {kind:8s}: final TD={td[-1]:.2e} cert={ce[-1]:.2e} hw={hw[-1]:.2e} "
                      f"| max TD/cert={np.max(td / np.maximum(ce, 1e-300)):.2f}  median cert/TD={np.median(ce[ok]/td[ok]):.1f} "
                      f"median hw/TD={np.median(hw[ok]/td[ok]):.1f}", flush=True)
                out.append(dict(n=n, scen=scen, kind=kind, run=strip(r)))
    save(dict(results=out), f"certificate_{'_'.join(map(str, ns))}.pkl")
