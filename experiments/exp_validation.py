"""Numerical verification of the closed-form identities (proposal Sec. 2, step 3) on random instances.

(i)   D^2_{S+c} = D^2_S - V_c^2                     (addition of a zero-weight candidate)
(ii)  Gamma_leak = -sum_x alpha_dot_x = sum_{c not in S} V_c
(iii) D^2_S = D^2_circuit + sum_{c not in S} V_c^2   (residual splitting)
(iv)  || rho_hat - rho_hat' ||_1 / 2 = lambda_x      (removal error)
"""
from common import *
from adaptive_lrqte import LowRankEngine, density_matrix
from adaptive_lrqte.exact import trace_distance

rows = []
rng = np.random.default_rng(7)
for trial in range(40):
    n = int(rng.integers(2, 6))
    diss = ["decay", "dephasing", "thermal"][trial % 3]
    m = dissipative_tfim(n, J=1.0, h=float(rng.uniform(0.2, 1.5)), gamma=float(rng.uniform(0.2, 2.0)),
                         dissipator=diss, gamma_deph=float(rng.uniform(0, 0.5)), nth=0.3)
    A = layered_ansatz(n, chain_edges(n), int(rng.integers(1, 4)), single=("X", "Y"))
    th = rng.normal(size=A.num_parameters)
    R = int(rng.integers(1, min(6, 1 << n)))
    basis = list(rng.choice(1 << n, size=R, replace=False))
    al = rng.dirichlet(np.ones(R))
    eng = LowRankEngine(m, A)
    ev = eng.evaluate(basis, al, th, 0.0, residual=True, flux=True)
    rest = [c for c in range(1 << n) if c not in basis]
    evall = eng.evaluate(basis + rest, np.concatenate([al, np.zeros(len(rest))]), th, 0.0, residual=True)
    for c in rest[:6]:
        ev2 = eng.evaluate(basis + [c], np.append(al, 0.0), th, 0.0, residual=True)
        rows.append(dict(kind="add", lhs=ev2.residual_opt, rhs=ev.residual_opt - ev.flux[c] ** 2))
    rows.append(dict(kind="leak", lhs=-ev.V_alpha.sum(), rhs=ev.flux.sum()))
    rows.append(dict(kind="split", lhs=ev.residual_opt, rhs=evall.residual_opt + np.sum(ev.flux ** 2)))
    Psi = ev.Psi
    for x in range(R):
        a2 = al.copy(); a2[x] = 0
        if a2.sum() > 0:
            rows.append(dict(kind="remove", lhs=trace_distance(density_matrix(Psi, al), density_matrix(Psi, a2)),
                             rhs=al[x] / al.sum()))

for k in ["add", "leak", "split", "remove"]:
    err = max(abs(r["lhs"] - r["rhs"]) for r in rows if r["kind"] == k)
    cnt = sum(1 for r in rows if r["kind"] == k)
    print(f"{k:7s}: {cnt:4d} checks, max |lhs-rhs| = {err:.2e}")
save(rows, "validation.pkl")
