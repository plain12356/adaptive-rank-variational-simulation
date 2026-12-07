"""Rate-equation form of the weight dynamics on random instances (Results, Numerical validation).

alpha_dot_x = sum_a W(a->x) alpha_a - alpha_x sum_y W(x->y),  W(i->j) = sum_k gamma_k |<psi_j|c_k|psi_i>|^2,
compared with the McLachlan weight derivatives alpha_dot_x = <psi_x|L[rho]|psi_x> on 30 random
instances with 2-5 qubits and decay, dephasing or thermal jumps.
"""
from common import *
from adaptive_lrqte import LowRankEngine

rows = []
rng = np.random.default_rng(7)
for trial in range(30):
    n = int(rng.integers(2, 6))
    diss = ["decay", "dephasing", "thermal"][trial % 3]
    m = dissipative_tfim(n, J=1.0, h=float(rng.uniform(0.2, 1.5)), gamma=float(rng.uniform(0.2, 2.0)),
                         dissipator=diss, gamma_deph=float(rng.uniform(0, 0.5)), nth=0.3)
    A = layered_ansatz(n, chain_edges(n), int(rng.integers(1, 4)), single=("X", "Y"))
    th = rng.normal(size=A.num_parameters)
    R = int(rng.integers(1, min(6, 1 << n)))
    basis = [int(b) for b in rng.choice(1 << n, size=R, replace=False)]
    al = rng.dirichlet(np.ones(R))
    ev = LowRankEngine(m, A).evaluate(basis, al, th, 0.0)
    psi = A.states(th, basis)                                  # retained rotated states, (2^n, R)
    inflow = np.zeros(R)
    outflow = np.zeros(R)
    for c, g in m.jump_sparse():
        cpsi = c @ psi
        inflow += g * (np.abs(psi.conj().T @ cpsi) ** 2) @ al  # sum_a W(a->x) alpha_a
        outflow += g * np.sum(np.abs(cpsi) ** 2, axis=0)       # sum_y W(x->y) over the full basis
    rate = inflow - al * outflow
    rows.append(dict(n=n, dissipator=diss, R=R, max_abs_deviation=float(np.max(np.abs(rate - ev.V_alpha)))))

worst = max(r["max_abs_deviation"] for r in rows)
print(f"rate equation vs McLachlan weight derivatives: {len(rows)} instances, max |difference| = {worst:.2e}")
save(rows, "rate_equation.pkl")
