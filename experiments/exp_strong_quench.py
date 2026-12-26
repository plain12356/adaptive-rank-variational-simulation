"""Six-qubit quench at h = 1.0 with larger fixed Hamming supports (Table 1).

quench_pareto_n6.pkl holds the adaptive runs and the smaller fixed supports.
"""
from multiprocessing import Pool

from common import *

dt, EVERY = 0.02, 5


def job(args):
    g, R = args
    m = dissipative_tfim(6, J=1.0, h=1.0, gamma=g)
    A = layered_ansatz(6, chain_edges(6), 4, single=("X", "Y"))
    a = np.zeros(R); a[0] = 1.0
    r = run(m, A, hamming_ordered_basis(6, 63, R), a, np.zeros(A.num_parameters), 5.0, dt,
            exact=ExactCache(m, basis_density(6, "1" * 6), 5.0, dt * EVERY), metrics_every=EVERY, record_every=EVERY,
            solver_kw=dict(ac=1e-6, rc=1e-6), always_diagnostics=False)
    return dict(g=g, h=1.0, kind="fixed", par=R, summary=summarize(r, dt * EVERY), run=strip(r))


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        out = pool.map(job, [(g, R) for g in (0.5, 1.0, 2.0) for R in (44, 54, 64)], chunksize=1)
    save(dict(results=out), "strong_quench_n6.pkl")
