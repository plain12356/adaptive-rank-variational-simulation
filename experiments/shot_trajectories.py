"""Generate the trajectory records in Figure 6(b,c), including all published seeds."""
from pathlib import Path
from common import (AdaptiveConfig, ExactCache, basis_density, chain_edges, dissipative_tfim,
                    layered_ansatz, load, np, run, save, strip, summarize, DATA)
from adaptive_lrqte import pulse
from shot_estimator import TrajAlloc, trajectory_counts


def trajectory(n, scheme, budget, seed):
    model = dissipative_tfim(n, J=1., h=pulse(.75, 0., 2.), gamma=1.)
    ansatz = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
    exact = ExactCache(model, basis_density(n, "1"*n), 4., .1)
    estimator = None if scheme == "exact" else TrajAlloc(scheme, budget, .001)
    result = run(model, ansatz, [(1 << n)-1], [1.], np.zeros(ansatz.num_parameters), 4., .02,
                 adaptive=AdaptiveConfig(leak_rel_thresh=.003, balance_kappa=.3), exact=exact,
                 metrics_every=5, record_every=5, shot_estimator=estimator, always_diagnostics=False,
                 seed=seed, solver_kw=dict(ac=.001, rc=.001))
    return dict(scheme=scheme, spm=budget, seed=seed, reg=.001, **trajectory_counts(estimator),
                summary=summarize(result, .1), run=strip(result), wall=result.wall)


def cached(n, scheme, budget, seed):
    name = f"n{n}_{scheme}_{budget}_{seed}.pkl"
    if not (Path(DATA) / name).exists():
        print(f"Running {n} qubits, {scheme}, budget {budget}, seed {seed}", flush=True)
        save(trajectory(n, scheme, budget, seed), name)
    return load(name)


if __name__ == "__main__":
    for n, seeds in [(6, (0, 1)), (8, (0,))]:
        save(dict(results=[cached(n, "exact", 0, 0)]), f"shot_alloc_clean_n{n}.pkl")
        rows = []
        for scheme, budgets in [("weighted", (1000, 10000, 100000)), ("uniform", (10000, 100000, 1000000))]:
            for budget in budgets:
                for seed in seeds:
                    record = cached(n, scheme, budget, seed)
                    if n == 8 and (scheme, budget) in [("weighted", 1000), ("uniform", 1000000)]:
                        save(dict(results=[record]), f"shot_alloc_v2_n8_{scheme}_{budget}_{seed}.pkl")
                    else:
                        rows.append(record)
        save(dict(results=rows), f"shot_alloc_v2_n{n}.pkl")
