"""Four-qubit pulse with separate counts for variational and screening measurements."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from common import AdaptiveConfig, DATA, ExactCache, basis_density, chain_edges, dissipative_tfim, layered_ansatz, run, summarize
from adaptive_lrqte import pulse
from exp_shot_alloc_traj import TrajAlloc


def simulate(job):
    scheme, spm, seed = job
    model = dissipative_tfim(4, h=pulse(0.75, 0, 2))
    circuit = layered_ansatz(4, chain_edges(4), 4, single=("X", "Y"))
    reference = ExactCache(model, basis_density(4, "1111"), 4., .1)
    estimator = TrajAlloc(scheme, spm, reg=.001)
    result = run(model, circuit, [15], [1.], np.zeros(circuit.num_parameters), 4., .02,
                 adaptive=AdaptiveConfig(leak_rel_thresh=.003, balance_kappa=.3),
                 solver_kw=dict(ac=.001, rc=.001), shot_estimator=estimator, seed=seed,
                 exact=reference, record_every=5, metrics_every=5, always_diagnostics=False)
    return dict(scheme=scheme, shots_per_measurement=spm, seed=seed,
                mean_td=summarize(result, .1)["mean_td"], **estimator.shot_counts())


if __name__ == "__main__":
    jobs = product(("uniform", "weighted"), (10000, 100000), (0, 1))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(simulate, jobs))
    path = Path(DATA) / "shot_ledger_n4.json"
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(path)
