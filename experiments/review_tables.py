"""Recompute the pulse comparisons from archived records, without rerunning trajectories."""
import json
import numpy as np
from common import load
from make_fig_shots import N8_FILES, curves


def matched_shots(points, target):
    """Interpolate log shots against log error, only between measured budgets."""
    cost, error = points[:, 0], points[:, 1]
    if np.any(np.diff(cost) <= 0) or np.any(np.diff(error) >= 0):
        raise ValueError("matched curves must have increasing costs and decreasing errors")
    if not error[-1] <= target <= error[0]:
        raise ValueError("target lies beyond the measured curve")
    return float(np.exp(np.interp(np.log(target), np.log(error[::-1]), np.log(cost[::-1]))))


def summary():
    from make_figures import hindsight_savings
    ranking = hindsight_savings()

    shots, targets = [], []
    for n in (6, 8):
        files = N8_FILES if n == 8 else ("shot_alloc_v2_n6.pkl",)
        runs = [run for name in files for run in load(name)["results"]]
        if any(not np.isclose(r["run"]["rec"]["t"][-1], 4.) for r in runs):
            raise ValueError("shot costs and errors must span the same interval")
        data, _ = curves(runs)
        uniform = data["uniform"]
        for counted, error, _, _, budget, seeds in data["weighted"]:
            if error < uniform[-1, 1]:
                u, comparison = uniform[-1, 0], "lower_bound"
            elif error > uniform[0, 1]:
                u, comparison = uniform[0, 0], "upper_bound"
            else:
                u, comparison = matched_shots(uniform, error), "matched"
            shots.append(dict(n=n, seeds=int(seeds), nominal_weighted_budget=int(budget),
                              mean_td=error, weighted=counted, uniform=u, ratio=u / counted,
                              comparison=comparison, uniform_target_unreached=comparison == "lower_bound"))
        if n == 6:
            _, exact = curves(load("shot_alloc_clean_n6.pkl")["results"])
            for factor in (1.25, 1.5):
                goal = exact * factor
                u, w = (matched_shots(data[k], goal) for k in ("uniform", "weighted"))
                targets.append(dict(n=n, seeds=2, factor=factor, mean_td=goal, uniform=u,
                                    weighted=w, ratio=u / w))
    return dict(hindsight=ranking, matched_shots=shots, relative_targets=targets)


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
