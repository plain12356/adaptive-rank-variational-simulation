"""Matched-accuracy cost interpolation for Supplementary Tables 5 and 6."""
import numpy as np
from common import load
from make_fig_shots import curves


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
        runs = load(f"shot_alloc_v2_n{n}.pkl")["results"]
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
        # Equal-error costs: the ends of the error range covered by both schemes,
        # and 1.25 and 1.5 times the noise-free error.
        _, exact = curves(load(f"shot_alloc_clean_n{n}.pkl")["results"])
        weighted = data["weighted"]
        goals = [("largest_common", min(uniform[0, 1], weighted[0, 1])), (1.5, 1.5 * exact),
                 (1.25, 1.25 * exact), ("smallest_common", max(uniform[-1, 1], weighted[-1, 1]))]
        for label, goal in goals:
            u, w = matched_shots(uniform, goal), matched_shots(weighted, goal)
            targets.append(dict(n=n, seeds=2, factor=label, mean_td=goal, uniform=u,
                                weighted=w, ratio=u / w))
    return dict(hindsight=ranking, matched_shots=shots, relative_targets=targets)


