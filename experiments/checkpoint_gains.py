"""Independent equal-error estimates on the sixteen-checkpoint grid.

The repository preserves the plotted ratios but not the exact reduction or random
draws used to obtain each bar. For fresh simulations we match the two sampled
RMS-error curves at the geometric midpoint of their common error interval.
This produces a separately identified estimate for comparison to Figure 6(a).
"""
import numpy as np
from common import load, save


def costs_at_equal_error(curves):
    samples = {}
    for scheme, pairs in curves.items():
        budget, error = np.array(pairs).T
        # Cheapest measured budget reaching each successively lower error.
        keep = np.r_[True, error[1:] < np.minimum.accumulate(error[:-1])]
        samples[scheme] = (error[keep][::-1], budget[keep][::-1])
    low = max(e[0] for e, b in samples.values())
    high = min(e[-1] for e, b in samples.values())
    if low > high or low <= 0:
        raise ValueError("No common positive error interval for the two allocations")
    target = np.sqrt(low * high)
    costs = {key: np.exp(np.interp(np.log(target), np.log(e), np.log(b)))
             for key, (e, b) in samples.items()}
    return costs["uniform"] / costs["weighted"], target


if __name__ == "__main__":
    points = load("shot_alloc_checkpoints_n6.pkl")["results"]
    rows = []
    for p in points:
        gain, target = costs_at_equal_error(p["curves"])
        rows.append((p["t"], p["R"], p["Ra"], p["purity"], gain, target))
    save(dict(rows=rows, method="geometric midpoint of common RMS-error interval"),
         "shot_alloc_timeavg_n6.pkl")
