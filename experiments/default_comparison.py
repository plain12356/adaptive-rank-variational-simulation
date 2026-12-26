"""Default adaptive run against fixed supports in every test case (Table 1)."""
import numpy as np

from common import load
from make_figures import matched_fixed_cost, scaling_table

DEFAULT = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)


def cost_ratio(fixed, target):
    if len(fixed) < 2:
        return None
    cost, matched = matched_fixed_cost([dict(s=s) for s in fixed], target["mean_td"])
    return cost / target["circuits"] if matched else None


def error_reduction(fixed, target):
    """Relative distance of the adaptive mean TD below the log-log interpolated fixed-rank curve at equal cost."""
    points = sorted((s["circuits"], s["mean_td"]) for s in fixed)
    if not points[0][0] <= target["circuits"] <= points[-1][0]:
        return None
    x, y = np.log(np.array(points)).T
    return float(1 - target["mean_td"] / np.exp(np.interp(np.log(target["circuits"]), x, y)))


def cases():
    """Yield (case, n, adaptive summary, Hamming summaries, hindsight summaries)."""
    rows = scaling_table()
    hindsight = {("pulse", f["n"]): [] for f in load("hindsight.pkl")["fixed"]}
    for f in load("hindsight.pkl")["fixed"]:
        hindsight["pulse", f["n"]].append(f["summary"])
    for r in load("hindsight_quench.pkl")["results"]:
        if r["kind"] == "hindsight":
            hindsight.setdefault(("quench", r["n"]), []).append(r["summary"])
    for scen in ("pulse", "quench"):
        for n in (4, 6, 8, 10):
            group = [r for r in rows if (r["scen"], r["n"]) == (scen, n)]
            adaptive = next(r["s"] for r in group if r["kind"] == "adaptive" and r["par"] == DEFAULT)
            yield scen, n, adaptive, [r["s"] for r in group if r["kind"] == "fixed"], hindsight[scen, n]
    sweep = load("quench_pareto_n6.pkl")["results"] + load("strong_quench_n6.pkl")["results"]
    for h, g in ((0.5, 0.5), (0.5, 2.0), (1.0, 0.5), (1.0, 1.0), (1.0, 2.0)):
        group = [r for r in sweep if (r["h"], r["g"]) == (h, g)]
        adaptive = next(r["summary"] for r in group if r["kind"] == "adaptive" and tuple(r["par"]) == (3e-3, 0.3))
        yield f"quench, h={h}, gamma={g}", 6, adaptive, [r["summary"] for r in group if r["kind"] == "fixed"], [
            r["summary"] for r in load("hindsight_quench_other.pkl")["results"] if (r["h"], r["g"]) == (h, g)]
    two = load("two_pulse.pkl")["results"]
    for n in (4, 6, 8, 10):
        pick = {k: [r["summary"] for r in two if (r["n"], r["kind"]) == (n, k)] for k in ("adaptive", "fixed", "hindsight")}
        yield "two pulses", n, pick["adaptive"][0], pick["fixed"], pick["hindsight"]


def comparison():
    return [dict(case=case, n=n, adaptive_mean_TD=a["mean_td"], adaptive_settings=a["circuits"],
                 cost_ratio_Hamming=cost_ratio(hamming, a), cost_ratio_hindsight=cost_ratio(hindsight, a),
                 error_reduction_at_equal_cost=error_reduction(hamming, a))
            for case, n, a, hamming, hindsight in cases()]
