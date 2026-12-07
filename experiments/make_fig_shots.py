"""Main Figure 6: shot allocation from the mixture weights.

(a) n = 6 pulse: per-step shot saving at equal rate error (weighted vs uniform) and the rank, over time.
(b, c) n = 6 and n = 8 pulse, window Jt in [0, 4]: time-averaged trace distance vs total shots for uniform and
weighted allocation (seed means; bars span the seeds); dashed line = the same run without shot noise.
"""
import sys
import numpy as np
import make_prr_figures as mp
from make_prr_figures import plt, out_prr
from common import load

BLUE, GRAY = "#2a78d6", "#5f5f5f"
N8_FILES = ("shot_alloc_v2_n8.pkl", "shot_alloc_v2_n8_uniform_1000000_0.pkl",
            "shot_alloc_v2_n8_weighted_1000_0.pkl")


def mtd(r, T=4.0):
    rec = r["run"].rec if hasattr(r["run"], "rec") else r["run"]["rec"]
    t = np.array(rec["t"]); td = np.array(rec["trace_dist"], float)
    m = (t <= T + 1e-9) & ~np.isnan(td)
    return float(np.trapezoid(td[m], t[m]) / T)


def curves(results):
    out = {}
    for s in ("uniform", "weighted"):
        pts = []
        for spm in sorted({r["spm"] for r in results if r["scheme"] == s}):
            g = [r for r in results if r["scheme"] == s and r["spm"] == spm]
            e = np.array([mtd(r) for r in g]); sh = np.array([r["total_shots"] for r in g])
            pts.append((sh.mean(), e.mean(), e.min(), e.max(), spm, len(g)))
        out[s] = np.array(pts)
    ex = [mtd(r) for r in results if r["scheme"] == "exact"]
    return out, (ex[0] if ex else None)


def main(files6="shot_alloc_v2_n6.pkl", files8=",".join(N8_FILES),
         exact6="shot_alloc_clean_n6.pkl", exact8="shot_alloc_clean_n8.pkl"):
    plt.rcParams["figure.constrained_layout.use"] = False
    plt.rcParams["figure.autolayout"] = False
    fig = plt.figure(figsize=(7.0, 2.65))
    axs = [fig.add_axes([0.075, 0.18, 0.215, 0.62]), fig.add_axes([0.435, 0.18, 0.225, 0.62]),
           fig.add_axes([0.765, 0.18, 0.225, 0.62])]
    # (a) per-step gain
    rows = load("shot_alloc_timeavg_n6.pkl")["rows"]
    t = np.array([r[0] for r in rows]); R = np.array([r[2] for r in rows]); g = np.array([r[4] for r in rows])
    ax = axs[0]
    ax.bar(t, g, width=0.36, color=BLUE, alpha=0.85, label="shot saving (one step)")
    ax.set_yscale("log"); ax.set_ylim(0.8, 3000)
    ax.set_xlabel("$Jt$"); ax.set_ylabel("shot saving at equal rate error")
    ax2 = ax.twinx()
    ax2.step(t, R, where="mid", color="k", lw=1.0, label="rank $R$")
    ax2.set_ylabel("rank $R$"); ax2.set_ylim(0, 30)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=6)
    # (b, c) trajectories
    for ax, f, n, exf in ((axs[1], files6, 6, exact6), (axs[2], files8, 8, exact8)):
        res = sum((load(x)["results"] for x in f.split(",")), [])
        if exf:
            res = res + [r for r in load(exf)["results"] if r["scheme"] == "exact"]
        cv, ex = curves(res)
        for s, c, mk in (("uniform", GRAY, "o"), ("weighted", BLUE, "s")):
            p = cv[s]
            ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], color=c, marker=mk,
                        capsize=2, label=("equal shots per measurement" if s == "uniform" else "shots $\\propto$ weights"))
        if ex is not None:
            ax.axhline(ex, color="k", ls="--", lw=0.9, label="no shot noise")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Allocated McLachlan shots"); ax.set_ylabel("time-averaged trace distance")
        ax.set_title(f"pulse, $n={n}$, $Jt\\leq 4$", loc="right")
        if n == 6:
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.68, 1.00),
                       ncol=3, frameon=False, fontsize=6, columnspacing=1.0)
    out_prr("fig7_shots")


if __name__ == "__main__":
    main(*sys.argv[1:])
