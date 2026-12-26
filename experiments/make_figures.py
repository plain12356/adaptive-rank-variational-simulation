"""Plot the rank identities, pulse, quench, residual and certificate. All curves are computed from run records."""
import os
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from common import *

# Categorical colours, paired with markers because entries 3-5 have less than 3:1 contrast
# against white
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#6b6b6b"
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.dpi": 200,
    "figure.constrained_layout.use": True,
})


def have(name):
    return os.path.exists(os.path.join(DATA, name))

def out(name):
    p = os.path.join(FIGS, name)
    plt.savefig(p + ".pdf")
    plt.savefig(p + ".png")
    plt.close()
    print("wrote", p)

def fig_identities():
    rows = load("validation.pkl")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    panels = [
        ("add", "(a) State addition", "Predicted squared residual", "Recomputed squared residual"),
        ("leak", "(b) Trace leakage", "Flux into missing states", "Trace loss rate"),
        ("remove", "(c) State removal", "Removed weight fraction", "Trace distance after removal"),
    ]
    for ax, (kind, title, xlabel, ylabel) in zip(axs, panels):
        x = np.array([r["rhs"] for r in rows if r["kind"] == kind])
        y = np.array([r["lhs"] for r in rows if r["kind"] == kind])
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, "--", color=GRAY, lw=0.9)
        ax.plot(x, y, MK[0], color=C[0], ms=3.5, alpha=0.8)
        err = np.max(np.abs(x - y))
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.text(0.04, 0.9, f"max dev. {err:.1e}", transform=ax.transAxes, fontsize=7.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    out("Figure_1")

def fig_quench_pareto():
    d = load("quench_pareto_n6.pkl")
    by = collections.defaultdict(list)
    for r in d["results"]:
        by[(r["g"], r["h"])].append(r)
    for h in (0.5,):
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=False)
        for ax, g in zip(axs, (0.5, 1.0, 2.0)):
            rs = by[(g, h)]
            fx = sorted([r for r in rs if r["kind"] == "fixed"], key=lambda r: r["par"])
            ax.plot([r["summary"]["circuits"] for r in fx], [r["summary"]["mean_td"] for r in fx], "-o",
                    color=GRAY, label="fixed $R$ (Hamming basis)")
            for r in fx:
                ax.annotate(str(r["par"]), (r["summary"]["circuits"], r["summary"]["mean_td"]), fontsize=6.5,
                            xytext=(2, 3), textcoords="offset points", color=GRAY)
            for j, kap in enumerate([0.3, None]):
                ad = sorted([r for r in rs if r["kind"] == "adaptive" and r["par"][1] == kap],
                            key=lambda r: r["summary"]["circuits"])
                ax.plot([r["summary"]["circuits"] for r in ad], [r["summary"]["mean_td"] for r in ad],
                        "-" + MK[j + 1], color=C[j], label=f"adaptive, $\\kappa$={kap}" if kap else "adaptive, no balance")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_title(f"$\\gamma/J={g}$, $h/J={h}$", fontsize=8.5)
            ax.set_xlabel("measurement settings")
        axs[0].set_ylabel(r"time-averaged trace distance")
        h_, l_ = axs[0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="outside upper center", ncol=3, frameon=False)
        out("Supplementary_Figure_1")


def fig_pulse():
    d = load("pulse_n6.pkl")
    rs = d["results"]
    from simulator import pulse as pulse_fn
    f = pulse_fn(d["hmax"], 0.0, d["tp"])
    ad = [r for r in rs if r["kind"] == "adaptive" and abs(r["par"]["leak_rel_thresh"] - 3e-3) < 1e-12]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    t_any = np.array(rs[0]["run"]["rec"]["t"])
    ax0 = axs[0, 0]
    ax0.plot(t_any, [f(x) for x in t_any], color=GRAY, lw=1)
    ax0.set_ylabel(r"$h(t)/J$")
    field_time = 0.88 * d["tp"]
    ax0.annotate("applied field", xy=(field_time, f(field_time)), xytext=(12, 6),
                 textcoords="offset points", color=GRAY, fontsize=8, va="bottom",
                 arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    for rank, color, style in [(7, GRAY, "-"), (16, C[2], "-.")]:
        r = next(x for x in rs if x["kind"] == "fixed" and x["par"] == rank)
        rec = r["run"]["rec"]; t = np.array(rec["t"])
        line = dict(color=color, linestyle=style, label=f"fixed R={rank}")
        axs[0, 1].plot(t, rec["S"], **line)
        axs[1, 0].semilogy(t, np.maximum(rec["trace_dist"], 1e-6), **line)
        axs[1, 1].plot(t, rec["circuits"], **line)
    for j, r in enumerate(sorted(ad, key=lambda r: r["par"].get("use_removal", True), reverse=True)):
        rec = r["run"]["rec"]; t = np.array(rec["t"])
        lab = "adaptive" if r["par"].get("use_removal", True) else "adaptive, no removal"
        col = [C[0], C[1]][j]
        axs[0, 1].plot(t, rec["S"], color=col, label=lab)
        axs[1, 0].semilogy(t, np.maximum(rec["trace_dist"], 1e-6), color=col, label=lab)
        axs[1, 1].plot(t, rec["circuits"], color=col, label=lab)
        ax0b = ax0.twinx() if j == 0 else ax0b
        # Ranks are integers sampled at the record times, so hold each value until the next record.
        ax0b.step(t, rec["R"], where="post", color=col, lw=1.4)
        if j == 0:
            ax0b.step(t, r["oracle"][1e-3], ":", where="post", color="k", lw=1.1)
            ax0b.set_ylabel("support size $R$, oracle rank")
            ax0b.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
            ax0b.grid(False)
            axs[0, 1].plot(t, rec["S_exact"], "--", color="k", lw=1, label="exact")
    # Both axes of panel (a) start at zero, so h = 0 and R = 1 sit at different heights.
    ax0.set_ylim(bottom=0); ax0b.set_ylim(bottom=0)
    axs[0, 1].set_ylabel("entropy"); axs[1, 0].set_ylabel("trace distance")
    axs[1, 1].set_ylabel("cumulative measurement settings")
    axs[1, 1].set_yscale("log")
    # Enlarge the late times in panel (c), where the curves separate.
    inset = axs[1, 0].inset_axes([0.33, 0.10, 0.65, 0.49])
    for line in axs[1, 0].get_lines():
        inset.semilogy(line.get_xdata(), line.get_ydata(), color=line.get_color(), linestyle=line.get_linestyle(), lw=0.9)
    inset.set_xlim(4, 8); inset.set_ylim(9e-4, 1.4e-2)
    inset.set_xticks([4, 5, 6, 7, 8])
    inset.tick_params(labelsize=6, length=2, pad=1.5)
    inset.tick_params(which="minor", length=1.2)
    inset.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for side in ("top", "right"):
        inset.spines[side].set_visible(True)
    for side in inset.spines.values():
        side.set_linewidth(0.6)
    axs[1, 0].set_xlabel(r"$Jt$"); axs[1, 1].set_xlabel(r"$Jt$")
    axs[0, 1].legend(frameon=False, fontsize=6.5)
    out("Figure_2")

def fig_splitting():
    d = load("splitting.pkl")
    rs = {r["name"]: r for r in d["results"]}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, name in zip(axs, ["rank-limited: Nl=6 XY, R=1", "circuit-limited: Nl=1 X, adaptive R"]):
        rec = rs[name]["run"]["rec"]; t = np.array(rec["t"])
        D2 = np.array(rec["residual_opt"]); Dr = np.array(rec["D2_rank"]); lk = np.array(rec["leak"])
        ax.semilogy(t, np.maximum(D2, 1e-12), color="k", lw=1.5, label=r"total $D^2$")
        ax.semilogy(t, np.maximum(Dr, 1e-12), color=C[1], label=r"rank part $\sum_c V_c^2$")
        ax.semilogy(t, np.maximum(D2 - Dr, 1e-12), color="#6fb1ff", lw=1.5, dashes=(3.5, 3.5), label=r"$D_{\rm circuit}^2$")
        ax.semilogy(t, np.maximum(lk ** 2, 1e-12), ":", color=GRAY, label=r"$\Gamma_{\rm leak}^2$")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-12, 1, 2)))
        ttl = {"rank-limited: Nl=6 XY, R=1": "R=1, 6 layers $R_xR_yR_{zz}$",
               "circuit-limited: Nl=1 X, adaptive R": "adaptive R, 1 layer $R_xR_{zz}$"}[name]
        ax.set_title(ttl, fontsize=8.5); ax.set_xlabel(r"$Jt$")
        ax.set_ylabel(r"$D^2$ and its parts ($J^2$)")
    axs[0].legend(frameon=False, fontsize=6.5)
    out("Figure_4")

def scaling_table():
    """Collect fixed/adaptive results per (scenario, n), including the n=6 runs in pulse_n6.pkl and quench_pareto_n6.pkl."""
    rows = []
    if have("scaling.pkl"):
        for r in load("scaling.pkl")["results"]:
            rows.append(dict(scen=r["scen"], n=r["n"], kind=r["kind"], par=r["par"], s=r["summary"], orc=max(r["oracle"])))
    if have("pulse_n6.pkl"):
        for r in load("pulse_n6.pkl")["results"]:
            if r["kind"] == "adaptive" and not r["par"].get("use_removal", True):
                continue
            par = r["par"] if r["kind"] == "fixed" else dict(leak_rel_thresh=r["par"]["leak_rel_thresh"], balance_kappa=0.3)
            rows.append(dict(scen="pulse", n=6, kind=r["kind"], par=par, s=r["summary"], orc=max(r["oracle"][1e-3])))
    if have("quench_pareto_n6.pkl"):
        for r in load("quench_pareto_n6.pkl")["results"]:
            if (r["g"], r["h"]) != (1.0, 0.5):
                continue
            if r["kind"] == "adaptive":
                if r["par"][1] != 0.3 or r["par"][0] not in (3e-3, 1e-2):
                    continue
                par = dict(leak_rel_thresh=r["par"][0], balance_kappa=0.3)
            else:
                par = r["par"]
            rows.append(dict(scen="quench", n=6, kind=r["kind"], par=par, s=r["summary"], orc=max(r["oracle"])))
    return rows

def matched_fixed_cost(fixed, target):
    """Circuits the fixed-rank family needs to reach mean TD <= target (log-log interpolation).
    Returns (cost, exact_flag); exact_flag False means no fixed rank reached the target (lower bound)."""
    pts = sorted([(f["s"]["circuits"], f["s"]["mean_td"]) for f in fixed])
    for (c0, e0), (c1, e1) in zip(pts, pts[1:]):
        if e0 > target >= e1:
            w = (np.log(target) - np.log(e0)) / (np.log(e1) - np.log(e0))
            return float(np.exp(np.log(c0) + w * (np.log(c1) - np.log(c0)))), True
    if pts[0][1] <= target:
        return pts[0][0], True
    return pts[-1][0], False

def hindsight_runs(scen="pulse"):
    """Adaptive runs that rank the states and the matching fixed hindsight-basis runs."""
    if scen == "pulse":
        return load("hindsight.pkl")
    data = load("hindsight_quench.pkl")
    return dict(ranks=data["ranks"], fixed=[r for r in data["results"] if r["kind"] == "hindsight"])

def hindsight_savings(scen="pulse"):
    """Match each default adaptive run to its fixed hindsight-basis runs."""
    hindsight = hindsight_runs(scen)
    ranking = []
    for run in sorted(hindsight["ranks"], key=lambda run: run["n"]):
        fixed = [dict(s=row["summary"]) for row in hindsight["fixed"] if row["n"] == run["n"]]
        adaptive = run["summary"]
        count, bracketed = matched_fixed_cost(fixed, adaptive["mean_td"])
        if not bracketed:
            raise ValueError("hindsight benchmark has no matched-accuracy bracket")
        ranking.append(dict(n=run["n"], settings_ratio=count / adaptive["circuits"]))
    return ranking

def fig_certificate():
    name = "certificate_4_6.pkl"
    if not have(name):
        return
    results = load(name)["results"]
    for larger in ("certificate_8.pkl", "certificate_10.pkl"):
        if have(larger):
            results += load(larger)["results"]
    records = {(r["n"], r["scen"], r["kind"]): r["run"]["rec"] for r in results}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), width_ratios=[1, 1, 1.38])
    axs[1].sharey(axs[0])
    axs[1].tick_params(labelleft=False)
    for ax, scen, panel in zip(axs[:2], ("pulse", "quench"), ("(a)", "(b)")):
        rec = records[6, scen, "adaptive"]
        t = np.array(rec["t"])
        ax.semilogy(t, np.maximum(rec["trace_dist"], 1e-8), color="k", lw=1.3, label="error (trace distance)")
        ax.semilogy(t, np.maximum(rec["cert"], 1e-8), color=C[0], label="bound")
        ax.set_title(f"{panel} {scen.capitalize()}, $n=6$, adaptive", loc="left", fontsize=8)
        ax.set_xlabel(r"$Jt$")
        ax.set_ylim(1e-6, 2)
    axs[0].set_ylabel("Error or bound")
    axs[0].legend(frameon=False, fontsize=6.3, loc="lower right")

    sizes = sorted({r["n"] for r in results})
    rows = []
    for scen in ("pulse", "quench"):
        for kind in ("fixed", "adaptive"):
            cells = [f"{scen.capitalize()}, {kind}"]
            for n in sizes:
                rec = records[n, scen, kind]
                error = np.asarray(rec["trace_dist"])
                bound = np.asarray(rec["cert"])
                positive = bound > 0
                cells.append(f"{np.max(error[positive] / bound[positive]):.3f}")
            rows.append(cells)
    ax = axs[2]
    ax.set_axis_off()
    ax.set_title("(c) Maximum error / bound", loc="left", fontsize=8)
    table = ax.table(cellText=rows, colLabels=[""] + [f"$n={n}$" for n in sizes],
                     colWidths=[0.39] + [0.61 / len(sizes)] * len(sizes),
                     cellLoc="right", colLoc="right", bbox=[0, 0.18, 1, 0.70], edges="open")
    table.auto_set_font_size(False)
    table.set_fontsize(7.1)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.025
        if col == 0:
            cell.set_text_props(ha="left")
        if row in (0, 2, 4):
            cell.visible_edges = "B"
            cell.set_edgecolor("#999999")
            cell.set_linewidth(0.5)
    out("Figure_5")
