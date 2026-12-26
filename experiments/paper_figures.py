"""Figure sizes and styling for the paper: up to 7.0 in wide, 8 pt text, vector PDF."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import make_figures as mf
from common import *

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.titlesize": 8, "lines.linewidth": 1.3, "lines.markersize": 3.8,
                     "font.family": "sans-serif"})
_subplots = plt.subplots


def fitted_subplots(*a, figsize=None, **k):
    if figsize is not None and figsize[0] > 7.0:
        s = 7.0 / figsize[0]
        figsize = (7.0, figsize[1] * s)
    return _subplots(*a, figsize=figsize, **k)


plt.subplots = fitted_subplots


def _polish(fig):
    """Panel letters, readable ticks on narrow log axes, N_l instead of Nl."""
    import matplotlib.ticker as tk
    seen, k = [], 0
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        pos = tuple(round(v, 3) for v in ax.get_position().bounds)
        twin = pos in seen
        seen.append(pos)
        for axis, lim in (("y", ax.get_ylim()), ("x", ax.get_xlim())):
            sc = ax.get_yscale() if axis == "y" else ax.get_xscale()
            if sc == "log" and lim[0] > 0 and lim[1] / lim[0] < 10:
                a = ax.yaxis if axis == "y" else ax.xaxis
                a.set_major_locator(tk.LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
                a.set_major_formatter(tk.FuncFormatter(lambda v, _: f"{v:.2g}"))
                a.set_minor_formatter(tk.NullFormatter())
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_text(t.get_text().replace("Nl=", "$N_l$=").replace("ad.R", "adaptive R"))
        if twin or len([a for a in fig.axes if a.get_visible()]) < 2:
            continue
        if not ax.get_title(loc="left").startswith("("):
            ax.text(-0.02, 1.02, f"({chr(97 + k)})", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=8, fontweight="bold")
        k += 1


def save_current(name):
    _polish(plt.gcf())
    plt.savefig(os.path.join(FIGS, name + ".pdf"))
    plt.savefig(os.path.join(FIGS, name + ".png"), dpi=300)
    plt.close()
    print("wrote", name)


mf.out = save_current


def fig_scaling_main():
    rows = mf.scaling_table()
    ns = [4, 6, 8, 10]
    ham = {}
    for scen in ("pulse", "quench"):
        for n in ns:
            fx = [r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "fixed"]
            ad = [r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "adaptive"]
            if fx and ad:
                v = [mf.matched_fixed_cost(fx, a["s"]["mean_td"])[0] / a["s"]["circuits"] for a in ad]
                ham[(scen, n)] = (np.median(v), min(v), max(v))
    fig = plt.figure(figsize=(7.0, 6.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.5, 3.7])
    ax, bx = top.subplots(1, 2)
    for scen, col, mk, lab in [("pulse", "#555555", "o", "pulse vs Hamming basis"),
                               ("quench", "#b8b8b0", "s", "quench vs Hamming basis")]:
        pts = [(n,) + ham[(scen, n)] for n in ns if (scen, n) in ham]
        x = [p[0] for p in pts]; m = [p[1] for p in pts]
        ax.errorbar(x, m, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], fmt="-" + mk, color=col,
                    capsize=2, label=lab)
    for scen, col, mk in (("pulse", mf.C[0], "D"), ("quench", "#8fbbee", "^")):
        sv = mf.hindsight_savings(scen)
        ax.plot([s["n"] for s in sv], [s["settings_ratio"] for s in sv], "-" + mk, color=col, label=f"{scen} vs hindsight basis")
    ax.axhline(1, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("qubits $n$"); ax.set_ylabel("cost ratio (fixed / adaptive)"); ax.set_xticks(ns)
    ax.set_ylim(0, 6.6)
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    order = [f"{scen} vs {basis} basis" for basis in ("Hamming", "hindsight") for scen in ("pulse", "quench")]
    ax.legend([handles[k] for k in order], order, frameon=False, loc="upper left")
    orc = {n: max(r["orc"] for r in rows if r["scen"] == "pulse" and r["n"] == n) for n in ns}
    ad = {n: [r for r in rows if r["scen"] == "pulse" and r["n"] == n and r["kind"] == "adaptive"
              and r["par"] == dict(leak_rel_thresh=3e-3, balance_kappa=0.3)][0]["s"] for n in ns}
    bx.semilogy(ns, [orc[n] for n in ns], "-o", color="k", label="peak oracle rank ($\\epsilon=10^{-3}$)")
    bx.semilogy(ns, [ad[n]["R_max"] for n in ns], "-^", color=mf.C[0], alpha=0.55, label="adaptive, peak $R$")
    bx.semilogy(ns, [ad[n]["R_mean"] for n in ns], "-D", color=mf.C[0], label="adaptive, time-averaged $R$")
    bx.set_yticks([4, 6, 10, 20, 40, 80]); bx.set_yticklabels(["4", "6", "10", "20", "40", "80"])
    bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.set_xlabel("qubits $n$"); bx.set_ylabel("rank"); bx.set_xticks(ns); bx.legend(frameon=False, loc="upper left")
    panel_letter(ax, "a"); panel_letter(bx, "b")
    cx = bottom.subplots(2, 4)
    cost_panels(cx[0], "pulse", "cdef")
    cost_panels(cx[1], "quench", "ghij")
    for panel in cx[0]:
        panel.set_xlabel("")
    bottom.legend(*cx[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save_figure(fig, "Figure_3")


def cost_panels(axs, scen, letters):
    """Mean trace distance against measurement settings for every run of one scenario, one panel per system size."""
    rows = mf.scaling_table()
    default = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)
    fixed = mf.hindsight_runs(scen)["fixed"]
    for ax, n, letter in zip(axs, (4, 6, 8, 10), letters):
        group = [r for r in rows if r["scen"] == scen and r["n"] == n]
        hamming = sorted((r["par"], r["s"]["circuits"], 100 * r["s"]["mean_td"])
                         for r in group if r["kind"] == "fixed" and r["par"] > 4)
        ax.plot([h[1] for h in hamming], [h[2] for h in hamming], "-o", color=mf.GRAY, label="fixed, Hamming basis")
        for R, cost, error in hamming:
            ax.annotate(str(R), (cost, error), fontsize=5.5, color=mf.GRAY, xytext=(2, 3), textcoords="offset points")
        best = sorted((f["summary"]["circuits"], 100 * f["summary"]["mean_td"]) for f in fixed if f["n"] == n)
        ax.plot([b[0] for b in best], [b[1] for b in best], "--^", color=mf.C[1], ms=3.8, lw=1.0,
                label="fixed, hindsight basis")
        other = [r["s"] for r in group if r["kind"] == "adaptive" and r["par"] != default]
        ax.plot([s["circuits"] for s in other], [100 * s["mean_td"] for s in other], "s", color=mf.C[0], mfc="none",
                ms=3.5, label="adaptive, other thresholds")
        s = next(r["s"] for r in group if r["kind"] == "adaptive" and r["par"] == default)
        ax.plot([s["circuits"]], [100 * s["mean_td"]], "s", color=mf.C[0], ms=5, label="adaptive, default")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
        ax.margins(x=0.12, y=0.12)
        ax.set_xlabel("measurement settings")
        ax.text(0.97, 0.95, f"{scen}, $n={n}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        panel_letter(ax, letter)
    axs[0].set_ylabel("mean trace distance\n" + r"($\times10^{-2}$)")


def panel_letter(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")


def save_figure(fig, name):
    fig.savefig(os.path.join(FIGS, name + ".pdf"))
    fig.savefig(os.path.join(FIGS, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", name)
