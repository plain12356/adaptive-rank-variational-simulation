"""Journal-size (APS/PRR) versions of the main figures: 7.0 in double column, 8 pt text, vector PDF."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import make_figures as mf
from common import *

PRR = os.path.join(FIGS, "prr")
os.makedirs(PRR, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.titlesize": 8, "lines.linewidth": 1.3, "lines.markersize": 3.8,
                     "font.family": "sans-serif"})
_subplots = plt.subplots


def subplots_prr(*a, figsize=None, **k):
    if figsize is not None and figsize[0] > 7.0:
        s = 7.0 / figsize[0]
        figsize = (7.0, figsize[1] * s)
    return _subplots(*a, figsize=figsize, **k)


plt.subplots = subplots_prr
NAMES = {}


def _polish(fig):
    """APS polish: panel letters, readable ticks on narrow log axes, N_l instead of Nl."""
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


def out_prr(name):
    _polish(plt.gcf())
    tgt = NAMES.get(name, name)
    plt.savefig(os.path.join(PRR, tgt + ".pdf"))
    plt.savefig(os.path.join(PRR, tgt + ".png"), dpi=300)
    plt.close()
    print("wrote", tgt)


mf.out = out_prr


def fig_scaling_main():
    sv = mf.hindsight_savings()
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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for scen, col, mk, lab in [("pulse", "#555555", "o", "pulse vs Hamming basis"),
                               ("quench", "#b8b8b0", "s", "quench vs Hamming basis")]:
        pts = [(n,) + ham[(scen, n)] for n in ns if (scen, n) in ham]
        x = [p[0] for p in pts]; m = [p[1] for p in pts]
        ax.errorbar(x, m, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], fmt="-" + mk, color=col,
                    capsize=2, label=lab)
    ax.plot([s["n"] for s in sv], [s["settings_ratio"] for s in sv], "-D", color=mf.C[0], label="pulse vs hindsight basis")
    ax.axhline(1, color="#999999", lw=0.8, ls="--")
    ax.set_xlabel("qubits $n$"); ax.set_ylabel("cost saving at matched accuracy"); ax.set_xticks(ns)
    ax.set_ylim(0, 5.6); ax.legend(frameon=False, loc="upper left"); 
    orc = {n: max(r["orc"] for r in rows if r["scen"] == "pulse" and r["n"] == n) for n in ns}
    ad = {n: [r for r in rows if r["scen"] == "pulse" and r["n"] == n and r["kind"] == "adaptive"
              and r["par"] == dict(leak_rel_thresh=3e-3, balance_kappa=0.3)][0]["s"] for n in ns}
    bx.semilogy(ns, [orc[n] for n in ns], "-o", color="k", label="peak oracle rank ($\\epsilon=10^{-3}$)")
    bx.semilogy(ns, [ad[n]["R_max"] for n in ns], "-^", color=mf.C[0], alpha=0.55, label="adaptive, peak $R$")
    bx.semilogy(ns, [ad[n]["R_mean"] for n in ns], "-D", color=mf.C[0], label="adaptive, time-averaged $R$")
    bx.set_yticks([4, 6, 10, 20, 40, 80]); bx.set_yticklabels(["4", "6", "10", "20", "40", "80"])
    bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.set_xlabel("qubits $n$"); bx.set_ylabel("rank"); bx.set_xticks(ns); bx.legend(frameon=False, loc="upper left")
    
    out_prr("fig3_scaling")


if __name__ == "__main__":
    NAMES.update({"fig1_identities": "fig1_identities", "fig4_pulse": "fig2_pulse", "fig3_pareto_h0.5": "fig4_quench_pareto",
                  "fig5_splitting": "fig5_splitting", "fig11_certificate": "fig6_certificate",
                  "fig10_scaling": "figS1_scaling_pareto", "fig9_santos3x3": "figS2_santos3x3",
                  "fig8_shots": "figS3_shots", "fig7_dephasing": "figS4_dephasing", "fig4b_pulse_condM": "figS5_condM",
                  "fig3_pareto_h1.0": "figS6_pareto_h1", "fig2_quench_traces": "figS7_quench_traces"})
    mf.fig_identities(); mf.fig_pulse(); fig_scaling_main(); mf.fig_quench_pareto(); mf.fig_splitting()
    mf.fig_certificate(); mf.fig_scaling(); mf.fig_3x3(); mf.fig_shots(); mf.fig_dephasing()
