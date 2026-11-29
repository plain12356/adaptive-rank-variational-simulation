"""Produce all paper figures from data/*.pkl (skips any experiment that has not been run)."""
import os
import collections

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from common import *

# validated categorical order (dataviz reference palette, light mode); paired with markers because
# slots 3-5 are below 3:1 contrast against white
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


# ----------------------------------------------------------------------------------------------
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
    out("fig1_identities")


# ----------------------------------------------------------------------------------------------
def fig_quench_pareto():
    d = load("quench_pareto_n6.pkl")
    by = collections.defaultdict(list)
    for r in d["results"]:
        by[(r["g"], r["h"])].append(r)
    for h in (0.5, 1.0):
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
            ax.set_xlabel("total circuits")
        axs[0].set_ylabel(r"time-averaged trace distance")
        h_, l_ = axs[0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="outside upper center", ncol=3, frameon=False)
        out(f"fig3_pareto_h{h}")

    # time traces gamma=1, h=0.5
    rs = by[(1.0, 0.5)]
    pick = [("fixed", 7), ("fixed", 22), ("adaptive", (3e-3, 0.3))]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)
    for j, (kind, par) in enumerate(pick):
        r = [x for x in rs if x["kind"] == kind and x["par"] == par][0]
        rec = r["run"]["rec"]; t = np.array(rec["t"])
        lab = f"fixed R={par}" if kind == "fixed" else "adaptive"
        col = [GRAY, C[2], C[0]][j]
        axs[0, 0].plot(t, rec["sz"], color=col, label=lab)
        axs[0, 1].plot(t, rec["S"], color=col)
        axs[1, 0].semilogy(t, np.maximum(rec["trace_dist"], 1e-6), color=col)
        axs[1, 1].plot(t, rec["R"], color=col, label=lab)
        if j == 0:
            axs[0, 0].plot(t, rec["sz_exact"], "--", color="k", lw=1, label="exact")
            axs[0, 1].plot(t, rec["S_exact"], "--", color="k", lw=1)
            axs[1, 1].plot(t, r["oracle"], ":", color="k", lw=1.2, label=r"oracle rank ($\epsilon=10^{-3}$)")
    axs[0, 0].set_ylabel(r"$s_z$"); axs[0, 1].set_ylabel("von Neumann entropy")
    axs[1, 0].set_ylabel("trace distance"); axs[1, 1].set_ylabel("rank $R(t)$")
    axs[1, 0].set_xlabel(r"$Jt$"); axs[1, 1].set_xlabel(r"$Jt$")
    axs[0, 0].legend(frameon=False); axs[1, 1].legend(frameon=False, loc="lower right")
    out("fig2_quench_traces")


# ----------------------------------------------------------------------------------------------
def fig_pulse():
    d = load("pulse_n6.pkl")
    rs = d["results"]
    from adaptive_lrqte import pulse as pulse_fn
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
        ax0b.plot(t, rec["R"], color=col, lw=1.4)
        if j == 0:
            ax0b.plot(t, r["oracle"][1e-3], ":", color="k", lw=1.1)
            ax0b.set_ylabel("rank")
            ax0b.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
            ax0b.grid(False)
            axs[0, 1].plot(t, rec["S_exact"], "--", color="k", lw=1, label="exact")
    axs[0, 1].set_ylabel("entropy"); axs[1, 0].set_ylabel("trace distance"); axs[1, 1].set_ylabel("cumulative circuits")
    axs[1, 1].set_yscale("log")
    axs[1, 0].set_xlabel(r"$Jt$"); axs[1, 1].set_xlabel(r"$Jt$")
    axs[0, 1].legend(frameon=False, fontsize=6.5)
    out("fig4_pulse")
    # conditioning
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for j, r in enumerate(sorted(ad, key=lambda r: r["par"].get("use_removal", True), reverse=True)):
        rec = r["run"]["rec"]
        lab = "with removal" if r["par"].get("use_removal", True) else "no removal"
        ax.semilogy(rec["t"], rec["condM"], color=[C[0], C[1]][j], label=lab)
    ax.set_xlabel(r"$Jt$"); ax.set_ylabel(r"cond($M_{\theta\theta}$)"); ax.legend(frameon=False)
    out("fig4b_pulse_condM")


# ----------------------------------------------------------------------------------------------
def fig_splitting():
    d = load("splitting.pkl")
    rs = {r["name"]: r for r in d["results"]}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, name in zip(axs, ["rank-limited: Nl=6 XY, R=1", "circuit-limited: Nl=1 X, adaptive R"]):
        rec = rs[name]["run"]["rec"]; t = np.array(rec["t"])
        D2 = np.array(rec["residual_opt"]); Dr = np.array(rec["D2_rank"]); lk = np.array(rec["leak"])
        ax.semilogy(t, np.maximum(D2, 1e-12), color="k", lw=1.2, label=r"$D^2$")
        ax.semilogy(t, np.maximum(Dr, 1e-12), color=C[1], label=r"rank part $\sum_c V_c^2$")
        ax.semilogy(t, np.maximum(D2 - Dr, 1e-12), color=C[0], label="circuit part")
        ax.semilogy(t, np.maximum(lk ** 2, 1e-12), ":", color=GRAY, label=r"$\Gamma_{\rm leak}^2$")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(10.0 ** np.arange(-12, 1, 2)))
        ttl = {"rank-limited: Nl=6 XY, R=1": "R=1, 6 layers $R_xR_yR_{zz}$",
               "circuit-limited: Nl=1 X, adaptive R": "adaptive R, 1 layer $R_xR_{zz}$"}[name]
        ax.set_title(ttl, fontsize=8.5); ax.set_xlabel(r"$Jt$")
    axs[0].legend(frameon=False, fontsize=6.5)
    out("fig5_splitting")


def fig_dephasing():
    d = load("dephasing.pkl")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, g in zip(axs, (0.2, 1.0)):
        rs = [r for r in d["results"] if r["g"] == g]
        for j, r in enumerate(sorted(rs, key=lambda r: (r["kind"], r["par"]))):
            rec = r["run"]["rec"]
            lab = f"{r['kind']} " + (f"R={r['par']}" if r["kind"] == "fixed" else f"$R_{{max}}$={r['par']}")
            ax.semilogy(rec["t"], np.maximum(rec["trace_dist"], 1e-6), color=(C + C)[j], label=lab)
        ax.set_title(f"Z dephasing, $\\gamma/J={g}$", fontsize=8.5); ax.set_xlabel(r"$Jt$")
        ax2 = ax.twinx()
        ax2.plot(rs[0]["run"]["rec"]["t"], rs[0]["oracle"][1e-3], ":", color="k", lw=1)
        ax2.set_ylabel("oracle rank (dotted)", fontsize=7.5)
    axs[0].set_ylabel("trace distance"); axs[0].legend(frameon=False, fontsize=6)
    out("fig7_dephasing")


def fig_shots():
    d = load("shots.pkl")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for j, kind in enumerate(["fixed", "adaptive"]):
        xs, ys, es = [], [], []
        for shots in [2000, 10000, 100000, None]:
            v = [r["summary"]["mean_td"] for r in d["results"] if r["kind"] == kind and r["shots"] == shots]
            if v:
                xs.append(shots if shots else 1e6); ys.append(np.mean(v)); es.append(np.std(v))
        ax.errorbar(xs, ys, yerr=es, fmt="-" + MK[j], color=[GRAY, C[0]][j], capsize=2, label=kind)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("shots per circuit ($10^6$ = exact)")
    ax.set_ylabel("mean trace distance"); ax.legend(frameon=False)
    out("fig8_shots")


def fig_3x3():
    d = load("santos3x3.pkl")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)
    for j, r in enumerate(d["results"]):
        rec = r["run"]["rec"]; t = np.array(rec["t"])
        lab = f"{'+'.join(r['single'])}, {r['kind']}"
        axs[0, 0].plot(t, rec["sz"], "-" + MK[j], color=C[j], markevery=3, label=lab)
        axs[0, 1].plot(t, rec["purity"], "-" + MK[j], color=C[j], markevery=3)
        axs[1, 0].semilogy(t, np.maximum(rec["infidelity"], 1e-7), "-" + MK[j], color=C[j], markevery=3)
        axs[1, 1].plot(t, rec["R"], "-" + MK[j], color=C[j], markevery=3)
        if j == 0:
            axs[0, 0].plot(t, rec["sz_exact"], "--k", lw=1, label="exact")
            axs[0, 1].plot(t, rec["purity_exact"], "--k", lw=1)
            axs[1, 1].plot(t, r["oracle"], ":k", lw=1, label="oracle rank")
    axs[0, 0].set_ylabel(r"$s_z$"); axs[0, 1].set_ylabel(r"purity Tr$\hat\rho^2$")
    axs[1, 0].set_ylabel(r"$1-F$"); axs[1, 1].set_ylabel("rank")
    axs[1, 0].set_xlabel(r"$Jt$"); axs[1, 1].set_xlabel(r"$Jt$")
    axs[0, 0].legend(frameon=False, fontsize=6.5); axs[1, 1].legend(frameon=False, fontsize=6.5)
    out("fig9_santos3x3")


def table_ablation():
    d = load("ablation_n6.pkl")
    lines = ["scenario & variant & mean TD & max TD & circuits & $R_{\\max}$ & adds & removals \\\\"]
    for scen in ("quench", "pulse"):
        for r in [x for x in d["results"] if x["scen"] == scen]:
            s = r["summary"]
            lines.append(f"{scen} & {r['name']} & {s['mean_td']:.2e} & {s['max_td']:.2e} & {s['circuits']:.2e} & "
                         f"{s['R_max']} & {s['n_add']} & {s['n_remove']} \\\\")
    p = os.path.join(FIGS, "table_ablation.tex")
    open(p, "w").write("\n".join(lines))
    print("\n".join(lines))


# ----------------------------------------------------------------------------------------------
def scaling_table():
    """Collect fixed/adaptive results per (scenario, n), including the n=6 runs from the earlier scripts."""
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


def hindsight_savings():
    """Match each adaptive pulse run to its fixed hindsight-basis runs."""
    hindsight = load("hindsight.pkl")
    ranking = []
    for run in sorted(hindsight["ranks"], key=lambda run: run["n"]):
        fixed = [dict(s=row["summary"]) for row in hindsight["fixed"] if row["n"] == run["n"]]
        adaptive = run["summary"]
        count, bracketed = matched_fixed_cost(fixed, adaptive["mean_td"])
        if not bracketed:
            raise ValueError("hindsight benchmark has no matched-accuracy bracket")
        ranking.append(dict(n=run["n"], settings_ratio=count / adaptive["circuits"]))
    return ranking


def fig_scaling():
    rows = scaling_table()
    if not rows:
        return
    lines = ["| scenario | n | peak oracle rank | adaptive leak thr. | adaptive mean TD | adaptive circuits | adaptive R mean / max | "
             "best fixed mean TD | matched fixed circuits | saving |", "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for scen in ("pulse", "quench"):
        for n in sorted({r["n"] for r in rows if r["scen"] == scen}):
            fx = [r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "fixed"]
            ad = [r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "adaptive"]
            if not fx or not ad:
                continue
            best = min(f["s"]["mean_td"] for f in fx)
            for a in sorted(ad, key=lambda a: (a["par"]["leak_rel_thresh"], a["par"]["balance_kappa"])):
                c, ok = matched_fixed_cost(fx, a["s"]["mean_td"])
                sav = c / a["s"]["circuits"]
                summ.setdefault((scen, (a["par"]["leak_rel_thresh"], a["par"]["balance_kappa"])), []).append((n, sav, ok))
                lines.append(f"| {scen} | {n} | {a['orc']} | {a['par']['leak_rel_thresh']:g}, k={a['par']['balance_kappa']} | {a['s']['mean_td']:.2e} | "
                             f"{a['s']['circuits']:.2e} | {a['s']['R_mean']:.1f} / {a['s']['R_max']} | {best:.2e} | "
                             f"{c:.2e}{'' if ok else ' (>)'} | {sav:.1f}x{'' if ok else ' (lower bound)'} |")
    open(os.path.join(FIGS, "table_scaling.md"), "w").write("\n".join(lines))
    print("\n".join(lines))

    ns_all = sorted({r["n"] for r in rows})
    fig, axs = plt.subplots(2, len(ns_all) + 1, figsize=(9.5, 4.6),
                            gridspec_kw=dict(width_ratios=[1] * len(ns_all) + [1.25]))
    for i, scen in enumerate(("pulse", "quench")):
        for j, n in enumerate(ns_all):
            ax = axs[i, j]
            fx = sorted([r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "fixed"],
                        key=lambda r: r["s"]["circuits"])
            ad = [r for r in rows if r["scen"] == scen and r["n"] == n and r["kind"] == "adaptive"]
            if not fx:
                ax.set_visible(False)
                continue
            ax.plot([r["s"]["circuits"] for r in fx], [r["s"]["mean_td"] for r in fx], "-o", color=GRAY,
                    label="fixed $R$")
            for r in fx:
                ax.annotate(str(r["par"]), (r["s"]["circuits"], r["s"]["mean_td"]), fontsize=6, color=GRAY,
                            xytext=(2, 2), textcoords="offset points")
            ax.plot([r["s"]["circuits"] for r in ad], [r["s"]["mean_td"] for r in ad], MK[1], color=C[0],
                    ms=6, label="adaptive")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v*1e3:.1f}"))
            ax.set_title(f"{scen}, n={n}", fontsize=8)
            if i == 1:
                ax.set_xlabel("circuits")
            if j == 0:
                ax.set_ylabel(r"mean trace distance ($10^{-3}$)")
        ax = axs[i, -1]
        pts = collections.defaultdict(list)
        for (sc, thr), lst in summ.items():
            if sc == scen:
                for (n_, sav, ok) in lst:
                    pts[n_].append(sav)
        if pts:
            nn = sorted(pts)
            med = [np.median(pts[k]) for k in nn]
            lo = [med[j] - min(pts[k]) for j, k in enumerate(nn)]
            hi = [max(pts[k]) - med[j] for j, k in enumerate(nn)]
            ax.errorbar(nn, med, yerr=[lo, hi], fmt="-o", color=C[0], capsize=3,
                        label="median (range)")
            for k in nn:
                ax.annotate(f"{len(pts[k])}", (k, max(pts[k])), fontsize=6, xytext=(3, 2),
                            textcoords="offset points", color=GRAY)
        ax.axhline(1.0, color=GRAY, lw=0.8)
        ax.set_xlabel("n"); ax.set_ylabel("cost saving vs fixed rank"); ax.set_title(f"{scen}: saving", fontsize=8)
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    axs[0, 0].legend(frameon=False, fontsize=6.5)
    out("fig10_scaling")


if __name__ == "__main__" and os.environ.get("ONLY_SCALING"):
    fig_scaling()


def fig_certificate():
    name = "certificate_4_6.pkl"
    if not have(name):
        return
    results = load(name)["results"]
    if have("certificate_8.pkl"):
        results += load("certificate_8.pkl")["results"]
    records = {(r["n"], r["scen"], r["kind"]): r["run"]["rec"] for r in results}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55), width_ratios=[1, 1, 1.38])
    axs[1].sharey(axs[0])
    axs[1].tick_params(labelleft=False)
    for ax, scen, panel in zip(axs[:2], ("pulse", "quench"), ("(a)", "(b)")):
        rec = records[6, scen, "adaptive"]
        t = np.array(rec["t"])
        ax.semilogy(t, np.maximum(rec["trace_dist"], 1e-8), color="k", lw=1.3, label="true trace distance")
        ax.semilogy(t, np.maximum(rec["cert"], 1e-8), color=C[0], label=r"certificate, exact $\|r\|_1$")
        ax.semilogy(t, np.maximum(rec["cert_hw"], 1e-8), "--", color=C[1], label="rank-based surrogate")
        ax.set_title(f"{panel} {scen.capitalize()}, $n=6$, adaptive", loc="left", fontsize=8)
        ax.set_xlabel(r"$Jt$")
        ax.set_ylim(1e-6, 2)
    axs[0].set_ylabel("Trace distance or bound")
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
                cells.append(f"{np.max(error[positive] / bound[positive]):.4f}")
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
    out("fig11_certificate")


if __name__ == "__main__" and os.environ.get("ONLY_CERT"):
    fig_certificate()


if __name__ == "__main__":
    for name, fn in [("validation.pkl", fig_identities), ("quench_pareto_n6.pkl", fig_quench_pareto),
                     ("pulse_n6.pkl", fig_pulse), ("splitting.pkl", fig_splitting), ("dephasing.pkl", fig_dephasing),
                     ("shots.pkl", fig_shots), ("santos3x3.pkl", fig_3x3), ("ablation_n6.pkl", table_ablation),
                     ("scaling.pkl", fig_scaling)]:
        if have(name):
            fn()
        else:
            print("skip", name)
