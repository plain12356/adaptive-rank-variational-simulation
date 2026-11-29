"""Savings of each adaptive variant against the envelope of ALL fixed configurations
(4 layers Hamming basis, 4 layers hindsight basis, 6 layers hindsight basis)."""
from common import *
import make_figures as mf


def envelope(points):
    """Pareto front (circuits ascending, error strictly decreasing)."""
    pts = sorted(points, key=lambda p: p["s"]["circuits"])
    out, best = [], np.inf
    for p in pts:
        if p["s"]["mean_td"] < best:
            out.append(p); best = p["s"]["mean_td"]
    return out


def hull(env):
    """Lower convex hull in (log circuits, log error): the conservative baseline when intermediate fixed
    configurations are assumed to interpolate (monotone chain on the Pareto front)."""
    out = []
    for p in env:
        xp, yp = np.log(p["s"]["circuits"]), np.log(p["s"]["mean_td"])
        while len(out) >= 2:
            x1, y1 = np.log(out[-2]["s"]["circuits"]), np.log(out[-2]["s"]["mean_td"])
            x2, y2 = np.log(out[-1]["s"]["circuits"]), np.log(out[-1]["s"]["mean_td"])
            if (x2 - x1) * (yp - y1) - (y2 - y1) * (xp - x1) <= 0:   # middle point above the chord
                out.pop()
            else:
                break
        out.append(p)
    return out


def table(verbose=True):
    rows = mf.scaling_table()
    hs = load("hindsight.pkl")
    gr = load("growth.pkl")["results"] if mf.have("growth.pkl") else []
    res = []
    for n in (4, 6, 8, 10):
        fixed = [dict(s=r["s"], par=f"L4 Ham R={r['par']}") for r in rows
                 if r["scen"] == "pulse" and r["n"] == n and r["kind"] == "fixed"]
        fixed += [dict(s=f["summary"], par=f"L4 hind R={f['R']}") for f in hs["fixed"] if f["n"] == n]
        fixed += [dict(s=g["summary"], par=f"L6 hind R={g['R']}") for g in gr if g["n"] == n and g["kind"] == "fixed6"]
        env = hull(envelope(fixed))
        ad = {"adaptive L4": [r["s"] for r in rows if r["scen"] == "pulse" and r["n"] == n and r["kind"] == "adaptive"
                              and r["par"] == dict(leak_rel_thresh=3e-3, balance_kappa=0.3)]}
        for k in ("adapt6", "growth"):
            ad[{"adapt6": "adaptive L6", "growth": "adaptive R + growth"}[k]] = \
                [g["summary"] for g in gr if g["n"] == n and g["kind"] == k]
        for name, lst in ad.items():
            if not lst:
                continue
            s = lst[0]
            c, ok = mf.matched_fixed_cost(env, s["mean_td"])
            res.append(dict(n=n, name=name, td=s["mean_td"], circ=s["circuits"], Nth=s["N_theta"],
                            saving=c / s["circuits"], exact=ok, env=[(e["par"], e["s"]["mean_td"], e["s"]["circuits"]) for e in env]))
            if verbose:
                print(f"n={n} {name:20s} TD={s['mean_td']:.3e} circ={s['circuits']:.3e} Nth={s['N_theta']:4d} "
                      f"saving vs best fixed={c/s['circuits']:.2f}x{'' if ok else ' (lower bound)'}")
        if verbose:
            print("   envelope:", ", ".join(f"{p} ({t:.2e}, {c:.1e})" for p, t, c in res[-1]["env"]))
    return res


if __name__ == "__main__":
    save(table(), "growth_savings.pkl")
