"""Reference-free scalability benchmark for adaptive-rank LRQTE.

This intentionally avoids an exact density-matrix trajectory.  It records only
quantities available inside the variational loop: rank, leakage, McLachlan
residual at adaptive checkpoints, the structural residual-rank bound, candidate
pool coverage, circuit count, conditioning, positivity projections, wall time,
and peak resident memory.

Examples
--------
  python exp_reference_free_scaling.py 12
  python exp_reference_free_scaling.py 12 14 --scenario pulse
  python exp_reference_free_scaling.py 12 --T 1.0 --output smoke_n12.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_lrqte import AdaptiveConfig, chain_edges, dissipative_tfim, layered_ansatz, pulse, run


def _peak_rss_mib() -> float:
    # Linux reports KiB; macOS reports bytes. The benchmark environment is Linux.
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(v / 1024.0)


def run_one(n: int, scenario: str, T: float, dt: float, layers: int,
            leak: float, kappa: float, record_dt: float, verbose: bool = True,
            derivative_batch_size: int | None = None):
    h = pulse(0.75, 0.0, 2.0) if scenario == "pulse" else 0.5
    model = dissipative_tfim(n, J=1.0, h=h, gamma=1.0)
    ansatz = layered_ansatz(n, chain_edges(n), layers, single=("X", "Y"))
    ref = (1 << n) - 1
    # Preserve the manuscript's physical checkpoint cadence (0.2 slow, 0.04 fast)
    # when dt is changed for a reference-free feasibility run.
    slow_steps = max(1, int(round(0.2 / dt)))
    fast_steps = max(1, int(round(0.04 / dt)))
    cfg = AdaptiveConfig(leak_rel_thresh=leak, balance_kappa=kappa,
                         check_every=slow_steps, check_every_fast=fast_steps)
    rec_every = max(1, int(round(record_dt / dt)))

    rss0 = _peak_rss_mib()
    t0 = time.perf_counter()
    res = run(model, ansatz, [ref], [1.0], np.zeros(ansatz.num_parameters),
              T, dt, adaptive=cfg, exact=None, solver_kw=dict(ac=1e-6, rc=1e-6),
              record_every=rec_every, metrics_every=rec_every,
              always_diagnostics=False, compute_certificate=False, verbose=verbose,
              derivative_batch_size=derivative_batch_size)
    wall = time.perf_counter() - t0
    rss1 = _peak_rss_mib()

    t = np.asarray(res.rec["t"], float)
    R = np.asarray(res.rec["R"], float)
    Ra = np.asarray(res.rec["Ra"], float)
    tau = np.asarray(res.rec["tau"], float)
    cond = np.asarray(res.rec["condM"], float)
    cond_eff = np.asarray(res.rec.get("condM_eff", []), float)
    retained = np.asarray(res.rec.get("metric_retained", []), float)
    circuits = np.asarray(res.rec["circuits"], float)

    checkpoints = [e for e in res.events if e.get("kind") == "checkpoint"]
    pools = [e for e in res.events if e.get("kind") == "pool"]
    adds = [e for e in res.events if e.get("kind") == "add"]
    removes = [e for e in res.events if e.get("kind") == "remove"]
    pos = [e for e in res.events if e.get("kind") == "positivity_projection"]
    stage = [e for e in res.events if e.get("kind") == "rk_stage_projection"]

    def fnum(x):
        return None if not np.isfinite(x) else float(x)

    cD = np.asarray([e["D2"] for e in checkpoints], float) if checkpoints else np.array([])
    cleak = np.asarray([e["leak"] / max(e["tau"], 1e-300) for e in checkpoints], float) if checkpoints else np.array([])
    csurr = np.asarray([e["r1_surrogate"] for e in checkpoints], float) if checkpoints else np.array([])
    covers = np.asarray([e["cover"] for e in pools], float) if pools else np.array([])
    psz = np.asarray([e["size"] for e in pools], int) if pools else np.array([], int)

    summary = {
        "n": n, "scenario": scenario, "T": T, "dt": dt, "layers": layers,
        "derivative_batch_size": derivative_batch_size,
        "check_every_steps": slow_steps, "check_every_fast_steps": fast_steps,
        "check_every_time": slow_steps * dt, "check_every_fast_time": fast_steps * dt,
        "N_theta": ansatz.num_parameters,
        "R_max": int(np.max(R)), "Ra_max": int(np.max(Ra)),
        "R_mean": float(np.trapezoid(R, t) / (t[-1] - t[0])) if len(t) > 1 else float(R[0]),
        "Ra_mean": float(np.trapezoid(Ra, t) / (t[-1] - t[0])) if len(t) > 1 else float(Ra[0]),
        "final_tau": float(tau[-1]), "circuits": int(circuits[-1]),
        "wall_s": wall, "peak_rss_mib": rss1, "peak_rss_increment_mib": max(0.0, rss1-rss0),
        "n_checkpoints": len(checkpoints), "n_add": len(adds), "n_remove": len(removes),
        "pool_size_max": int(np.max(psz)) if len(psz) else 0,
        "pool_cover_min": fnum(np.min(covers)) if len(covers) else None,
        "pool_cover_median": fnum(np.median(covers)) if len(covers) else None,
        "leak_rel_max": fnum(np.max(cleak)) if len(cleak) else None,
        "D_max": fnum(np.sqrt(max(0.0, np.nanmax(cD)))) if len(cD) else None,
        "r1_surrogate_max": fnum(np.nanmax(csurr)) if len(csurr) else None,
        "condM_max_recorded": fnum(np.nanmax(cond)) if len(cond) else None,
        "condM_eff_max_recorded": fnum(np.nanmax(cond_eff)) if len(cond_eff) else None,
        "metric_retained_min": int(np.nanmin(retained)) if len(retained) else None,
        "positivity_clip_mass": float(sum(e["weight"] for e in pos)),
        "rk_stage_clip_mass": float(sum(e["weight"] for e in stage)),
    }
    timeseries = {
        "t": t.tolist(), "R": R.astype(int).tolist(), "Ra": Ra.astype(int).tolist(),
        "tau": tau.tolist(), "circuits": circuits.astype(int).tolist(), "condM": cond.tolist(),
        "condM_eff": cond_eff.tolist() if len(cond_eff) else [],
        "metric_retained": retained.astype(int).tolist() if len(retained) else [],
    }
    final_state = {"basis": [int(x) for x in res.basis],
                   "alpha": np.asarray(res.alpha, float).tolist(),
                   "theta": np.asarray(res.theta, float).tolist()}
    structural_events = [e for e in res.events if e.get("kind") in
                         {"add", "remove", "positivity_projection", "rk_stage_projection", "stats"}]
    return summary, checkpoints, pools, timeseries, final_state, structural_events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="+", type=int)
    ap.add_argument("--scenario", choices=("pulse", "quench"), default="pulse")
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--leak", type=float, default=3e-3)
    ap.add_argument("--kappa", type=float, default=0.3)
    ap.add_argument("--record-dt", type=float, default=0.1)
    ap.add_argument("--derivative-batch-size", type=int, default=None,
                    help="cap tangent memory by processing this many active components at a time")
    ap.add_argument("--output", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    T = args.T if args.T is not None else (8.0 if args.scenario == "pulse" else 5.0)

    allout = []
    for n in args.n:
        print(f"REFERENCE_FREE start n={n} scenario={args.scenario} T={T} dt={args.dt}", flush=True)
        summary, checkpoints, pools, ts, final_state, structural_events = run_one(
            n, args.scenario, T, args.dt, args.layers, args.leak, args.kappa, args.record_dt,
            verbose=not args.quiet, derivative_batch_size=args.derivative_batch_size)
        allout.append(dict(summary=summary, checkpoints=checkpoints, pools=pools, timeseries=ts,
                           final_state=final_state, structural_events=structural_events))
        print("REFERENCE_FREE summary " + json.dumps(summary, sort_keys=True), flush=True)
        out = args.output or os.path.join(os.path.dirname(__file__), "..", "data",
                                          f"reference_free_{args.scenario}_n{'_'.join(map(str,args.n))}.json")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"runs": allout}, indent=2))
        print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
