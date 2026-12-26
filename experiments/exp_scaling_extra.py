"""Additional fixed ranks and threshold settings for the scaling comparison (Figure 3).

phase 1: ten-qubit pulse with fixed R = 45, 60.
phase 2: robustness of the pulse saving: adaptive runs with perturbed thresholds at n = 4, 6, 8, 10
         (leak threshold 2e-3 / 5e-3 at kappa=0.3, kappa 0.2 / 0.5 at threshold 3e-3).
phase 3: the same threshold variants for the quench at n = 4, 6, 8 (exp_quench_n10.py covers n = 10).
Writes each run to scaling.pkl, which exp_scaling.py creates; 'par' holds the rank or thresholds.
"""
from multiprocessing import Pool

from exp_scaling import *  # noqa: F401,F403  (job, ensure_exact, est_cost, ...)

VARIANTS = [dict(leak_rel_thresh=2e-3, balance_kappa=0.3), dict(leak_rel_thresh=5e-3, balance_kappa=0.3),
            dict(leak_rel_thresh=3e-3, balance_kappa=0.2), dict(leak_rel_thresh=3e-3, balance_kappa=0.5)]


def append(res):
    d = load("scaling.pkl")
    d["results"].append(res)
    save(d, "scaling.pkl")


def run_phase(jobs, tag):
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            append(res)
            s = res["summary"]
            print(f"[{tag} {i+1}/{len(jobs)}] {res['scen']} n={res['n']} {res['kind']} {res['par']}: "
                  f"meanTD={s['mean_td']:.2e} maxTD={s['max_td']:.2e} circ={s['circuits']:.2e} "
                  f"Rmax={s['R_max']} Rmean={s['R_mean']:.1f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    for scen, n in (("pulse", 6), ("quench", 6)):
        ensure_exact(scen, n)
    run_phase([("pulse", 10, "fixed", 60), ("pulse", 10, "fixed", 45)], "phase1")
    jobs = [("pulse", n, "adaptive", v) for n in (10, 8, 6, 4) for v in VARIANTS]
    run_phase(jobs, "phase2")
    jobs = [("quench", n, "adaptive", v) for n in (8, 6, 4) for v in VARIANTS]
    run_phase(jobs, "phase3")
