"""Fill the missing quench point at n = 10 (fixed R = 11..60, adaptive with the 6 threshold settings)."""
from multiprocessing import Pool
from exp_scaling import *  # noqa
from exp_scaling_extra import VARIANTS, append

if __name__ == "__main__":
    ensure_exact("quench", 10)
    jobs = [("quench", 10, "fixed", R) for R in (60, 45, 33, 22, 11)]
    jobs += [("quench", 10, "adaptive", p) for p in ADAPT + VARIANTS]
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            append(res)
            s = res["summary"]
            print(f"[{i+1}/{len(jobs)}] quench n=10 {res['kind']} {res['par']}: meanTD={s['mean_td']:.2e} "
                  f"circ={s['circuits']:.2e} Rmax={s['R_max']} Rmean={s['R_mean']:.1f} ({time.time()-t0:.0f}s)", flush=True)
