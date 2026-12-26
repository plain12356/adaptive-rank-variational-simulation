"""Hindsight-basis pulse runs at an intermediate fixed rank (~3/4 R_max) for each n, stored in hindsight.pkl."""
from multiprocessing import Pool
from exp_hindsight import *  # noqa

if __name__ == "__main__":
    out = load("hindsight.pkl")
    jobs = []
    for rk in out["ranks"]:
        R = (3 * rk["Rmax"]) // 4
        if R not in {f["R"] for f in out["fixed"] if f["n"] == rk["n"]}:
            jobs.append((rk["n"], R, rk["order"]))
    jobs.sort(key=lambda j: (4.0 ** j[0]) * j[1], reverse=True)
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for res in pool.imap_unordered(fixed_job, jobs):
            out["fixed"].append(res); save(out, "hindsight.pkl")
            s = res["summary"]
            print(f"hindsight fixed n={res['n']} R={res['R']}: meanTD={s['mean_td']:.3e} circ={s['circuits']:.3e} ({time.time()-t0:.0f}s)", flush=True)
