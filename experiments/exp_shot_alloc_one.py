"""Run single (scheme, spm, seed) shot-allocation trajectories; usage: n scheme spm seed [scheme spm seed ...]."""
import sys
args = sys.argv[1:]
n = args[0]
sys.argv = ['x', n]
exec(open('exp_shot_alloc_v2.py').read().split('JOBS=')[0])
from common import save
jobs = [(args[i], float(args[i + 1]), int(args[i + 2]), REG) for i in range(1, len(args), 3)]
for jb in jobs:
    res = job2(jb)
    s = res['summary']
    print(f"{res['scheme']:8s} spm={res['spm']:.0e} seed={res['seed']}: meanTD={s['mean_td']:.3e} Rmax={s['R_max']} shots={res['total_shots']:.2e} ({res['wall']:.0f}s)", flush=True)
    save(dict(results=[res]), f"shot_alloc_v2_n{n}_{jb[0]}_{int(jb[1])}_{jb[2]}.pkl")
