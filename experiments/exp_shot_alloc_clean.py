import sys; sys.argv=['x','6']; sys.path.insert(0,'.')
exec(open('exp_shot_alloc_traj.py').read().split('if __name__')[0])
from multiprocessing import Pool
def job2(args):
    scheme, spm, seed, reg = args
    m = dissipative_tfim(n, J=1.0, h=pulse(0.75, 0.0, 2.0), gamma=1.0)
    A = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
    ex = ExactCache(m, basis_density(n, "1" * n), T, dt * me)
    cfg = AdaptiveConfig(leak_rel_thresh=3e-3, balance_kappa=0.3)      # noise-free thresholds for all
    est = None if scheme=='exact' else TrajAlloc(scheme, spm, reg)
    t0=time.time()
    r = run(m, A, [(1<<n)-1], [1.0], np.zeros(A.num_parameters), T, dt, adaptive=cfg, exact=ex, metrics_every=me,
            record_every=me, shot_estimator=est, always_diagnostics=False, seed=seed, solver_kw=dict(ac=reg, rc=reg))
    return dict(scheme=scheme, spm=spm, seed=seed, reg=reg, **trajectory_counts(est),
                summary=summarize(r, dt*me), run=strip(r), wall=time.time()-t0)
REG=1e-3
jobs=[('exact',0,0,REG)]+[(s,spm,sd,REG) for spm in (1e4,1e5,1e6) for sd in (0,1) for s in ('uniform','weighted')]
out=[]
with Pool(2) as p:
    for res in p.imap_unordered(job2,jobs):
        out.append(res); s=res['summary']
        print(f"{res['scheme']:8s} spm={res['spm']:.0e} seed={res['seed']}: meanTD={s['mean_td']:.3e} maxTD={s['max_td']:.3e} Rmax={s['R_max']} shots={res['total_shots']:.2e} ({res['wall']:.0f}s)",flush=True)
        save(dict(results=out),'shot_alloc_clean_n6.pkl')
