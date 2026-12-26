"""Two identical pulses starting at Jt = 0 and 4, run to Jt = 12 (Table 1; n = 4, 6, 8, 10).

Adaptive runs use the default thresholds. The hindsight basis is ranked by the adaptive run.
"""
import sys
from multiprocessing import Pool

from common import *
from simulator import pulse
from simulator.exact import exact_dynamics, oracle_rank
from exp_hindsight_quench import rank_states

dt, T, START = 0.02, 12.0, 4.0
FIXED = {4: (5, 8, 11, 16), 6: (7, 10, 16, 22, 32), 8: (9, 16, 24, 37), 10: (11, 22, 33, 45)}
DEFAULT = dict(leak_rel_thresh=3e-3, balance_kappa=0.3)
one = pulse(0.75, 0.0, 2.0)


def field(t):
    return one(t) + one(t - START)


def every(n):
    """Steps between comparisons with the exact state."""
    return 10 if n >= 10 else 5


def reference_path(n):
    return os.path.join(DATA, f"exact_two_pulse_n{n}.npy")


def save_reference(n):
    """Exact reference integrated separately before and after the second pulse starts."""
    if os.path.exists(reference_path(n)):
        return
    m, g = dissipative_tfim(n, J=1.0, h=field, gamma=1.0), dt * every(n)
    k, last = round(START / g), round(T / g)
    first = exact_dynamics(m, basis_density(n, "1" * n), np.arange(k + 1) * g)
    second = exact_dynamics(m, first[-1], np.arange(k, last + 1) * g)
    np.save(reference_path(n), np.concatenate([first, second[1:]]))


class Reference:
    def __init__(self, n):
        self.r, self.g = np.load(reference_path(n), mmap_mode="r"), dt * every(n)

    def __call__(self, t):
        k = int(round(t / self.g))
        assert abs(k * self.g - t) < 1e-9
        r = np.array(self.r[k])
        return r / np.real(np.trace(r))


def job(args):
    n, kind, par, basis = args
    m = dissipative_tfim(n, J=1.0, h=field, gamma=1.0)
    ex, me = Reference(n), every(n)
    A = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
    a = np.zeros(len(basis)); a[0] = 1.0
    cfg = AdaptiveConfig(**par) if kind == "adaptive" else None
    r = run(m, A, basis, a, np.zeros(A.num_parameters), T, dt, adaptive=cfg, exact=ex, metrics_every=me,
            record_every=me, solver_kw=dict(ac=1e-6, rc=1e-6), always_diagnostics=False, record_weights=cfg is not None)
    out = dict(scen="two pulses", n=n, kind=kind, par=par, basis=list(basis), summary=summarize(r, dt * me), run=strip(r))
    if cfg is not None:
        out["order"], _ = rank_states(out["run"]["rec"], basis[0])
        out["oracle"] = [oracle_rank(ex(t), 1e-3) for t in r.rec["t"]]
    return out


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [4, 6, 8, 10]
    for n in ns:
        save_reference(n)
    ref = {n: (1 << n) - 1 for n in ns}
    with Pool(WORKERS) as pool:
        out = pool.map(job, [(n, "adaptive", DEFAULT, [ref[n]]) for n in reversed(ns)], chunksize=1)
        jobs = [(n, "fixed", R, hamming_ordered_basis(n, ref[n], R)) for n in ns for R in FIXED[n]]
        for r in list(out):
            top = r["summary"]["R_max"]
            jobs += [(r["n"], "hindsight", R, r["order"][:R]) for R in (top // 2, 3 * top // 4, top)]
        out += pool.map(job, sorted(jobs, key=lambda j: -(4 ** j[0]) * j[2]), chunksize=1)
    save(dict(results=out), "two_pulse.pkl")
