"""Weight-proportional and uniform measurement estimators for whole trajectories."""
from common import *
from adaptive_lrqte import pulse
from exp_shot_alloc import AllocEstimator, allocate

class TrajAlloc(AllocEstimator):
    def __init__(self, scheme, spm, reg=None):
        super().__init__()
        self.scheme, self.spm = scheme, spm
        self.shots = int(spm)                       # used only by the (uniform) jump-sampling hooks
        c = 1.0 / np.sqrt(spm) if reg is None else reg
        self.solver_kw = dict(ac=c, rc=c)
        self.total_shots = 0.0  # legacy field for the allocated McLachlan measurements
        self.screening_shots = 0

    def measure_jump(self, P, rows, exact, shots):
        # PrimitiveEstimator measures the real and imaginary parts for every entry.
        self.screening_shots += 2 * exact.size * shots
        return super().measure_jump(P, rows, exact, shots)

    def shot_counts(self):
        return dict(update_shots=int(self.total_shots), screening_shots=int(self.screening_shots),
                    shots_including_screening=int(self.total_shots) + int(self.screening_shots))

    def _herm(self, exact, W):                      # tolerate inactive members (alpha = 0)
        return super()._herm(exact, W)

    def evaluate(self, basis, alpha, theta, t, residual=False, flux=False):
        self.alpha_full = np.asarray(alpha, float)
        self._a = self.alpha_full[self.alpha_full > 0]
        if residual:
            self.mode, self.rec = "record", []
            PrimitiveEstimator_evaluate(self, basis, alpha, theta, t, residual, False)
        else:
            self.rec = fast_rec(self.eng, basis, self.alpha_full, self._a, theta, t)
        E = sum(len(w) for w in self.rec)
        alloc = allocate(self.rec, self.spm * E, self.scheme)
        self.total_shots += float(sum(a.sum() for a in alloc))
        self.mode, self.queue = "sample", alloc
        ev = PrimitiveEstimator_evaluate(self, basis, alpha, theta, t, residual, flux)
        assert not self.queue
        return ev


def fast_rec(eng, basis, alpha_full, a, theta, t):
    """Per-measurement weights in the exact call order of PrimitiveEstimator.evaluate (residual=False)."""
    model, Nn, Ra, R = eng.model, eng.ansatz.num_parameters, len(a), len(basis)
    terms = model.liouvillian_pauli_terms(t)
    ident = "I" * model.n
    paulis = sorted({p for _, p, _ in terms} | {q for _, _, q in terms})
    left = sorted({p for _, p, _ in terms if p != ident})
    rec = []
    iuR, dR = np.triu_indices(R, 1), np.arange(R)
    WA = np.add.outer(alpha_full, alpha_full)
    for P in paulis:
        if P != ident:
            rec += [WA[iuR], WA[iuR], WA[dR, dR]]
    iua, da = np.triu_indices(Ra, 1), np.arange(Ra)
    WT = np.outer(a, a)
    for k in range(Nn):
        rec += [WT[iua], WT[iua], WT[da, da]]
    nq = Nn * (Nn - 1) // 2
    for i in range(Ra):
        rec.append(np.full(nq, a[i] ** 2))
    WB = np.broadcast_to(WT, (Nn, Ra, Ra)).ravel()
    for P in left:
        rec += [WB.copy(), WB.copy()]
    return rec


from adaptive_lrqte.primitives import PrimitiveEstimator
PrimitiveEstimator_evaluate = PrimitiveEstimator.evaluate


def trajectory_counts(estimator):
    if estimator is None:
        return dict(total_shots=0, update_shots=0, screening_shots=0, shots_including_screening=0)
    return dict(total_shots=estimator.total_shots, **estimator.shot_counts())


