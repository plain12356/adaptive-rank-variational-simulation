import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_lrqte import LowRankEngine, chain_edges, dissipative_tfim, layered_ansatz
from adaptive_lrqte.primitives import PrimitiveEstimator


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    n = 3
    m = dissipative_tfim(n, J=1.0, h=0.6, gamma=0.8, gamma_deph=0.2)
    A = layered_ansatz(n, chain_edges(n), 2, single=("X", "Y"))
    th = rng.normal(size=A.num_parameters)
    basis = [7, 6, 5, 3]
    al = np.array([0.6, 0.25, 0.15, 0.0])
    return m, A, th, basis, al


def test_noise_free_primitives_reproduce_engine():
    m, A, th, basis, al = _setup()
    eng = LowRankEngine(m, A)
    est = PrimitiveEstimator(shots=None)
    est.bind(eng, np.random.default_rng(0))
    e1 = eng.evaluate(basis, al, th, 0.0, residual=True, flux=True)
    e2 = est.evaluate(basis, al, th, 0.0, residual=True, flux=True)
    assert np.allclose(e1.M, e2.M, atol=1e-12)
    assert np.allclose(e1.V_theta, e2.V_theta, atol=1e-12)
    assert np.allclose(e1.V_alpha, e2.V_alpha, atol=1e-12)
    assert abs(e1.trL2 - e2.trL2) < 1e-10
    assert np.allclose(e1.flux, e2.flux, atol=1e-12)
    inf1 = eng.inflow_members(basis, al, th, e1.extras["Psi_act"], e1.extras["a_act"], e1.extras["cache"])
    inf2 = est.inflow_members(basis, al, th, e2.extras["Psi_act"], e2.extras["a_act"], e2.extras["cache"])
    assert np.allclose(inf1, inf2, atol=1e-12)


def test_shot_noise_is_unbiased_and_scales():
    m, A, th, basis, al = _setup(1)
    eng = LowRankEngine(m, A)
    e1 = eng.evaluate(basis, al, th, 0.0, flux=True)
    errs = {}
    for shots in [1000, 16000]:
        est = PrimitiveEstimator(shots=shots)
        est.bind(eng, np.random.default_rng(shots))
        Ms, Vs, Fs = [], [], []
        for _ in range(40):
            e = est.evaluate(basis, al, th, 0.0, flux=True)
            Ms.append(e.M); Vs.append(e.V_alpha); Fs.append(e.flux)
        errs[shots] = np.std(np.array(Vs), axis=0).max()
        # unbiased flux estimator
        assert np.abs(np.mean(Fs, axis=0) - e1.flux).max() < 6 * np.std(Fs, axis=0).max() / np.sqrt(40) + 1e-12
        assert np.abs(np.mean(Ms, axis=0) - e1.M).max() < 6 * np.std(Ms, axis=0).max() / np.sqrt(40) + 1e-12
    assert 2.5 < errs[1000] / errs[16000] < 6.5     # ~ sqrt(16) = 4
