"""Memory-batched tangent evaluation agrees with the original full tensor path."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_lrqte import LowRankEngine, chain_edges, dissipative_tfim, layered_ansatz


def test_batched_engine_matches_full_derivative_tensor():
    n = 4
    m = dissipative_tfim(n, J=1.0, h=0.7, gamma=0.8)
    A = layered_ansatz(n, chain_edges(n), 2, single=("X", "Y"))
    rng = np.random.default_rng(12)
    theta = rng.normal(scale=0.2, size=A.num_parameters)
    basis = [15, 14, 13, 11]
    alpha = np.array([0.5, 0.3, 0.2, 0.0])
    e0 = LowRankEngine(m, A).evaluate(basis, alpha, theta, 0.2, residual=True, flux=True)
    eb = LowRankEngine(m, A, derivative_batch_size=2).evaluate(basis, alpha, theta, 0.2,
                                                                 residual=True, flux=True)
    assert np.allclose(e0.M, eb.M, atol=1e-12, rtol=1e-11)
    assert np.allclose(e0.V_theta, eb.V_theta, atol=1e-12, rtol=1e-11)
    assert np.allclose(e0.theta_dot, eb.theta_dot, atol=1e-8, rtol=1e-8)
    assert abs(e0.residual - eb.residual) < 1e-11
    assert np.allclose(e0.flux, eb.flux, atol=1e-12, rtol=1e-11)
