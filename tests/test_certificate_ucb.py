import math
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from adaptive_lrqte.certificate import (per_checkpoint_delta, residual_ucb,
                                        structural_residual_rank_bound, trace_residual_ucb)


def test_residual_ucb_formula():
    w = [1.0, -2.0, 0.5]
    N = [100, 400, 25]
    delta = 0.01
    rad, D = residual_ucb(0.04, w, N, delta)
    expect = math.sqrt(2 * math.log(2/delta) * sum(x*x/n for x, n in zip(w, N)))
    assert abs(rad - expect) < 1e-14
    assert abs(D*D - (0.04 + expect)) < 1e-14


def test_trace_ucb_and_rank_bound():
    nu = structural_residual_rank_bound(n=6, R=10, Ra=7, K=6)
    assert nu == min(64, 10 + 8*7)
    rad, D, tr = trace_residual_ucb(0.0, [1.0], [100], 0.05, nu)
    assert abs(tr - math.sqrt(nu)*D) < 1e-14
    assert rad > 0


def test_simultaneous_delta_allocation():
    assert abs(per_checkpoint_delta(0.01, 20) - 0.0005) < 1e-15


def test_paired_shot_expansion_at_applied_velocities():
    import numpy as np
    from adaptive_lrqte import chain_edges, layered_ansatz, dissipative_tfim
    from adaptive_lrqte.residual_sampling import applied_residual_dyads, sample_applied_residual
    from bruteforce import fd_drho, lindblad_dense, rho_of
    rng = np.random.default_rng(43)
    model = dissipative_tfim(2, gamma=0.4, dissipator="thermal", nth=0.2)
    circuit = layered_ansatz(2, chain_edges(2), 1, single=("X", "Y"))
    basis, alpha, adot = [0, 2, 1], np.array([0.65, 0.28, 0.]), np.array([-.1, .04, .03])
    theta = rng.normal(size=circuit.num_parameters)
    tdot = rng.normal(size=theta.size)
    d = applied_residual_dyads(model, circuit, basis, alpha, theta, 0, adot, tdot)
    psi = circuit.states(theta, basis)
    expected = ((psi * adot) @ psi.conj().T
                + np.einsum('k,kij->ij', tdot, fd_drho(circuit, basis, alpha, theta))
                - lindblad_dense(model, rho_of(circuit, basis, alpha, theta)))
    expanded = (d.states[d.left].T * d.coefficients) @ d.states[d.right].conj()
    np.testing.assert_allclose(expanded, expected, atol=1e-8)
    estimate, radius, upper = sample_applied_residual(d, 100000, .01, rng)
    true = np.linalg.norm(expected, 'fro')
    assert abs(estimate - true**2) < radius and upper >= true


def test_paired_shots_handle_phase_and_zero_mass():
    import numpy as np
    from adaptive_lrqte.residual_sampling import ResidualDyads, sample_applied_residual
    rng = np.random.default_rng(21)
    # Both overlaps have nonzero imaginary parts and coefficients have distinct phases.
    states = np.array([[1, 0], [.5j, np.sqrt(.75)], [.5, np.sqrt(.75)*1j]])
    d = ResidualDyads(states, np.array([1j, 1.]), np.array([0, 1]), np.array([1, 2]))
    mat = (states[d.left].T * d.coefficients) @ states[d.right].conj()
    estimate, _, _ = sample_applied_residual(d, 200000, .05, rng)
    assert abs(estimate - np.linalg.norm(mat, 'fro')**2) < .04
    empty = ResidualDyads(states, np.array([], complex), np.array([], int), np.array([], int))
    assert sample_applied_residual(empty, 1, .05, rng) == (0., 0., 0.)


def test_expansion_preserves_small_hamiltonian_and_jump_terms():
    import numpy as np
    from adaptive_lrqte import OpenSystem, PauliGateAnsatz, PauliSum
    from adaptive_lrqte.residual_sampling import applied_residual_dyads
    from bruteforce import lindblad_dense
    small = PauliSum.single(1, 0, "X", 5e-15)
    jump = PauliSum.sigma_minus(1, 0) * 1e-7
    model = OpenSystem(1, [(small, 1.)], [(jump, 1.)])
    d = applied_residual_dyads(model, PauliGateAnsatz(1), [0], [1.], [], 0., [0.], [])
    expanded = (d.states[d.left].T * d.coefficients) @ d.states[d.right].conj()
    np.testing.assert_allclose(expanded, -lindblad_dense(model, np.diag([1., 0.])), atol=1e-28)


def test_separate_screening_shot_ledger():
    from pathlib import Path
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp_shot_alloc_traj import TrajAlloc, trajectory_counts
    estimator = TrajAlloc("uniform", 10)
    estimator.measure_jump("X", [0, 1], np.zeros((2, 3)), 5)
    assert trajectory_counts(estimator) == dict(total_shots=0, update_shots=0, screening_shots=60,
                                                 shots_including_screening=60)
