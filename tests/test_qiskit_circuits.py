"""Qiskit Hadamard-test circuits reproduce the primitive amplitudes used by the estimator."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
qiskit = pytest.importorskip("qiskit")
from adaptive_lrqte import chain_edges, layered_ansatz
from adaptive_lrqte.paulis import pauli_apply
from adaptive_lrqte.qiskit_circuits import HadamardTests, ancilla_expectation_exact


def _amp(ht, fn, *args):
    re = ancilla_expectation_exact(fn(*args, part="re", measure=False))
    im = ancilla_expectation_exact(fn(*args, part="im", measure=False))
    return re + 1j * im


def test_all_primitive_families():
    rng = np.random.default_rng(3)
    n = 3
    A = layered_ansatz(n, chain_edges(n), 1, single=("X", "Y"))
    A.append("XYI"); A.append("IZX")          # generic two-qubit Pauli rotations
    th = rng.normal(size=A.num_parameters)
    ht = HadamardTests(A)
    basis = [7, 5, 2]
    Psi, dPsi = A.states_and_derivatives(th, basis)
    N = A.num_parameters
    for k in [0, 3, N - 1]:
        for ia, a in enumerate(basis):
            for ib, b in enumerate(basis):
                T_ref = 2j * (Psi[:, ia].conj() @ dPsi[:, k, ib])
                assert abs(_amp(ht, ht.T, th, k, a, b) - T_ref) < 1e-10
    for k, j in [(0, 2), (1, N - 1)]:
        for ia, a in enumerate(basis):
            Q_ref = 4.0 * (dPsi[:, k, ia].conj() @ dPsi[:, j, ia])
            assert abs(_amp(ht, ht.Q, th, k, j, a) - Q_ref) < 1e-10
    for P in ["XIZ", "YYI", "IIZ"]:
        PPsi = pauli_apply(P, Psi)
        for ia, a in enumerate(basis):
            for iq, q in enumerate(basis):
                assert abs(_amp(ht, ht.Amp, th, P, a, q) - Psi[:, ia].conj() @ PPsi[:, iq]) < 1e-10
                for k in [1, N - 2]:
                    B_ref = -2j * (dPsi[:, k, ia].conj() @ PPsi[:, iq])
                    assert abs(_amp(ht, ht.B, th, P, k, a, q) - B_ref) < 1e-10
