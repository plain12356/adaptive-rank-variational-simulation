"""Hadamard-test circuits for every overlap family (Results, Numerical validation).

Builds the Qiskit Hadamard-test circuit for each overlap family used in the McLachlan equations,
<psi_a|d_k psi_b>, Re<d_k psi_a|d_j psi_a>, <psi_x|P|psi_q> and <d_k psi_a|P|psi_q>, takes the ancilla
expectation values from noiseless statevector simulation and compares them with the directly computed
overlaps. Requires:  python -m pip install "qiskit>=1.0"
"""
from common import *
from adaptive_lrqte.paulis import pauli_apply
from adaptive_lrqte.qiskit_circuits import HadamardTests, ancilla_expectation_exact


def amplitude(fn, *args):
    re = ancilla_expectation_exact(fn(*args, part="re", measure=False))
    im = ancilla_expectation_exact(fn(*args, part="im", measure=False))
    return re + 1j * im


rows = []
rng = np.random.default_rng(3)
for n in (2, 3, 4):
    A = layered_ansatz(n, chain_edges(n), 1, single=("X", "Y"))
    A.append("XY" + "I" * (n - 2))                          # generic two-qubit Pauli rotations
    A.append("I" * (n - 2) + "ZX")
    th = rng.normal(size=A.num_parameters)
    ht = HadamardTests(A)
    basis = [int(b) for b in rng.choice(1 << n, size=3, replace=False)]
    Psi, dPsi = A.states_and_derivatives(th, basis)
    N = A.num_parameters
    for k in (0, N // 2, N - 1):
        for ia, a in enumerate(basis):
            for ib, b in enumerate(basis):
                ref = 2j * (Psi[:, ia].conj() @ dPsi[:, k, ib])
                rows.append(("<psi_a|d_k psi_b>", abs(amplitude(ht.T, th, k, a, b) - ref)))
    for k, j in ((0, 2), (1, N - 1)):
        for ia, a in enumerate(basis):
            ref = 4.0 * (dPsi[:, k, ia].conj() @ dPsi[:, j, ia])
            rows.append(("<d_k psi_a|d_j psi_a>", abs(amplitude(ht.Q, th, k, j, a) - ref)))
    paulis = ["".join(rng.choice(list("IXYZ"), size=n)) for _ in range(3)]
    for P in paulis:
        PPsi = pauli_apply(P, Psi)
        for ia, a in enumerate(basis):
            for iq, q in enumerate(basis):
                ref = Psi[:, ia].conj() @ PPsi[:, iq]
                rows.append(("<psi_x|P|psi_q>", abs(amplitude(ht.Amp, th, P, a, q) - ref)))
                for k in (1, N - 2):
                    ref = -2j * (dPsi[:, k, ia].conj() @ PPsi[:, iq])
                    rows.append(("<d_k psi_a|P|psi_q>", abs(amplitude(ht.B, th, P, k, a, q) - ref)))

summary = {}
for family, err in rows:
    s = summary.setdefault(family, dict(circuits=0, max_abs_deviation=0.0))
    s["circuits"] += 2
    s["max_abs_deviation"] = max(s["max_abs_deviation"], float(err))
for family, s in summary.items():
    print(f"{family:24s} {s['circuits']:4d} circuits, max |difference| = {s['max_abs_deviation']:.2e}")
save(summary, "hadamard_tests.pkl")
