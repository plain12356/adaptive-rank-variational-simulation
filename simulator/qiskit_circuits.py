"""Qiskit Hadamard-test circuits for the primitive amplitudes of ``primitives.py``.

Two-branch Hadamard test: ancilla in |+>, operations of branch 0 controlled on ancilla = 0, of branch 1
controlled on ancilla = 1, final measurement of X (real part) or Y (imaginary part) of the ancilla:
<X> = Re<b0|b1>,  <Y> = Im<b0|b1>.  Uncontrolled gates act on both branches.

Qubit mapping: our qubit j -> Qiskit qubit j (system), ancilla = qubit n.  Qiskit Pauli labels are
little-endian, so our label is reversed when a Qiskit ``Pauli`` is needed.
"""
from __future__ import annotations

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

from .ansatz import PauliGateAnsatz


def _rotation(qc: QuantumCircuit, label: str, theta: float, qubits):
    """exp(-i theta P / 2) on the system qubits."""
    nz = [(j, c) for j, c in enumerate(label) if c != "I"]
    if len(nz) == 1:
        j, c = nz[0]
        getattr(qc, {"X": "rx", "Y": "ry", "Z": "rz"}[c])(theta, qubits[j])
        return
    if len(nz) == 2 and all(c == "Z" for _, c in nz):
        qc.rzz(theta, qubits[nz[0][0]], qubits[nz[1][0]])
        return
    if len(nz) == 2 and all(c == "X" for _, c in nz):
        qc.rxx(theta, qubits[nz[0][0]], qubits[nz[1][0]])
        return
    if len(nz) == 2 and all(c == "Y" for _, c in nz):
        qc.ryy(theta, qubits[nz[0][0]], qubits[nz[1][0]])
        return
    sub = "".join(c for _, c in nz)[::-1]
    gate = PauliEvolutionGate(SparsePauliOp(sub), time=theta / 2)
    qc.append(gate, [qubits[j] for j, _ in nz])


def _controlled_pauli(qc: QuantumCircuit, label: str, anc, qubits, on: int):
    if all(c == "I" for c in label):
        return
    if on == 0:
        qc.x(anc)
    for j, c in enumerate(label):
        if c == "X":
            qc.cx(anc, qubits[j])
        elif c == "Y":
            qc.cy(anc, qubits[j])
        elif c == "Z":
            qc.cz(anc, qubits[j])
    if on == 0:
        qc.x(anc)


def _xor_label(n: int, a: int, b: int) -> str:
    d = a ^ b
    return "".join("X" if (d >> (n - 1 - j)) & 1 else "I" for j in range(n))


def _prep(qc, n, x: int, qubits):
    for j in range(n):
        if (x >> (n - 1 - j)) & 1:
            qc.x(qubits[j])


class HadamardTests:
    """Factory of Hadamard-test circuits for a given ansatz and parameter vector."""

    def __init__(self, ansatz: PauliGateAnsatz):
        self.A = ansatz
        self.n = ansatz.n

    def _new(self):
        q = QuantumRegister(self.n, "q")
        a = QuantumRegister(1, "anc")
        c = ClassicalRegister(1, "c")
        qc = QuantumCircuit(q, a, c)
        qc.h(a[0])
        return qc, q, a[0]

    def _finish(self, qc, anc, part: str, measure: bool):
        if part == "im":
            qc.sdg(anc)
        qc.h(anc)
        if measure:
            qc.measure(anc, qc.clbits[0])
        return qc

    def _gates(self, qc, q, theta, start, stop):
        for k in range(start, stop):
            _rotation(qc, self.A.gates[k], theta[k], q)

    # T[k,a,b] = <x_a|U_{k:1}^dag P_k U_{k:1}|x_b>    (gates 0..k inclusive = U_{k:1})
    def T(self, theta, k, a, b, part="re", measure=True):
        qc, q, anc = self._new()
        _prep(qc, self.n, b, q)
        _controlled_pauli(qc, _xor_label(self.n, a, b), anc, q, on=0)
        self._gates(qc, q, theta, 0, k + 1)
        _controlled_pauli(qc, self.A.gates[k], anc, q, on=1)
        return self._finish(qc, anc, part, measure)

    # Q[k,j,a] = <x_a|U_{k:1}^dag P_k U_{j:k+1}^dag P_j U_{j:1}|x_a>,  k < j
    def Q(self, theta, k, j, a, part="re", measure=True):
        qc, q, anc = self._new()
        _prep(qc, self.n, a, q)
        self._gates(qc, q, theta, 0, k + 1)
        _controlled_pauli(qc, self.A.gates[k], anc, q, on=0)
        self._gates(qc, q, theta, k + 1, j + 1)
        _controlled_pauli(qc, self.A.gates[j], anc, q, on=1)
        return self._finish(qc, anc, part, measure)

    # A^P[x,q] = <x_x|U^dag P U|x_q>
    def Amp(self, theta, P, x, qidx, part="re", measure=True):
        qc, q, anc = self._new()
        _prep(qc, self.n, qidx, q)
        _controlled_pauli(qc, _xor_label(self.n, x, qidx), anc, q, on=0)
        self._gates(qc, q, theta, 0, self.A.num_parameters)
        _controlled_pauli(qc, P, anc, q, on=1)
        return self._finish(qc, anc, part, measure)

    # B^P[k,a,q] = <x_a|U_{k:1}^dag P_k U_{N:k+1}^dag P U|x_q>
    def B(self, theta, P, k, a, qidx, part="re", measure=True):
        qc, q, anc = self._new()
        _prep(qc, self.n, qidx, q)
        _controlled_pauli(qc, _xor_label(self.n, a, qidx), anc, q, on=0)
        self._gates(qc, q, theta, 0, k + 1)
        _controlled_pauli(qc, self.A.gates[k], anc, q, on=0)
        self._gates(qc, q, theta, k + 1, self.A.num_parameters)
        _controlled_pauli(qc, P, anc, q, on=1)
        return self._finish(qc, anc, part, measure)


def ancilla_expectation_exact(qc: QuantumCircuit) -> float:
    """<Z_anc> of a circuit without measurement, by exact statevector simulation."""
    from qiskit.quantum_info import Statevector
    sv = Statevector.from_instruction(qc.remove_final_measurements(inplace=False))
    anc = qc.num_qubits - 1
    p = sv.probabilities([anc])
    return float(p[0] - p[1])
