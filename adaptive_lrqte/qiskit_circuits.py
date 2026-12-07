"""Qiskit Hadamard-test circuits for the primitive amplitudes of ``primitives.py``.

Two-branch Hadamard test: ancilla in |+>, operations of branch 0 controlled on ancilla = 0, of branch 1
controlled on ancilla = 1, final measurement of X (real part) or Y (imaginary part) of the ancilla:
<X> = Re<b0|b1>,  <Y> = Im<b0|b1>.  Uncontrolled gates act on both branches.

Qubit mapping: our qubit j -> Qiskit qubit j (system), ancilla = qubit n.  Qiskit Pauli labels are
little-endian, so our label is reversed when a Qiskit ``Pauli`` is needed.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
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


def estimate_with_aer(circuits: List[QuantumCircuit], shots: int, noise_model=None, seed: int = 0) -> np.ndarray:
    """<Z_anc> for each circuit from shots on AerSimulator (optionally with a noise model)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    sim = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    tc = transpile(circuits, sim, optimization_level=1)
    res = sim.run(tc, shots=shots).result()
    out = []
    for i in range(len(circuits)):
        cnt = res.get_counts(i)
        p0 = cnt.get("0", 0) / shots
        out.append(2 * p0 - 1)
    return np.array(out)


# ----------------------------------------------------------------------
# Estimator that measures every primitive with real Hadamard-test circuits on Aer
# ----------------------------------------------------------------------
from .primitives import PrimitiveEstimator  # noqa: E402


class QiskitEstimator(PrimitiveEstimator):
    """Same assembly as PrimitiveEstimator, but each amplitude is a Hadamard-test circuit run on
    AerSimulator with ``shots`` shots and an optional ``noise_model`` (gate + readout errors)."""

    def __init__(self, shots: int = 4096, noise_model=None, **kw):
        super().__init__(shots=shots, unbiased_flux=False, **kw)
        self.noise_model = noise_model
        self.n_circuits = 0
        self._seed = 0

    def _run(self, circs):
        self.n_circuits += len(circs)
        self._seed += 1
        return estimate_with_aer(circs, self.shots, self.noise_model, seed=self._seed) if circs else np.array([])

    def _ht(self):
        return HadamardTests(self.eng.ansatz)

    def measure_A(self, P, states, exact):
        ht, th = self._ht(), self._ctx["theta"]
        R = len(states)
        idx, circs = [], []
        for i in range(R):
            for j in range(i, R):
                circs.append(ht.Amp(th, P, states[i], states[j], "re")); idx.append((i, j, "re"))
                if i != j:
                    circs.append(ht.Amp(th, P, states[i], states[j], "im")); idx.append((i, j, "im"))
        vals = self._run(circs)
        out = np.zeros((R, R), dtype=complex)
        for (i, j, part), v in zip(idx, vals):
            out[i, j] += v if part == "re" else 1j * v
        iu = np.tril_indices(R, -1)
        out[iu] = np.conj(out.T[iu])
        return out

    def measure_T(self, exact):
        ht, th, st = self._ht(), self._ctx["theta"], self._ctx["act_basis"]
        N, Ra, _ = exact.shape
        idx, circs = [], []
        for k in range(N):
            for i in range(Ra):
                for j in range(i, Ra):
                    circs.append(ht.T(th, k, st[i], st[j], "re")); idx.append((k, i, j, "re"))
                    if i != j:
                        circs.append(ht.T(th, k, st[i], st[j], "im")); idx.append((k, i, j, "im"))
        vals = self._run(circs)
        out = np.zeros_like(exact)
        for (k, i, j, part), v in zip(idx, vals):
            out[k, i, j] += v if part == "re" else 1j * v
        iu = np.tril_indices(Ra, -1)
        for k in range(N):
            out[k][iu] = np.conj(out[k].T[iu])
        return out

    def measure_Q(self, exact):
        ht, th, st = self._ht(), self._ctx["theta"], self._ctx["act_basis"]
        N, _, Ra = exact.shape
        idx, circs = [], []
        for a in range(Ra):
            for k in range(N):
                for j in range(k + 1, N):
                    circs.append(ht.Q(th, k, j, st[a], "re")); idx.append((k, j, a))
        vals = self._run(circs)
        out = np.zeros_like(exact)
        for (k, j, a), v in zip(idx, vals):
            out[k, j, a] = out[j, k, a] = v
        for a in range(Ra):
            out[np.arange(N), np.arange(N), a] = 1.0
        return out

    def measure_B(self, P, exact):
        ht, th, st = self._ht(), self._ctx["theta"], self._ctx["act_basis"]
        N, Ra, _ = exact.shape
        idx, circs = [], []
        for k in range(N):
            for a in range(Ra):
                for q in range(Ra):
                    for part in ("re", "im"):
                        circs.append(ht.B(th, P, k, st[a], st[q], part)); idx.append((k, a, q, part))
        vals = self._run(circs)
        out = np.zeros_like(exact)
        for (k, a, q, part), v in zip(idx, vals):
            out[k, a, q] += v if part == "re" else 1j * v
        return out

    def measure_jump(self, P, rows, exact, shots):
        ht, th, st = self._ht(), self._ctx["theta"], self._ctx["act_basis"]
        idx, circs = [], []
        for ic, c in enumerate(rows):
            for a in range(len(st)):
                for part in ("re", "im"):
                    circs.append(ht.Amp(th, P, int(c), st[a], part)); idx.append((ic, a, part))
        vals = self._run(circs)
        out = np.zeros_like(exact)
        for (ic, a, part), v in zip(idx, vals):
            out[ic, a] += v if part == "re" else 1j * v
        return out


def simple_noise_model(p1: float = 1e-3, p2: float = 1e-2, readout: float = 1e-2):
    """Depolarising gate errors (1q: p1, 2q: p2) and symmetric readout error."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x", "rz", "rx", "ry", "h", "s", "sdg", "u", "u1", "u2", "u3", "p"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx", "cz", "cy", "rzz", "ecr", "swap", "rxx", "ryy"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
    return nm
