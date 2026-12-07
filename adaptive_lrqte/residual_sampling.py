"""Paired-shot reference estimator for the local applied Lindblad residual.

One draw uses two independent binary overlap measurements. Statevectors here
emulate ideal circuit outcomes. The estimator never uses an exact trajectory.
"""
from dataclasses import dataclass
from operator import index

import numpy as np

from .certificate import residual_ucb
from .paulis import pauli_apply


@dataclass
class ResidualDyads:
    """r = sum_j coefficients[j] |states[left[j]]><states[right[j]]|."""
    states: np.ndarray
    coefficients: np.ndarray
    left: np.ndarray
    right: np.ndarray


def applied_residual_dyads(model, ansatz, basis, alpha, theta, t, alpha_dot, theta_dot):
    """Expand the supplied velocities and Pauli-form generator into unit-norm dyads."""
    alpha, theta, alpha_dot, theta_dot = map(np.asarray, (alpha, theta, alpha_dot, theta_dot))
    if (alpha.shape != (len(basis),) or alpha_dot.shape != alpha.shape or
            theta.shape != (ansatz.num_parameters,) or theta_dot.shape != theta.shape):
        raise ValueError("parameter and velocity shapes must match the support and the circuit")
    if not all(np.all(np.isfinite(a)) and np.isrealobj(a) for a in (alpha, theta, alpha_dot, theta_dot)):
        raise ValueError("parameters and velocities must be finite and real")
    psi, derivatives = ansatz.states_and_derivatives(theta, basis)
    states, coefficients = [], {}

    def add_state(vector):
        states.append(vector)
        return len(states) - 1

    def add_term(left, right, value):
        key = (left, right)
        coefficients[key] = coefficients.get(key, 0j) + value

    terms = model.liouvillian_pauli_terms(t, tol=0.0)
    for a, weight in enumerate(alpha):
        base = add_state(psi[:, a])
        add_term(base, base, alpha_dot[a])
        if weight == 0:
            continue
        for k in np.flatnonzero(theta_dot):
            inserted = add_state(2j * derivatives[:, k, a])
            scale = -0.5j * weight * theta_dot[k]
            add_term(inserted, base, scale)
            add_term(base, inserted, scale.conjugate())
        paulis = {"I" * model.n: base}
        for coefficient, left, right in terms:
            for label in (left, right):
                if label not in paulis:
                    paulis[label] = add_state(pauli_apply(label, psi[:, a]))
            add_term(paulis[left], paulis[right], -weight * coefficient)

    keys = [key for key, value in coefficients.items() if value != 0]
    return ResidualDyads(np.asarray(states), np.array([coefficients[key] for key in keys], complex),
                         np.array([key[0] for key in keys], int), np.array([key[1] for key in keys], int))


def sample_applied_residual(dyads, pairs, delta, rng):
    """Return (unbiased squared norm estimate, squared-norm radius, upper norm).

    Use a fresh rng stream after fixing the state and velocities. The nonzero
    expansion consumes 2*pairs simulated ideal Hadamard-test outcomes.
    """
    pairs = index(pairs)
    if pairs < 1 or not 0 < delta < 1:
        raise ValueError("pairs must be positive and delta must lie in (0, 1)")
    b = dyads.coefficients
    mass = np.abs(b).sum()
    if mass == 0:
        return 0.0, 0.0, 0.0
    phases = b / np.abs(b)
    probabilities = np.abs(b) / mass
    gram = dyads.states.conj() @ dyads.states.T
    signed_sum = 0
    for offset in range(0, pairs, 65536):
        size = min(65536, pairs - offset)
        i, j = rng.choice(len(b), (2, size), p=probabilities)
        first = phases[i].conj() * phases[j] * gram[dyads.left[i], dyads.left[j]]
        second = gram[dyads.right[j], dyads.right[i]]
        imaginary = rng.integers(0, 2, size=size).astype(bool)
        mean_x = np.where(imaginary, first.imag, first.real)
        mean_y = np.where(imaginary, second.imag, second.real)
        x = np.where(rng.random(size) < np.clip((1 + mean_x) / 2, 0, 1), 1, -1)
        y = np.where(rng.random(size) < np.clip((1 + mean_y) / 2, 0, 1), 1, -1)
        signed_sum += int(np.sum(np.where(imaginary, -x * y, x * y)))
    scale = 2 * mass**2
    estimate = float(scale * signed_sum / pairs)
    radius, upper = residual_ucb(estimate, [scale], [pairs], delta)
    return estimate, radius, upper
