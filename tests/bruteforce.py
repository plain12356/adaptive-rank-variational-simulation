"""Dense brute-force reference implementations used by the test-suite."""
import numpy as np


def lindblad_dense(model, rho, t=0.0):
    H = model.H_sparse(t).toarray()
    out = -1j * (H @ rho - rho @ H)
    for c, g in model.jump_sparse():
        c = c.toarray()
        cd = c.conj().T
        out += g * (c @ rho @ cd - 0.5 * (cd @ c @ rho + rho @ cd @ c))
    return out


def rho_of(ansatz, basis, alpha, theta):
    Psi = ansatz.states(theta, basis)
    return (Psi * alpha[None, :]) @ Psi.conj().T


def fd_drho(ansatz, basis, alpha, theta, eps=1e-6):
    out = []
    for k in range(len(theta)):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        out.append((rho_of(ansatz, basis, alpha, tp) - rho_of(ansatz, basis, alpha, tm)) / (2 * eps))
    return out
