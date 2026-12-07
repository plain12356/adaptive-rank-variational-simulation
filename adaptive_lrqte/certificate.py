"""Helpers for finite-shot a posteriori residual certification.

The bound here is valid for an *independent certification batch* evaluated at
fixed applied velocities.  If

    D_app^2 = c0 + sum_i w_i x_i,

where product terms are represented by paired outcomes (see residual_sampling),
and each x_i is estimated by an independent sample mean of outcomes in [-1,1]
using N_i shots, Hoeffding's inequality gives, with probability >= 1-delta,

    D_app^2 <= Dhat^2 + Delta_delta,
    Delta_delta = sqrt(2 log(2/delta) sum_i w_i^2/N_i).

Combining with ||r||_1 <= sqrt(nu) ||r||_2 gives a hardware-facing
trace-norm residual upper bound sqrt(nu) D_UCB.  A valid structural choice for
the shared-circuit low-rank ansatz is nu = min(2^n, R + (K+2) R_a).
"""
from __future__ import annotations

import math
from typing import Iterable, Tuple


def structural_residual_rank_bound(n: int, R: int, Ra: int, K: int) -> int:
    if min(n, R, Ra, K) < 0:
        raise ValueError("n, R, Ra, and K must be non-negative")
    return min(1 << n, R + (K + 2) * Ra)


def residual_ucb(dhat2: float, weights: Iterable[float], shots: Iterable[int],
                 delta: float) -> Tuple[float, float]:
    """Return (Hoeffding radius for D^2, upper confidence bound for D)."""
    weights = list(weights)
    shots = list(shots)
    if len(weights) != len(shots):
        raise ValueError("weights and shots must have the same length")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0,1)")
    if any(int(N) <= 0 for N in shots):
        raise ValueError("all shot counts must be positive")
    var_proxy = sum((float(w) ** 2) / int(N) for w, N in zip(weights, shots))
    radius = math.sqrt(2.0 * math.log(2.0 / delta) * var_proxy)
    D_ucb = math.sqrt(max(0.0, float(dhat2) + radius))
    return radius, D_ucb


def trace_residual_ucb(dhat2: float, weights: Iterable[float], shots: Iterable[int],
                       delta: float, nu: int) -> Tuple[float, float, float]:
    """Return (D^2 radius, D_UCB, sqrt(nu) D_UCB)."""
    if nu < 0:
        raise ValueError("nu must be non-negative")
    radius, D_ucb = residual_ucb(dhat2, weights, shots, delta)
    return radius, D_ucb, math.sqrt(nu) * D_ucb


def per_checkpoint_delta(total_delta: float, checkpoints: int) -> float:
    """Bonferroni allocation giving >=1-total_delta simultaneous coverage."""
    if not 0.0 < total_delta < 1.0:
        raise ValueError("total_delta must lie in (0,1)")
    if checkpoints <= 0:
        raise ValueError("checkpoints must be positive")
    return total_delta / checkpoints
