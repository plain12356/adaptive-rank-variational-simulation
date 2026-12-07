"""Adaptive-rank low-rank variational quantum simulation of Lindblad dynamics (ansatz I of Santos et al.)."""
from .paulis import PauliSum, bitstring, hamming
from .models import OpenSystem, dissipative_tfim, chain_edges, square_edges, pulse, linear_ramp
from .ansatz import PauliGateAnsatz, layered_ansatz, operator_pool
from .engine import LowRankEngine, density_matrix
from .exact import ExactCache, exact_dynamics, basis_density, oracle_rank, spectrum
from .simulate import AdaptiveConfig, run, hamming_ball
from .certificate import residual_ucb, trace_residual_ucb, structural_residual_rank_bound, per_checkpoint_delta

from .residual_sampling import applied_residual_dyads, sample_applied_residual

__all__ = [n for n in dir() if not n.startswith("_")]
