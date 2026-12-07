"""Shared helpers for the benchmark scripts."""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adaptive_lrqte import (AdaptiveConfig, ExactCache, basis_density, chain_edges, dissipative_tfim,
                            layered_ansatz, run, square_edges)
from adaptive_lrqte.exact import bures_distance_sq

DATA = os.environ.get("ADAPTIVE_RECORDS", os.path.join(os.path.dirname(__file__), "..", "output", "fresh", "records"))
FIGS = os.environ.get("ADAPTIVE_FIGURES", os.path.join(os.path.dirname(__file__), "..", "output", "fresh", "figures"))
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
# Parallel benchmark runs per script. Each run seeds its own random numbers, so results do not depend
# on this number. A ten-qubit exact reference needs about 1-2 GB per worker.
WORKERS = max(1, int(os.environ.get("ADAPTIVE_WORKERS", "2")))


def hamming_ordered_basis(n: int, ref: int, R: int):
    """First R computational states ordered by Hamming distance from ``ref`` (Santos et al., App. B)."""
    allc = sorted(range(1 << n), key=lambda c: (bin(c ^ ref).count("1"), -c))
    return allc[:R]


def summarize(res, dt_metric):
    rec = res.rec
    inf = np.array(rec["infidelity"], dtype=float)
    td = np.array(rec["trace_dist"], dtype=float)
    t = np.array(rec["t"], dtype=float)
    ok = ~np.isnan(inf)
    bures = np.array([bures_distance_sq(1 - x) for x in inf[ok]])
    T = t[ok][-1] - t[ok][0]
    return dict(
        max_infid=float(np.nanmax(inf)),
        final_infid=float(inf[ok][-1]),
        max_td=float(np.nanmax(td)),
        mean_td=float(np.trapezoid(td[ok], t[ok]) / T),
        int_bures=float(np.trapezoid(bures, t[ok]) / T),
        circuits=int(rec["circuits"][-1]),
        R_max=int(np.max(rec["R"])),
        R_mean=float(np.trapezoid(rec["R"], t) / (t[-1] - t[0])),
        N_theta=int(rec["N_theta"][-1]),
        final_tau=float(rec["tau"][-1]),
        wall=float(res.wall),
    )


def save(obj, name):
    path = os.path.join(DATA, name)
    temporary = path + f".{os.getpid()}.tmp"
    with open(temporary, "wb") as f:
        pickle.dump(obj, f)
    os.replace(temporary, path)


def load(name):
    with open(os.path.join(DATA, name), "rb") as f:
        return pickle.load(f)


def strip(res):
    """Keep only picklable light-weight parts of a RunResult."""
    return dict(rec=res.rec, events=res.events, basis=res.basis, alpha=res.alpha, theta=res.theta,
                gates=list(res.ansatz.gates), wall=res.wall)
