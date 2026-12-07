"""Reproduce the adaptive-rank quantum simulation results and figures.

Use Python 3.11 or 3.12. Install the numerical stack with
    python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" "matplotlib>=3.8,<4"

    python reproduce.py                            # Published numerical records -> all figures and tables
    python reproduce.py archive --data-dir PATH    # Use an offline copy of the repository's data directory
    python reproduce.py simulate identities        # Small fresh calculation and Figure 1
    python reproduce.py simulate                   # Entire benchmark suite from scratch (long running)
    python reproduce.py simulate --help            # Individual groups

The default mode obtains only numerical inputs from a pinned public GitHub revision.
It uses Git if available, or Python's HTTPS client. Local or downloaded published
inputs are authenticated by SHA-256 before deserialisation. Fresh simulations run
without a network connection after dependencies are installed. Normal output goes
in output/published or output/fresh beside this script. Set ADAPTIVE_OUTPUT
to choose another output directory; each mode has its own records and figures.

Fresh Monte Carlo results can vary with the numerical libraries. The published
one-step bars come from the archived checkpoint statistics. Fresh runs also
write the sampled error curves and use the explicitly documented interpolation
in checkpoint_gains.py. The original initial-state matrix for the historical
Hilbert-Schmidt example is unavailable; the explicit four-qubit pair given in
the supplement is calculated directly.

Original simulator and experiment code: Yu-Hao Chen and Renata Wong.
Source: https://github.com/plain12356/adaptive-rank-variational-simulation
License: Creative Commons Attribution-NonCommercial 4.0 International
https://creativecommons.org/licenses/by-nc/4.0/
This edition adapts the launchers, data reductions, figure numbering and
column count of the plotted certificate to the manuscript and supplement.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from published_records import FILES, REVISION

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
REPOSITORY = "https://github.com/plain12356/adaptive-rank-variational-simulation"
RAW = f"https://raw.githubusercontent.com/plain12356/adaptive-rank-variational-simulation/{REVISION}/data/"
GROUPS = {
    "identities": [("rank_identity_samples",)],
    "pulse": [("exp_pulse", "6")],
    "quench": [("exp_quench_pareto", "6")],
    "scaling": [("exp_scaling",), ("exp_scaling_extra",), ("exp_quench_n10",),
                ("exp_hindsight",), ("exp_hindsight_mid",)],
    "splitting": [("exp_splitting",)],
    "certificate": [("exp_certificate", "4", "6"), ("exp_certificate", "8")],
    "lattice": [("exp_santos3x3",), ("exp_removal_fix",)],
    "ablation": [("exp_ablation", "6")],
    "finite-shots": [("exp_shots_v2",), ("exp_shot_ledger",)],
    "allocation": [("exp_shot_alloc", "20"), ("exp_shot_alloc", "20", "--figure7a-grid"),
                   ("checkpoint_gains",), ("shot_trajectories",)],
}
FIGURE_GROUPS = {"1": {"identities"}, "2": {"pulse"}, "3": {"pulse", "quench", "scaling"},
                 "4": {"splitting"}, "5": {"certificate"}, "6": {"allocation"}, "S1": {"quench"}}


def get_published(directory, local):
    directory.mkdir(parents=True, exist_ok=True)
    needed = [name for name, digest in FILES.items()
              if not (directory/name).is_file() or hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest]
    if not needed:
        return
    with tempfile.TemporaryDirectory() as scratch:
        git = shutil.which("git")
        if local is None and git:
            print(f"Fetching benchmark records at {REVISION[:12]}", flush=True)
            subprocess.run([git, "init", "-q", scratch], check=True)
            subprocess.run([git, "-C", scratch, "fetch", "-q", "--depth=1", REPOSITORY, REVISION], check=True)
        for name in needed:
            if local is not None:
                payload = (local/name).read_bytes()
            elif git:
                payload = subprocess.check_output([git, "-C", scratch, "show", f"{REVISION}:data/{name}"])
            else:
                with urlopen(RAW + name, timeout=90) as response:
                    payload = response.read()
            if hashlib.sha256(payload).hexdigest() != FILES[name]:
                raise ValueError(f"{name} differs from the published input at {REVISION}")
            temporary = directory / (name+f".{os.getpid()}.tmp")
            temporary.write_bytes(payload)
            temporary.replace(directory/name)


def run_experiment(task, env):
    script, *args = task
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, str(EXPERIMENTS/(script+".py")), *args],
                   env=env, cwd=EXPERIMENTS, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    archive = commands.add_parser("archive", help="Render every result from published records")
    archive.add_argument("--data-dir", type=Path, help="Local data/ from the pinned repository")
    simulate = commands.add_parser("simulate", help="Rerun physical benchmarks")
    simulate.add_argument("groups", nargs="*", metavar="GROUP", help="Available groups: "+", ".join(GROUPS))
    args = parser.parse_args()
    fresh = args.command == "simulate"
    output = Path(os.environ.get("ADAPTIVE_OUTPUT", ROOT/"output")).resolve() / ("fresh" if fresh else "published")
    records = output / "records"
    records.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ADAPTIVE_RECORDS=str(records), ADAPTIVE_FIGURES=str(output/"figures"),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1", MPLBACKEND="Agg")
    if fresh:
        unknown = set(args.groups)-GROUPS.keys()
        if unknown:
            parser.error("Unknown group(s): "+", ".join(sorted(unknown)))
        requested = set(args.groups or GROUPS)
        if "scaling" in requested:
            requested.update(("pulse", "quench"))
        for group, jobs in GROUPS.items():
            marker = records/(group+".complete")
            if group in requested and not marker.exists():
                for task in jobs:
                    run_experiment(task, env)
                marker.write_text("completed\n")
        available = {g for g in GROUPS if (records/(g+".complete")).exists()}
        figures = [n for n, groups in FIGURE_GROUPS.items() if groups <= available and groups & requested]
    else:
        get_published(records, getattr(args, "data_dir", None))
        available = set(GROUPS)
        figures = list(FIGURE_GROUPS)
    if figures:
        run_experiment(("render", *figures), env)
    if available == set(GROUPS):
        run_experiment(("numerical_results",), env)
    print("Results:",output)


if __name__ == "__main__":
    main()
