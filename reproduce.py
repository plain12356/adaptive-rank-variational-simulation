"""Reproduce the results and figures of
"Quantum jump flux guides variational simulation of open systems with adaptive rank"
by Yu-Hao Chen and Renata Wong.

Requirements: Python 3.11 or newer with
    python -m pip install -r requirements.txt

Usage (from this folder):
    python reproduce.py                      # run every benchmark, then write all figures and tables
    python reproduce.py identities           # run one group (here: Figure 1, a few minutes)
    python reproduce.py pulse quench         # run several groups
    python reproduce.py plot                 # redraw everything from the archived records in data/
                                             # (or from output/records if there is no data/ folder)
    python reproduce.py plot --records DIR   # ... from another records folder
    python reproduce.py --workers 8          # run up to 8 benchmark runs in parallel (default 2)
    python reproduce.py --help               # list the groups

Groups and what they reproduce:
    identities    Figure 1 and the rate-equation check (rank identities)
    circuits      Hadamard-test circuits for every overlap family (needs: python -m pip install qiskit)
    pulse         Figure 2 (six-qubit driven pulse)
    quench        Supplementary Figure 1 (six-qubit quench)
    scaling       Figure 3, Supplementary Tables 1-2 and 7 (4-10 qubits; also runs pulse and quench)
    extra         Table 1: other quenches and two pulses (also runs scaling)
    splitting     Figure 4 (rank and circuit contributions to the residual)
    certificate   Figure 5, Supplementary Table 8 (trace-distance bound)
    allocation    Figure 6, Supplementary Tables 5-6 (shot allocation)
    lattice       Supplementary Table 3 (3x3 lattice)
    ablation      Supplementary Table 4 (protocol variants)
    finite-shots  Supplementary Tables 9-10 (four-qubit runs with finite shots)

Records go to output/records, figures to output/figures (PDF and PNG) and the
tables and quoted numbers to output/numerical_results.json, and the plotted
values and trajectories as CSV to output/csv. Set ADAPTIVE_OUTPUT
to use another output folder. Completed groups are not rerun. The 'circuits'
group is skipped when Qiskit is not installed.

Running time: everything except 'scaling', 'extra', 'allocation' and 'finite-shots' takes
minutes to an hour. The ten-qubit sweeps and the finite-shot trajectories take
many hours; --workers shortens them on a machine with more cores, at about
1-2 GB of memory per worker for ten qubits. Each run seeds its own random
numbers, so the worker count does not change the results. Results that depend
on random sampling can differ slightly between library versions.

License: Creative Commons Attribution-NonCommercial 4.0 International
https://creativecommons.org/licenses/by-nc/4.0/
"""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
GROUPS = {
    "identities": [("rank_identity_samples",), ("rate_equation_samples",)],
    "circuits": [("hadamard_test_circuits",)],
    "pulse": [("exp_pulse", "6")],
    "quench": [("exp_quench_pareto", "6")],
    "scaling": [("exp_scaling",), ("exp_scaling_extra",), ("exp_quench_n10",),
                ("exp_hindsight",), ("exp_hindsight_mid",), ("exp_hindsight_quench",)],
    "extra": [("exp_strong_quench",), ("exp_hindsight_quench_other",), ("exp_two_pulse",)],
    "splitting": [("exp_splitting",), ("exp_splitting", "pulse")],
    "certificate": [("exp_certificate", "4", "6"), ("exp_certificate", "8"), ("exp_certificate", "10")],
    "lattice": [("exp_santos3x3",), ("exp_removal_fix",)],
    "ablation": [("exp_ablation", "6")],
    "finite-shots": [("exp_shots_v2",), ("exp_shot_ledger",)],
    "allocation": [("exp_shot_alloc", "20"), ("exp_shot_alloc", "20", "--figure6a"),
                   ("checkpoint_gains",), ("shot_trajectories",)],
}
FIGURE_GROUPS = {"1": {"identities"}, "2": {"pulse"}, "3": {"pulse", "quench", "scaling"},
                 "4": {"splitting"}, "5": {"certificate"}, "6": {"allocation"}, "S1": {"quench"}}


def run_script(task, env):
    script, *args = task
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, str(EXPERIMENTS / (script + ".py")), *args],
                   env=env, cwd=EXPERIMENTS, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="*", metavar="GROUP",
                        help="groups to run (default: all), or 'plot' to redraw from existing records")
    parser.add_argument("--records", type=Path, help="records folder (default: output/records; for plot, data/ if present)")
    parser.add_argument("--workers", type=int, default=2, help="parallel benchmark runs per script")
    args = parser.parse_args()
    plot_only = args.groups == ["plot"]
    unknown = set(args.groups) - GROUPS.keys() - ({"plot"} if plot_only else set())
    if unknown:
        parser.error("unknown group(s): " + ", ".join(sorted(unknown)))

    output = Path(os.environ.get("ADAPTIVE_OUTPUT", ROOT / "output")).resolve()
    default = ROOT / "data" if plot_only and (ROOT / "data").is_dir() else output / "records"
    records = (args.records or default).resolve()
    records.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ADAPTIVE_RECORDS=str(records), ADAPTIVE_FIGURES=str(output / "figures"),
               ADAPTIVE_WORKERS=str(max(1, args.workers)),
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1", MPLBACKEND="Agg")

    if plot_only:
        requested = set(GROUPS)
        available = set(GROUPS)
    else:
        requested = set(args.groups) if args.groups else set(GROUPS)
        if not args.groups and importlib.util.find_spec("qiskit") is None:
            requested.discard("circuits")
            print("Qiskit is not installed: skipping the 'circuits' group.", flush=True)
        if "extra" in requested:
            requested.add("scaling")
        if "scaling" in requested:
            requested.update(("pulse", "quench"))
        for group, jobs in GROUPS.items():
            marker = records / (group + ".complete")
            if group in requested and not marker.exists():
                for task in jobs:
                    run_script(task, env)
                marker.write_text("completed\n")
        available = {g for g in GROUPS if (records / (g + ".complete")).exists()}

    figures = [k for k, needs in FIGURE_GROUPS.items() if needs <= available and needs & requested]
    if figures:
        run_script(("render", *figures), env)
    if plot_only or available >= set(GROUPS) - {"circuits"}:
        run_script(("numerical_results",), env)
        run_script(("export_csv",), env)
    print("Results:", output)


if __name__ == "__main__":
    main()
