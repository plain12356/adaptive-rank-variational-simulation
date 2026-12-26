# Quantum jump flux guides variational simulation of open systems with adaptive rank

Code and data for the paper by Yu-Hao Chen and Renata Wong.

## Contents

| Path | What it holds |
|---|---|
| `reproduce.py` | One command to rerun the benchmarks or redraw the results |
| `simulator/` | The method: circuit, McLachlan equations, jump flux, and adding and removing states |
| `experiments/` | Benchmark scripts and plotting code |
| `data/` | Archived run records |
| `csv/` | Values plotted in each figure (`figure_data/`) and every trajectory (`trajectories/`, indexed in `run_index.csv`) |
| `numerical_results.json` | Table 1, Supplementary Tables 1–10 and other numbers quoted in the text |
| `requirements.txt` | Python packages |

## Install

You need Python 3.11 or newer. Download the repository (on GitHub: Code → Download ZIP), unzip it, open a terminal in the unzipped folder and run:

```bash
python -m pip install -r requirements.txt
```

On some systems the command is `python3` instead of `python`.

## Redraw the results from the archived data

```bash
python reproduce.py plot
```

This takes about a minute and writes the figures, tables and CSV files to `output/`.

## Rerun the simulations

```bash
python reproduce.py                # everything
python reproduce.py identities     # one group
python reproduce.py --workers 8    # more runs in parallel
```

| Group | Reproduces |
|---|---|
| `identities` | Figure 1 and the rate-equation check |
| `circuits` | Hadamard-test circuit check (needs `python -m pip install qiskit`) |
| `pulse` | Figure 2 |
| `scaling` | Figure 3, Supplementary Tables 1–2 and 7 (also runs `pulse` and `quench`) |
| `extra` | Table 1 (other quenches and two pulses; also runs `scaling`) |
| `splitting` | Figure 4 and the same runs for the pulse |
| `certificate` | Figure 5, Supplementary Table 8 |
| `allocation` | Figure 6, Supplementary Tables 5–6 |
| `quench` | Supplementary Figure 1 |
| `lattice` | Supplementary Table 3 |
| `ablation` | Supplementary Table 4 |
| `finite-shots` | Supplementary Tables 9–10 |

Results go to `output/`. The ten-qubit sweeps and finite-shot runs take many hours; the other groups take from a few minutes to about an hour. Each run uses about 1–2 GB of memory per worker at ten qubits. Results that depend on random sampling can differ slightly between library versions.
