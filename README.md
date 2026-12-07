# Quantum jump flux guides variational simulation of open systems with adaptive rank

Code and data for the paper by Yu-Hao Chen and Renata Wong.

## Contents

| Path | What it holds |
|---|---|
| `reproduce.py` | One command to rerun the benchmarks or redraw the results |
| `adaptive_lrqte/` | The simulator |
| `experiments/` | Benchmark scripts and plotting code |
| `data/` | Archived run records |
| `csv/` | Values plotted in each figure (`figure_data/`) and every trajectory (`trajectories/`, indexed in `run_index.csv`) |
| `numerical_results.json` | Supplementary Tables 1–6 and the numbers quoted in the text |

## Install

Python 3.11 or newer:

```bash
python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" "matplotlib>=3.8,<4"
```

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
| `circuits` | Hadamard-test circuit check (needs `pip install qiskit`) |
| `pulse` | Figure 2 |
| `scaling` | Figure 3, Supplementary Tables 1–2 |
| `splitting` | Figure 4 |
| `certificate` | Figure 5 |
| `allocation` | Figure 6, Supplementary Tables 5–6 |
| `quench` | Supplementary Figure 1 |
| `lattice` | Supplementary Table 3 |
| `ablation` | Supplementary Table 4 |
| `finite-shots` | Four-qubit finite-shot results |

Results go to `output/`. The ten-qubit sweeps and finite-shot runs take many hours; the other groups take minutes. Each run uses about 1–2 GB of memory per worker at ten qubits. Results that depend on random sampling can differ slightly between library versions.

## License

Creative Commons Attribution-NonCommercial 4.0 International (see `LICENSE`).
