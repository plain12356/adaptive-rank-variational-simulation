# Reproducing the adaptive-rank simulation

This package accompanies *Quantum jump flux guides variational simulation of open systems with adaptive rank*, by Yu-Hao Chen and Renata Wong. Use `reproduce.py` to rebuild the paper’s figures and tables from the archived numerical records or to run the simulations yourself.

## Rebuild the published figures and tables

Extract the ZIP. With Python 3.11 or 3.12, run these commands from the directory containing the extracted `adaptive_rank_reproduction` folder. If you are already in the folder containing this README, skip the first line.

```bash
cd adaptive_rank_reproduction
python -m pip install "numpy>=2,<3" "scipy>=1.13,<2" "matplotlib>=3.8,<4"
python reproduce.py
```

On the first run, the program downloads the numerical records from the authors’ repository and checks their SHA-256 hashes. Subsequent runs reuse the local records. The data come from [GitHub revision 18b8df0](https://github.com/plain12356/adaptive-rank-variational-simulation/tree/18b8df0ed62372abd21dee63897a92fd69f86dc4).

| Output in `output/published/` | Contents |
| --- | --- |
| `figures/` | Figures 1–6 and Supplementary Figure 1, each in PDF and PNG format |
| `numerical_results.json` | Supplementary Tables 1–6 under the keys `supplementary_table_1` through `supplementary_table_6`, plus the benchmark summaries |
| `records/` | Cached numerical inputs |

For an offline rebuild, install the dependencies first and supply the `data` folder from the linked revision. Replace the example path with your local path.

```bash
python reproduce.py archive --data-dir "/path/to/repository/data"
```

## Run fresh simulations

For a short first run, generate the random instances behind Figure 1. Open `output/fresh/figures/Figure_1.pdf` to see the result.

```bash
python reproduce.py simulate identities
```

| Figure | Simulation command |
| --- | --- |
| 1 · Rank identities | `python reproduce.py simulate identities` |
| 2 · Driven pulse | `python reproduce.py simulate pulse` |
| 3 · System-size scaling | `python reproduce.py simulate scaling` |
| 4 · Rank and circuit contributions to the residual | `python reproduce.py simulate splitting` |
| 5 · Trace-distance certificate | `python reproduce.py simulate certificate` |
| 6 · Shot allocation | `python reproduce.py simulate allocation` |
| Supplementary Figure 1 · Quench | `python reproduce.py simulate quench` |

To run the full suite, including the lattice, ablation, and finite-shot benchmarks, use the command below. The ten-qubit sweeps and finite-shot trajectories can take hours. The launcher reuses completed groups when you run it again. Once all groups finish, it writes the combined results to `output/fresh/numerical_results.json`.

```bash
python reproduce.py simulate
```

To keep a second independent run, set the `ADAPTIVE_OUTPUT` environment variable to a new directory. Use `python reproduce.py simulate --help` to list the groups.

## Interpreting fresh results

- **Figure 6(a).** The default command reproduces all 16 published shot-saving bars from the archived checkpoint values. The original random draws and the exact procedure used to reduce them to one ratio per checkpoint are unavailable. A fresh run samples new error curves and matches the two shot allocations at a common error. It saves the resulting plot as `Figure_6_independent_checkpoint_estimates.pdf` and `.png`.
- **Hilbert–Schmidt example.** The code evolves the explicit four-qubit state pair specified in the supplement. The initial matrix for the older numerical example was not archived, so its quoted endpoints cannot be reconstructed from this package.

The simulator and experiment code are distributed under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/).
