# Quantum jump flux guides adaptive-rank variational simulation of open systems

Code and data for the manuscript. The simulator writes the density matrix as a weighted mixture of states prepared by one shared circuit. It changes the mixture rank during the evolution using the quantum-jump flux into each missing basis state.

## Contents

| Path | What it holds |
|---|---|
| `adaptive_lrqte/` | The simulator |
| `experiments/` | Benchmark drivers and plotting scripts |
| `data/` | Archived run records and logs |
| `csv/` | Values behind each figure (`figure_data/`) and every trajectory as CSV (`trajectories/`, indexed in `run_index.csv`) |
| `tests/` | Unit tests |

## Install

```bash
python -m pip install -r requirements.txt
```

## Rebuild the figures

```bash
python reproduce_figures.py
```

This rebuilds the manuscript figures from the archived data in `data/` without rerunning any simulation. It writes them to `figures/prr/`:

| Manuscript | File | Data | Rerun the benchmark (from `experiments/`) |
|---|---|---|---|
| Fig. 1 | `fig1_identities` | `validation.pkl` | `python exp_validation.py` |
| Fig. 2 | `fig2_pulse` | `pulse_n6.pkl` | `python exp_pulse.py 6` |
| Fig. 3 | `fig3_scaling` | `scaling.pkl`, `hindsight.pkl` | `exp_scaling.py`, `exp_scaling_extra.py`, `exp_quench_n10.py`, `exp_hindsight.py`, `exp_hindsight_mid.py` |
| Fig. 4 | `fig4_quench_pareto` | `quench_pareto_n6.pkl` | `python exp_quench_pareto.py 6` |
| Fig. 5 | `fig5_splitting` | `splitting.pkl` | `python exp_splitting.py` |
| Fig. 6 | `fig6_certificate` | `certificate_4_6.pkl`, `certificate_8.pkl` | `python exp_certificate.py 4 6` and `python exp_certificate.py 8` |
| Fig. 7 | `fig7_shots` | `shot_alloc_*.pkl` | `python exp_shot_alloc.py 20 --figure7a-grid` and `TEND=4 python exp_shot_alloc_one.py N SCHEME BUDGET SEED` (N = 6 or 8; SCHEME = `weighted`, `uniform` or `exact`) |

The plotted values are in `csv/figure_data/`. Rerunning a benchmark overwrites or appends to files in `data/`, so do it in a separate copy.

## Tests

```bash
python -m pip install -e '.[test,hardware,reference]'
python -m pytest -q tests
```
