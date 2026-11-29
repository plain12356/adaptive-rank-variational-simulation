# Quantum jump flux guides adaptive-rank variational simulation of open systems

This repository contains the adaptive-rank simulator, experiment scripts, archived trajectory data and code for the seven manuscript figures and seven supplementary plots. Open `manuscript_figures/Fig1.pdf` through `Fig7.pdf` for the exact vector files used in the manuscript. For the numerical values behind a panel, open `csv/figure_data/`.

## Rebuild the figures

From the repository root, run

```bash
python -m pip install -r requirements.txt
python reproduce_figures.py
```

This writes the seven main figures and seven additional comparison figures (S1–S7) as PDF and PNG in `figures/prr/`. The plotting run was checked with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. The manuscript PDFs for Figs. 3–5 were created with Matplotlib 3.11.2. Tick and text rendering can vary across versions. Figure 5 in this package follows the manuscript's two-panel layout and uses both original time series from `data/splitting.pkl`.

## Find a figure's numbers

The names below are relative to `csv/figure_data/` and `data/`. The CSVs contain unrounded values. The plotting code sets a positive floor for some curves on log axes. The CSVs preserve zeros and values below that display floor.

| Figure | Figure CSV | Numerical input | Plotting function in `experiments/` |
|---|---|---|---|
| 1. Three identities | `Fig1.csv` | `validation.pkl` | `make_figures.fig_identities` |
| 2. Driven pulse | `Fig2.csv` | `pulse_n6.pkl` | `make_figures.fig_pulse` |
| 3. Savings and rank by size | `Fig3a.csv`, `Fig3b.csv` | `scaling.pkl`, `pulse_n6.pkl`, `quench_pareto_n6.pkl`, `hindsight.pkl`. The plot recomputes the matched hindsight savings from the archived run summaries. | `make_prr_figures.fig_scaling_main` |
| 4. Quench comparisons | `Fig4.csv` | `quench_pareto_n6.pkl` | `make_figures.fig_quench_pareto` |
| 5. Residual splitting | `Fig5.csv` | `splitting.pkl` | `make_figures.fig_splitting` |
| 6. Trace-distance bound | `Fig6ab.csv`, `Fig6c.csv` | `certificate_4_6.pkl`, `certificate_8.pkl` | `make_figures.fig_certificate` |
| 7. Shot allocation | `Fig7a.csv`, `Fig7bc.csv` | `shot_alloc_timeavg_n6.pkl`, corrected `shot_alloc_v2_n6.pkl` and the three eight-qubit files listed below. The noiseless reference uses the `exact` entries in `shot_alloc_clean_n6.pkl` and `shot_alloc_clean_n8.pkl`. | `make_fig_shots.main` |

In Fig. 3(a), `settings` gives the actual number of Hamming-basis threshold settings used for each range. There are six for every pulse point and for the ten-qubit quench, and two for the four-, six- and eight-qubit quenches. The hindsight points each use the default trigger. The hindsight experiment archived its chosen bases, integrated component weights and run summaries. These files do not contain time-resolved hindsight weights or full hindsight fixed-run traces.

In Fig. 6(c), each row gives the maximum of the timewise ratios. At each recorded time with a positive bound, the numerator is the measured trace distance and the denominator is the integrated bound at that same time. The two CSV files `csv/trajectories/certificate_4_6.csv` and `certificate_8.csv` include all 792 recorded times across the 12 runs, including the initial times.

Fig. 7(a) uses 16 archived checkpoint summaries. The source file retains the per-checkpoint quantities, including the plotted one-step saving and rank. The archive preserves the plotted summaries. The original 16-checkpoint reduction script and individual measurement outcomes were not found in the source archives. The independent rerun below uses the archived measurement model on the same time grid. In Fig. 7(b,c) each noisy run covers the same interval through `Jt = 4`. Six-qubit points average seeds 0 and 1. Eight-qubit points use seed 0. The horizontal coordinate counts allocated McLachlan shots. The complete set of eight-qubit inputs is

- `shot_alloc_v2_n8.pkl`
- `shot_alloc_v2_n8_uniform_1000000_0.pkl`
- `shot_alloc_v2_n8_weighted_1000_0.pkl`

## Read a trajectory

`csv/run_index.csv` lists the source filename, run identifier, record count and archived parameters for each trajectory. Additional fields depend on the experiment. `csv/trajectories/` contains one CSV per source dataset, with one row per recorded time and a `run_id` linking to the index. There are 372 archive entries and 20,748 time samples across 25 datasets, including supplementary tests and historical files. The count includes repeated records across archive versions, for example `shots.pkl` and `shots_v2.pkl`. Use the figure-to-file map above to select the manuscript runs.

For the newest blue point in Fig. 7(c), open `csv/trajectories/shot_alloc_v2_n8_weighted_1000_0.csv`. It contains 41 recorded times. This example computes the plotted value from those rows.

```python
import csv
from pathlib import Path
import numpy as np

path = Path("csv/trajectories/shot_alloc_v2_n8_weighted_1000_0.csv")
with path.open(newline="") as handle:
    rows = list(csv.DictReader(handle))
t = np.array([float(row["t"]) for row in rows])
td = np.array([float(row["trace_dist"]) for row in rows])
print(np.trapezoid(td, t) / 4.0)  # 0.07146249334909073
```

| Trajectory column | Meaning |
|---|---|
| `t` | Simulation time, shown as Jt with J = 1 in the benchmarks |
| `R`, `Ra` | Number of represented components and number with positive weight |
| `tau` | Trace of the unnormalised variational state |
| `S`, `S_exact` | Variational entropy and exact reference entropy |
| `trace_dist` | Trace distance between the normalised variational and exact reference states |
| `circuits` | Cumulative circuit count |
| `leak` | Jump flux out of the represented support |
| `residual_opt`, `D2_rank` | Squared minimum residual and its rank contribution |
| `cert`, `cert_hw` | Integrated trace-distance bounds using the local trace norm and the rank-based surrogate, respectively, in the certificate runs |

Fields stored as `nan` indicate that a quantity was unavailable at that time. Empty fields can indicate a field absent from that source record. These trajectories contain recorded observables and diagnostics. The original `.pkl` files also retain any saved events and final basis, weights and circuit parameters. They do not store a dense density matrix at every time. The 12- and 14-qubit reference-free JSON files additionally contain checkpoint and candidate-pool diagnostics. The original records and experiment logs are in `data/`.

To recreate the CSV files from the original records, run

```bash
python experiments/export_trajectories.py
```

## Regenerate benchmark data

The simulator is in `adaptive_lrqte/`. Run the commands below from `experiments/` in a separate working copy. Several drivers overwrite or append to their output in `data/`. For the archived plots, `python reproduce_figures.py` from the repository root is sufficient.

| Figure | Commands or scripts |
|---|---|
| 1. Identities | `python exp_validation.py` |
| 2. Pulse | `python exp_pulse.py 6` |
| 3. Scaling and hindsight | Run `exp_pulse.py 6` and `exp_quench_pareto.py 6` for the six-qubit benchmarks. Then run `exp_scaling.py`, `exp_scaling_extra.py`, `exp_quench_n10.py`, `exp_hindsight.py` and `exp_hindsight_mid.py` in that order with Python. The two follow-up scaling scripts append to `scaling.pkl`. The hindsight scripts save the chosen bases, integrated weights and run summaries. |
| 4. Quench | `python exp_quench_pareto.py 6` |
| 5. Residual splitting | `python exp_splitting.py` |
| 6. Certification | `python exp_certificate.py 4 6` followed by `python exp_certificate.py 8` |
| 7(a). One-step shot allocation | `python exp_shot_alloc.py 20 --figure7a-grid` independently samples both allocation schemes at each of the 16 checkpoint times. It writes fresh error-versus-budget curves to `data/shot_alloc_checkpoints_n6.pkl`. The figure itself reads the original per-checkpoint savings from `data/shot_alloc_timeavg_n6.pkl`. |
| 7(b,c). Noisy pulse trajectories | `TEND=4 python exp_shot_alloc_one.py N SCHEME BUDGET SEED` generates one trajectory with the corrected trigger. Replace `N` with 6 or 8, `SCHEME` with `weighted` or `uniform`, and use the budgets and seeds below. |

Fig. 7(b,c) uses weighted budgets of 1,000, 10,000 and 100,000 and uniform budgets of 10,000, 100,000 and 1,000,000 nominal shots per measurement. Use seeds 0 and 1 at six qubits and seed 0 at eight. For a noise-free reference, use `exact 0 0` for the scheme, budget and seed. For example, this generates the low-budget eight-qubit weighted trajectory from the repository root on macOS or Linux.

```bash
cd experiments
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 TEND=4 python exp_shot_alloc_one.py 8 weighted 1000 0
```

The single-run driver writes a separate file for each parameter combination. The plotting script reads the original grouped six- and eight-qubit files listed above. To plot new runs, `make_fig_shots.py` accepts comma-separated input filenames in `data/` for six qubits, eight qubits, and then their two noise-free references, respectively. Historical drivers that launch process pools at module scope were written for Linux with the `fork` start method. Replotting the archived data and exporting the CSVs are independent of those simulations.

The additional figures S1, S5, S6 and S7 use the scaling, pulse and quench runs above. S2 uses `exp_santos3x3.py`, S3 uses the four-qubit shot-noise benchmark (`exp_shots_v2.py`, whose saved data also appear as `shots.pkl`), and S4 uses `exp_dephasing.py`. For the separate reference-free diagnostic plot, run `python experiments/make_reference_free_stress_figure.py data/reference_free_pulse_n12_T1p2.json` from the repository root.

## Tests

```bash
python -m pip install -e '.[test,hardware,reference]'
python -m pytest -q tests
```
