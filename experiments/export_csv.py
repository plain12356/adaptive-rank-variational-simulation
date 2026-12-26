"""Write the values plotted in each figure and every recorded trajectory as CSV.

Output: csv/figure_data/<figure>.csv, csv/trajectories/<record>.csv and csv/run_index.csv,
next to the figures folder.
"""
import csv
import json
from pathlib import Path

import numpy as np

from common import DATA, FIGS, load
from make_figures import hindsight_runs, hindsight_savings, matched_fixed_cost, scaling_table
from make_fig_shots import curves

ROOT = Path(FIGS).resolve().parent
TRAJECTORIES = ROOT / "csv" / "trajectories"
SOURCE = ROOT / "csv" / "figure_data"


def cell(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=cell)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(value) for key, value in row.items()})


def rows_by_time(run_id, record):
    size = len(record["t"])
    if any(len(values) != size for values in record.values()):
        raise ValueError(f"Unequal time-series lengths in {run_id}")
    return [dict(run_id=run_id, **{key: values[i] for key, values in record.items()})
            for i in range(size)]


def export_records():
    index = []
    for path in sorted(Path(DATA).glob("*.pkl")):
        data = load(path.name)
        if not isinstance(data, dict):
            continue
        output = []
        for number, result in enumerate(data.get("results", [])):
            if "run" not in result:
                continue
            record = dict(result["run"]["rec"])
            if "oracle" in result:
                oracle = result["oracle"]
                if isinstance(oracle, dict):
                    for eps, values in oracle.items():
                        record[f"oracle_rank_eps_{eps:g}"] = values
                else:
                    record["oracle_rank"] = oracle
            run_id = f"{path.stem}/{number}"
            rows = rows_by_time(run_id, record)
            output.extend(rows)
            metadata = {k: v for k, v in data.items() if k not in ("results", "ranks", "adaptive")}
            metadata.update({k: v for k, v in result.items() if k not in ("run", "oracle", "summary", "order")})
            metadata.update({f"summary_{k}": v for k, v in result.get("summary", {}).items()})
            index.append(dict(run_id=run_id, source=path.name, rows=len(rows), **metadata))
        if output:
            write_csv(TRAJECTORIES / f"{path.stem}.csv", output)

    write_csv(TRAJECTORIES.parent / "run_index.csv", index)
    print(f"{len(index)} archived trajectory records, {sum(row['rows'] for row in index)} time samples")


def identities_and_pulse():
    rows = [dict(panel={"add": "a", "leak": "b", "remove": "c"}[r["kind"]],
                 identity=r["kind"], x=r["rhs"], y=r["lhs"])
            for r in load("validation.pkl") if r["kind"] in ("add", "leak", "remove")]
    write_csv(SOURCE / "Figure_1.csv", rows)
    from simulator import pulse
    d = load("pulse_n6.pkl")
    field = pulse(d["hmax"], 0.0, d["tp"])
    rows = []
    for i, r in enumerate(d["results"]):
        if r["kind"] == "fixed" and r["par"] not in (7, 16):
            continue
        if r["kind"] == "adaptive" and r["par"]["leak_rel_thresh"] != 0.003:
            continue
        rec = r["run"]["rec"]
        for j, t in enumerate(rec["t"]):
            rows.append(dict(run_id=f"pulse_n6/{i}", kind=r["kind"], parameters=r["par"],
                             t=t, field=field(t), R=rec["R"][j], oracle_rank=r["oracle"][0.001][j],
                             entropy=rec["S"][j], exact_entropy=rec["S_exact"][j],
                             trace_distance=rec["trace_dist"][j], circuits=rec["circuits"][j]))
    write_csv(SOURCE / "Figure_2.csv", rows)


def scaling_and_quench():
    records = scaling_table()
    saving, ranks = [], []
    for scen in ("pulse", "quench"):
        for n in sorted({r["n"] for r in records if r["scen"] == scen}):
            group = [r for r in records if (r["scen"], r["n"]) == (scen, n)]
            fixed = [r for r in group if r["kind"] == "fixed"]
            adaptive = [r for r in group if r["kind"] == "adaptive"]
            if not fixed or not adaptive:
                continue
            ratios = [matched_fixed_cost(fixed, r["s"]["mean_td"])[0] / r["s"]["circuits"]
                      for r in adaptive]
            saving.append(dict(n=n, scenario=scen, basis="Hamming", saving=np.median(ratios),
                               min_saving=min(ratios), max_saving=max(ratios), settings=len(ratios)))
            if scen == "pulse":
                default = next(r for r in adaptive if r["par"] == dict(leak_rel_thresh=0.003, balance_kappa=0.3))
                ranks.append(dict(n=n, peak_oracle_rank=max(r["orc"] for r in group),
                                  peak_adaptive_rank=default["s"]["R_max"], mean_adaptive_rank=default["s"]["R_mean"]))
    for scen in ("pulse", "quench"):
        for r in hindsight_savings(scen):
            saving.append(dict(n=r["n"], scenario=scen, basis="hindsight", saving=r["settings_ratio"]))
    write_csv(SOURCE / "Figure_3a.csv", saving)
    write_csv(SOURCE / "Figure_3b.csv", ranks)
    rows = [dict(run_id=f"quench_pareto_n6/{i}", gamma=r["g"], h=r["h"], kind=r["kind"],
                 parameters=r["par"], circuits=r["summary"]["circuits"], mean_td=r["summary"]["mean_td"])
            for i, r in enumerate(load("quench_pareto_n6.pkl")["results"]) if r["h"] == 0.5]
    write_csv(SOURCE / "Supplementary_Figure_1.csv", rows)
    for scen, name in (("pulse", "Figure_3cdef.csv"), ("quench", "Figure_3ghij.csv")):
        rows = [dict(n=r["n"], kind="adaptive" if r["kind"] == "adaptive" else "fixed, Hamming", parameters=r["par"],
                     circuits=r["s"]["circuits"], mean_td=r["s"]["mean_td"])
                for r in records if r["scen"] == scen and not (r["kind"] == "fixed" and r["par"] <= 4)]
        rows += [dict(n=r["n"], kind="fixed, hindsight", parameters=r["R"] if "R" in r else r["par"],
                      circuits=r["summary"]["circuits"], mean_td=r["summary"]["mean_td"])
                 for r in hindsight_runs(scen)["fixed"]]
        write_csv(SOURCE / name, sorted(rows, key=lambda r: (r["n"], r["kind"], r["circuits"])))


def splitting_and_certificate():
    panels = {"rank-limited: Nl=6 XY, R=1": "a", "circuit-limited: Nl=1 X, adaptive R": "b"}
    rows = []
    for i, r in enumerate(load("splitting.pkl")["results"]):
        if r["name"] not in panels:
            continue
        rec = r["run"]["rec"]
        for t, d2, rank, leak in zip(rec["t"], rec["residual_opt"], rec["D2_rank"], rec["leak"]):
            rows.append(dict(run_id=f"splitting/{i}", panel=panels[r["name"]], t=t, D2=d2,
                             rank_part=rank, circuit_part=d2-rank, leakage_squared=leak**2))
    write_csv(SOURCE / "Figure_4.csv", rows)
    time_rows, comparisons = [], []
    for name in ("certificate_4_6", "certificate_8", "certificate_10"):
        for i, r in enumerate(load(name + ".pkl")["results"]):
            run_id = f"{name}/{i}"
            rec = r["run"]["rec"]
            error, bound = np.array(rec["trace_dist"]), np.array(rec["cert"])
            comparisons.append(dict(run_id=run_id, n=r["n"], scenario=r["scen"], kind=r["kind"],
                                    max_error_over_bound=np.max(error[bound > 0] / bound[bound > 0])))
            if r["n"] == 6 and r["kind"] == "adaptive":
                for t, td, b in zip(rec["t"], error, bound):
                    time_rows.append(dict(run_id=run_id, scenario=r["scen"], t=t, trace_distance=td,
                                          integrated_bound=b))
    write_csv(SOURCE / "Figure_5ab.csv", time_rows)
    write_csv(SOURCE / "Figure_5c.csv", comparisons)


def shot_allocation():
    data = load("shot_alloc_timeavg_n6.pkl")["rows"]
    write_csv(SOURCE / "Figure_6a.csv", [dict(t=r[0], rank_plotted=r[2], one_step_shot_saving=r[4]) for r in data])
    output = []
    for n in (6, 8):
        results = load(f"shot_alloc_v2_n{n}.pkl")["results"] + load(f"shot_alloc_clean_n{n}.pkl")["results"]
        points, noiseless = curves(results)
        for scheme, rows in points.items():
            for shots, mean, low, high, budget, count in rows:
                output.append(dict(n=n, scheme=scheme, nominal_shots=int(budget), seed_count=int(count),
                                   mean_allocated_shots=shots, mean_td=mean, seed_min_td=low,
                                   seed_max_td=high, noiseless_mean_td=noiseless))
    write_csv(SOURCE / "Figure_6bc.csv", output)


if __name__ == "__main__":
    export_records()
    identities_and_pulse()
    scaling_and_quench()
    splitting_and_certificate()
    shot_allocation()
