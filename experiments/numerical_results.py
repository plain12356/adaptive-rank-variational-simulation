"""Reduce the benchmark records to Supplementary Tables 1-6 and the numbers quoted in the text (JSON)."""
import json
from pathlib import Path
import numpy as np
from common import DATA, FIGS, load
from make_figures import scaling_table, matched_fixed_cost, hindsight_savings
from shot_costs import summary as shot_summary
from hilbert_schmidt import result as hs_result


def pulse_tables():
    runs = scaling_table()
    hindsight = load("hindsight.pkl")
    hsave = {r["n"]:r["settings_ratio"] for r in hindsight_savings()}
    ranks, costs = [], []
    for n in (4, 6, 8, 10):
        pulse = [r for r in runs if r["scen"] == "pulse" and r["n"] == n]
        fixed = [r for r in pulse if r["kind"] == "fixed"]
        adapt = next(r for r in pulse if r["kind"] == "adaptive" and
                     r["par"] == dict(leak_rel_thresh=.003, balance_kappa=.3))
        s = adapt["s"]
        ranks.append(dict(n=n, oracle_peak=max(r["orc"] for r in pulse), mean_R=s["R_mean"],
                          peak_R=s["R_max"], fixed_Hamming_range=[min(r["par"] for r in fixed),
                                                                   max(r["par"] for r in fixed)]))
        pick = {s["R_max"]//2, 3*s["R_max"]//4, s["R_max"]}
        benchmarks = sorted((r for r in hindsight["fixed"] if r["n"] == n and r["R"] in pick),
                            key=lambda r: r["R"])
        costs.append(dict(n=n, adaptive_mean_TD=s["mean_td"], adaptive_settings=s["circuits"],
                          hindsight_R=[r["R"] for r in benchmarks],
                          hindsight_mean_TD=[r["summary"]["mean_td"] for r in benchmarks],
                          saving_hindsight=hsave[n],
                          saving_Hamming=matched_fixed_cost(fixed,s["mean_td"])[0]/s["circuits"]))
    return ranks, costs


def lattice_row(name, r):
    s = r["summary"]
    return dict(budget=name, mean_TD=s["mean_td"], max_infidelity=s["max_infid"],
                settings=s["circuits"], final_R=int(r["run"]["rec"]["R"][-1]))


def pulse_time_steps():
    """Endpoint separation of fixed-R=n+1 pulse trajectories integrated at two RK4 step sizes."""
    from common import (chain_edges, dissipative_tfim, hamming_ordered_basis, layered_ansatz, run)
    from adaptive_lrqte import density_matrix, pulse
    from adaptive_lrqte.exact import trace_distance
    rows = []
    for n in (4, 6):
        model = dissipative_tfim(n, h=pulse(.75, 0., 2.), J=1., gamma=1.)
        ansatz = layered_ansatz(n, chain_edges(n), 4, single=("X", "Y"))
        basis = hamming_ordered_basis(n, (1 << n)-1, n+1)
        initial = np.zeros(len(basis))
        initial[0] = 1.
        states = []
        for dt in (.02, .005):
            result = run(model, ansatz, basis, initial.copy(), np.zeros(ansatz.num_parameters),
                         4., dt, solver_kw=dict(ac=1e-6, rc=1e-6),
                         always_diagnostics=False, compute_certificate=False)
            psi = ansatz.states(result.theta, result.basis)
            states.append(density_matrix(psi, result.alpha))
        rows.append(dict(n=n, Jt=4., dt=[.02, .005], trace_distance=trace_distance(*states)))
    return rows


def pulse_results():
    rows = []
    for r in load("pulse_n6.pkl")["results"]:
        rec = r["run"]["rec"]
        rows.append(dict(kind=r["kind"], parameters=r["par"], summary=r["summary"],
                         final_support=int(rec["R"][-1]), final_trace=float(rec["tau"][-1])))
    return rows


def split_results():
    rows = []
    for r in load("splitting.pkl")["results"]:
        if r["name"] not in ("rank-limited: Nl=6 XY, R=1", "circuit-limited: Nl=1 X, adaptive R"):
            continue
        rec = r["run"]["rec"]
        rank = np.array(rec["D2_rank"])
        circuit = np.array(rec["residual_opt"])-rank
        use = (np.array(rec["t"])>0) & (rank>0)
        ratio = circuit[use]/rank[use]
        rows.append(dict(scenario=r["name"], median_circuit_over_rank=float(np.median(ratio)),
                         minimum=float(ratio.min()), maximum=float(ratio.max())))
    return rows


def reduce_records():
    ranks, costs = pulse_tables()
    lattice = load("santos3x3.pkl")["results"]
    fixed = next(r for r in lattice if r["kind"]=="fixed" and tuple(r["single"])==("X","Y"))
    budgets = [lattice_row("fixed R=10", fixed)]
    budgets += [lattice_row(r["name"], r) for r in load("removal_fix_3x3.pkl")["results"]]
    variants = {}
    for r in load("ablation_n6.pkl")["results"]:
        if r["name"] == "no pool expansion":
            continue
        s = r["summary"]
        variants.setdefault(r["name"], {})[r["scen"]] = dict(mean_TD=s["mean_td"], settings=s["circuits"])
    shots = shot_summary()
    cert = []
    for file in ("certificate_4_6.pkl", "certificate_8.pkl"):
        for row in load(file)["results"]:
            rec = row["run"]["rec"]
            error, bound, surrogate = (np.asarray(rec[k]) for k in ("trace_dist","cert","cert_hw"))
            mask = bound > 0
            above = error > 1e-4
            cert.append(dict(n=row["n"], scenario=row["scen"], kind=row["kind"], points=len(error),
                             max_error_over_bound=float(np.max(error[mask]/bound[mask])),
                             median_bound_over_error=float(np.median(bound[above]/error[above])),
                             median_surrogate_over_error=float(np.median(surrogate[above]/error[above]))))
    identity = load("validation.pkl")
    discrepancies = {}
    for kind in ("add", "leak", "split", "remove"):
        errors = [abs(r["lhs"]-r["rhs"]) for r in identity if r["kind"]==kind]
        discrepancies[kind] = dict(samples=len(errors), max_absolute_deviation=float(max(errors)))
    grid = load("shot_alloc_timeavg_n6.pkl")
    t = np.array([r[0] for r in grid["rows"]])
    gain = np.array([r[4] for r in grid["rows"]])
    shot_quench = []
    rows = load("shots_v2.pkl")["results"]
    for kind in ("fixed", "adaptive"):
        for budget in (2000, 10000, 100000, None):
            subset = [r for r in rows if r["kind"]==kind and r["shots"]==budget]
            shot_quench.append(dict(kind=kind, shots=budget, seeds=len(subset),
                                    mean_TD=np.mean([r["summary"]["mean_td"] for r in subset]),
                                    mean_settings=np.mean([r["summary"]["circuits"] for r in subset])))
    one_step = load("shot_alloc_n6.pkl")["results"]
    optional = {}
    if (Path(DATA)/"rate_equation.pkl").exists():
        rate = load("rate_equation.pkl")
        optional["rate_equation"] = dict(instances=len(rate),
                                         max_absolute_deviation=max(r["max_abs_deviation"] for r in rate))
    if (Path(DATA)/"hadamard_tests.pkl").exists():
        optional["hadamard_test_circuits"] = load("hadamard_tests.pkl")
    return dict(**optional, supplementary_table_1=ranks, supplementary_table_2=costs,
                supplementary_table_3=budgets, supplementary_table_4=variants,
                supplementary_table_5=shots["matched_shots"], supplementary_table_6=shots["relative_targets"],
                rank_identities=discrepancies, six_qubit_pulse=pulse_results(), residual_split=split_results(),
                pulse_step_refinement=pulse_time_steps(), certificate_runs=cert, four_qubit_quench=shot_quench,
                one_step_time_average=np.trapezoid(gain,t)/(t[-1]-t[0]),
                one_step_estimator=grid.get("method",""),
                one_step_budget_sweeps=[{k:r[k] for k in ("t","R","E","pred_gain","curves")} for r in one_step],
                lattice_comparisons=[lattice_row(str((r["single"],r["kind"])),r) for r in lattice],
                four_qubit_shot_ledger=json.loads((Path(DATA)/"shot_ledger_n4.json").read_text()),
                hilbert_schmidt=hs_result())


if __name__ == "__main__":
    output = Path(FIGS).parent / "numerical_results.json"
    output.write_text(json.dumps(reduce_records(), indent=2, allow_nan=False)+"\n")
    print(output)
