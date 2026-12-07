"""Time integration with fixed or adaptive rank (the protocol of the PhD proposal, Sec. 2 steps 1-3)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .ansatz import PauliGateAnsatz
from .cost import circuits_flux, circuits_per_eval, circuits_trace_L2, pauli_counts
from .engine import LowRankEngine, density_matrix
from .exact import fidelity_lowrank, trace_distance, von_neumann
from .models import OpenSystem
from .paulis import PauliSum, hamming


@dataclass
class AdaptiveConfig:
    # --- entropy scheduler (step 2) -------------------------------------
    check_every: int = 10           # slow checkpoint period (time steps)
    check_every_fast: int = 2       # fast period when entropy rises or eta > eta_fast
    eta_fast: float = 0.9
    use_entropy_scheduler: bool = True
    # --- addition (step 3) ----------------------------------------------
    use_leak_trigger: bool = True   # False -> entropy-only trigger (ablation / notebook-style policy)
    leak_rel_thresh: float = 1e-3   # trigger when Gamma_leak / tau > this (per unit time)
    add_min_frac: float = 0.05      # add c only if V_c >= add_min_frac * Gamma_leak
    max_add: int = 2                # max additions per checkpoint
    discovery: str = "pool"         # 'pool' (Hamming ball), 'exact' (all states), 'sample' (jump sampling)
    pool_radius0: int = 1
    pool_radius_max: int = 3
    pool_cover: float = 0.9         # expand pool if sum_pool V_c < pool_cover * Gamma_leak
    use_pool_expansion: bool = True
    sample_shots: int = 4000
    R_max: int = 10 ** 6
    balance_kappa: Optional[float] = None   # if set: add rank only when Gamma_leak >= kappa * D (residual norm)
    balance_resolve_z: Optional[float] = 3.0   # finite shots: apply the balance test only if D^2 is resolved
                                               # (two independent estimates, mean > z * |difference|/2)
    # --- removal ----------------------------------------------------------
    use_removal: bool = True
    remove_thresh: float = 1e-3     # lambda_x below this ...
    remove_budget: float = 1e-2     # ... and cumulative removed trace distance below this
    readd_factor: float = 2.0       # hysteresis: re-adding a removed state needs a larger flux ...
    readd_wait: int = 20            # ... and a minimum waiting time (steps)
    remove_window: Optional[float] = None   # if set: budget applies to weight removed within the last W time units
    inflow_guard: bool = True       # remove x only if its inflow flux keeps Gamma_leak/tau < leak_rel_thresh/readd_factor
    R_min: int = 1
    # --- circuit growth (residual splitting) -------------------------------
    grow_circuit: bool = False
    growth_pool: Optional[List[str]] = None
    growth_ratio: float = 4.0       # grow if D^2 > growth_ratio * Gamma_leak^2 ...
    growth_thresh: float = 1e-4     # ... and D^2 > growth_thresh
    max_gates: int = 10 ** 6


@dataclass
class RunResult:
    rec: Dict[str, list]
    events: List[dict]
    basis: List[int]
    alpha: np.ndarray
    theta: np.ndarray
    ansatz: PauliGateAnsatz
    wall: float

    def arr(self, key):
        return np.array(self.rec[key])


def hamming_ball(S: Sequence[int], n: int, d: int) -> List[int]:
    Sset = set(S)
    out = set()
    frontier = set(S)
    for _ in range(d):
        new = set()
        for s in frontier:
            for j in range(n):
                c = s ^ (1 << j)
                if c not in Sset and c not in out:
                    new.add(c)
        out |= new
        frontier = new
    return sorted(out)


def run(model: OpenSystem, ansatz: PauliGateAnsatz, basis: Sequence[int], alpha: Sequence[float],
        theta: Sequence[float], T: float, dt: float, adaptive: Optional[AdaptiveConfig] = None,
        observables: Optional[Dict[str, PauliSum]] = None,
        exact: Optional[Callable[[float], np.ndarray]] = None,
        solver: str = "smooth", solver_kw: Optional[dict] = None, trace_mode: str = "free",
        record_every: int = 1, metrics_every: int = 1, seed: int = 0, verbose: bool = False,
        shot_estimator=None, integrator: str = "rk4", always_diagnostics: bool = True,
        dtheta_max: Optional[float] = None, max_halvings: int = 6,
        record_weights: bool = False, compute_certificate: bool = True,
        derivative_batch_size: Optional[int] = None) -> RunResult:
    """Integrate the low-rank McLachlan equations with RK4 (structure frozen inside a step).

    ``exact(t)`` returns the normalised exact density matrix at time t (for metrics only).
    ``shot_estimator`` (optional) replaces exact M, V by noisy primitive estimates (see primitives.py).
    """
    rng = np.random.default_rng(seed)
    ansatz = ansatz.copy()
    basis = list(basis)
    alpha = np.array(alpha, dtype=float)
    theta = np.array(theta, dtype=float)
    eng = LowRankEngine(model, ansatz, solver=solver, solver_kw=solver_kw, trace_mode=trace_mode,
                        derivative_batch_size=derivative_batch_size)
    if shot_estimator is not None:
        shot_estimator.bind(eng, rng)
    pc = pauli_counts(model)
    observables = observables or {}
    n = model.n
    cfg = adaptive

    rec = {k: [] for k in ["t", "R", "Ra", "tau", "S", "eta", "leak", "residual", "residual_opt",
                           "D2_rank", "trL2", "circuits", "N_theta", "trace_dist", "infidelity",
                           "S_exact", "purity", "purity_exact", "err_bound", "condM", "condM_eff",
                           "metric_cut", "metric_retained", "r1", "cert", "cert_hw", "clip_mass", "clip_stage_mass", "weights"]}
    for k in observables:
        rec[k] = []
        rec[k + "_exact"] = []
    events: List[dict] = []
    removed_at: Dict[int, int] = {}
    removed_total = 0.0
    circuits = 0
    err_bound = 0.0
    cert_B = 0.0          # int ||r||_1 dt + removed weight   (trace-norm certificate, unnormalised)
    cert_B_hw = 0.0       # same with ||r||_1 <= sqrt(rank) * D  (hardware-computable)
    clip_cum = 0.0          # accepted positivity-projection corrections; each costs its l1 weight exactly
    clip_stage_cum = 0.0    # RK stage projections (diagnostic only; not a state discontinuity)
    r1_now = np.nan
    r1_prev = r1_hw_prev = np.nan
    S_prev = 0.0
    last_check = -10 ** 9
    nsteps = int(round(T / dt))
    n_sub = 0
    t0 = time.perf_counter()

    def f_eval(b, a, th, t, **kw):
        nonlocal circuits
        Ra = int(np.sum(a > 0))
        circuits += circuits_per_eval(ansatz.num_parameters, len(b), Ra, pc)
        if shot_estimator is not None:
            return shot_estimator.evaluate(b, a, th, t, **kw)
        return eng.evaluate(b, a, th, t, **kw)

    for step in range(nsteps + 1):
        t = step * dt
        lam = alpha / alpha.sum()
        S_now = von_neumann(lam)
        R = len(basis)
        eta = S_now / np.log(R) if R > 1 else 0.0

        # ---------------- checkpoint scheduling (entropy scheduler) -------------------
        is_check = False
        if cfg is not None:
            fast = cfg.use_entropy_scheduler and (S_now > S_prev + 1e-12 or eta > cfg.eta_fast)
            period = cfg.check_every_fast if fast else cfg.check_every
            is_check = (step - last_check) >= period
        want_diag = always_diagnostics or is_check
        ev = f_eval(basis, alpha, theta, t, residual=want_diag, flux=want_diag)
        if is_check:
            circuits += circuits_trace_L2(int(np.sum(alpha > 0)), pc)

        # ---------------- adaptive rank / circuit update -------------------------------
        changed = False
        if is_check and step < nsteps:
            last_check = step
            tau = alpha.sum()
            leak = -float(np.sum(ev.V_alpha))
            # ---- removal ----
            if cfg.use_removal:
                order = np.argsort(lam)
                remaining = len(basis)
                src = shot_estimator if shot_estimator is not None else eng
                inflow = src.inflow_members(basis, alpha, theta, ev.extras["Psi_act"], ev.extras["a_act"],
                                            ev.extras["cache"]) if cfg.inflow_guard else np.zeros(len(basis))
                circuits += circuits_flux(len(basis), int(np.sum(alpha > 0)), pc) if cfg.inflow_guard else 0
                leak_budget = cfg.leak_rel_thresh * tau / cfg.readd_factor - leak
                if cfg.remove_window is not None:
                    removed_total = sum(e["weight"] for e in events
                                        if e["kind"] == "remove" and e["t"] > t - cfg.remove_window)
                for i in order:
                    if remaining <= cfg.R_min:
                        break
                    x = basis[i]
                    guard_ok = (not cfg.inflow_guard) or inflow[i] <= leak_budget
                    if lam[i] < cfg.remove_thresh and ev.alpha_dot[i] <= 0 and guard_ok and \
                            removed_total + lam[i] <= cfg.remove_budget:
                        leak_budget -= inflow[i]
                        removed_total += lam[i]
                        cert_B += alpha[i]
                        cert_B_hw += alpha[i]
                        removed_at[x] = step
                        events.append(dict(t=t, kind="remove", state=x, weight=float(lam[i])))
                        basis[i] = None
                        remaining -= 1
                        changed = True
                if changed:
                    keep = [i for i, b in enumerate(basis) if b is not None]
                    basis = [basis[i] for i in keep]
                    alpha = alpha[keep]
            # ---- addition ----
            trigger = False
            if cfg.use_leak_trigger:
                trigger = leak / tau > cfg.leak_rel_thresh
                if trigger and cfg.balance_kappa is not None:
                    D2 = ev.residual_opt
                    if shot_estimator is not None and cfg.balance_resolve_z is not None:
                        # D^2 is a difference of O(1) noisy quantities: only use it when it is resolved
                        ev2 = f_eval(basis, alpha, theta, t, residual=True, flux=False)
                        d1, d2 = ev.residual_opt, ev2.residual_opt
                        mean, sig = 0.5 * (d1 + d2), 0.5 * abs(d1 - d2)
                        if not (mean > 0 and mean > cfg.balance_resolve_z * sig):
                            D2 = None
                            events.append(dict(t=t, kind="balance_unresolved", D2=float(mean), sigma=float(sig)))
                        else:
                            D2 = mean
                    if D2 is not None:
                        trigger = leak >= cfg.balance_kappa * np.sqrt(max(D2, 0.0))
            else:
                trigger = S_now > S_prev + 1e-9 or eta > cfg.eta_fast
            if trigger and len(basis) < cfg.R_max:
                if changed:   # recompute fluxes for the reduced set
                    ev = f_eval(basis, alpha, theta, t, residual=True, flux=True)
                    leak = -float(np.sum(ev.V_alpha))
                fl = ev.flux
                Ra = int(np.sum(alpha > 0))
                if cfg.discovery == "exact":
                    cand = [c for c in range(1 << n) if c not in set(basis)]
                    scores = {c: fl[c] for c in cand}
                elif cfg.discovery == "pool":
                    d = cfg.pool_radius0
                    while True:
                        pool = hamming_ball(basis, n, d)
                        circuits += circuits_flux(len(pool), Ra, pc)
                        scores = {c: fl[c] for c in pool}
                        cover = sum(scores.values())
                        if (not cfg.use_pool_expansion) or cover >= cfg.pool_cover * leak or d >= cfg.pool_radius_max:
                            break
                        d += 1
                    events.append(dict(t=t, kind="pool", radius=d, size=len(pool),
                                       cover=float(cover / max(leak, 1e-300))))
                elif cfg.discovery == "sample":
                    p = fl.copy()
                    Z = p.sum()
                    scores = {}
                    if Z > 0:
                        counts = rng.multinomial(cfg.sample_shots, p / Z)
                        scores = {int(c): Z * counts[c] / cfg.sample_shots for c in np.nonzero(counts)[0]}
                    circuits += Ra * len(model.jumps)       # one sampling circuit per (component, jump)
                else:
                    raise ValueError(cfg.discovery)
                ranked = sorted(scores.items(), key=lambda kv: -kv[1])
                added = 0
                for c, v in ranked:
                    if added >= cfg.max_add or len(basis) >= cfg.R_max:
                        break
                    thr = cfg.add_min_frac * leak
                    if c in removed_at:
                        if step - removed_at[c] < cfg.readd_wait:
                            continue
                        thr *= cfg.readd_factor
                    if v < thr or v <= 0:
                        break
                    basis.append(int(c))
                    alpha = np.append(alpha, 0.0)
                    added += 1
                    changed = True
                    events.append(dict(t=t, kind="add", state=int(c), flux=float(v),
                                       leak=float(leak), D2=float(ev.residual)))
            # ---- circuit growth from the residual splitting ----
            if cfg.grow_circuit and shot_estimator is None and ansatz.num_parameters < cfg.max_gates:
                D2 = ev.residual_opt
                if D2 > cfg.growth_thresh and D2 > cfg.growth_ratio * leak ** 2:
                    if changed:
                        ev = f_eval(basis, alpha, theta, t, residual=True, flux=False)
                    pool = cfg.growth_pool
                    sc = eng.growth_scores(ev, theta, pool)
                    circuits += 2 * len(pool) * (ansatz.num_parameters + 2) * int(np.sum(alpha > 0)) ** 2
                    j = int(np.argmax(sc))
                    if sc[j] > 0:
                        ansatz.append(pool[j], "grow")
                        eng.ansatz = ansatz
                        theta = np.append(theta, 0.0)
                        changed = True
                        events.append(dict(t=t, kind="grow", gate=pool[j], gain=float(sc[j]), D2=float(D2)))
            if changed:
                ev = f_eval(basis, alpha, theta, t, residual=True, flux=True)
            # Reference-free checkpoint diagnostics used by scalability studies.
            Ra_ck = int(np.sum(alpha > 0))
            nu_ck = min(1 << n, len(basis) + (len(model.jumps) + 2) * Ra_ck)
            D2_ck = float(ev.residual) if ev.residual is not None else np.nan
            events.append(dict(t=t, kind="checkpoint", R=len(basis), Ra=Ra_ck, tau=float(np.sum(alpha)),
                               leak=float(-np.sum(ev.V_alpha)), D2=D2_ck, nu=int(nu_ck),
                               r1_surrogate=float(np.sqrt(nu_ck * max(D2_ck, 0.0))) if np.isfinite(D2_ck) else np.nan,
                               circuits=int(circuits)))
        S_prev = S_now

        # ---------------- certificate: ||r||_1 of the step that is about to be taken ----------
        if compute_certificate and ev.residual is not None and shot_estimator is None:
            from .engine import residual_trace_norm
            r1_now, r2_now, rb = residual_trace_norm(eng, ev, basis, alpha)
            # Figure 5 uses the original column count, including repeated active columns.
            plotted_rank = min(1 << n, len(basis) + (len(model.jumps) + 3) * np.count_nonzero(alpha > 0))
            r1_hw = np.sqrt(plotted_rank) * np.sqrt(max(ev.residual, 0.0))
        else:
            r1_now, r1_hw = np.nan, np.nan
        if step > 0 and not np.isnan(r1_now) and not np.isnan(r1_prev):
            cert_B += 0.5 * (r1_prev + r1_now) * dt          # trapezoidal rule (left Riemann under-counts
            cert_B_hw += 0.5 * (r1_hw_prev + r1_hw) * dt     # when r grows from zero)
        r1_prev, r1_hw_prev = r1_now, r1_hw

        # ---------------- record --------------------------------------------------------
        lam = alpha / alpha.sum()
        if step % record_every == 0 or step == nsteps:
            rec["t"].append(t)
            rec["R"].append(len(basis))
            rec["Ra"].append(int(np.sum(alpha > 0)))
            rec["tau"].append(float(alpha.sum()))
            S_cur = von_neumann(lam)
            rec["S"].append(S_cur)
            rec["eta"].append(S_cur / np.log(len(basis)) if len(basis) > 1 else 0.0)
            rec["leak"].append(-float(np.sum(ev.V_alpha)))
            rec["residual"].append(ev.residual)
            rec["residual_opt"].append(ev.residual_opt)
            rec["trL2"].append(ev.trL2)
            rec["D2_rank"].append(float(np.sum(ev.flux ** 2)) if ev.flux is not None else np.nan)
            if ev.residual is None:
                rec["residual"][-1] = rec["residual_opt"][-1] = rec["trL2"][-1] = np.nan
            rec["circuits"].append(circuits)
            rec["N_theta"].append(ansatz.num_parameters)
            rec["purity"].append(float(np.sum(lam ** 2)))
            rec["err_bound"].append(err_bound)
            rec["r1"].append(r1_now)
            rec["weights"].append({int(b): float(l) for b, l in zip(basis, lam)} if record_weights else None)
            rec["cert"].append(cert_B / float(alpha.sum()))
            rec["cert_hw"].append(cert_B_hw / float(alpha.sum()))
            rec["clip_mass"].append(clip_cum)
            rec["clip_stage_mass"].append(clip_stage_cum)
            ev_s = np.linalg.eigvalsh(0.5 * (ev.M + ev.M.T)) if ev.M.size else np.array([1.0])
            rec["condM"].append(float(ev_s[-1] / max(ev_s[0], 1e-300)) if ev_s.size else np.nan)
            # Regularisation-aware metric diagnostics.  For the smooth solver, report
            # the condition number of eigenvalues above its spectral scale lambda_2;
            # this is much more informative than the raw singular/indefinite cond(M).
            if ev_s.size:
                smax_abs = float(max(np.max(np.abs(ev_s)), 1e-300))
                if solver == "smooth":
                    ac = float((solver_kw or {}).get("ac", 1e-6))
                    rc = float((solver_kw or {}).get("rc", 1e-6))
                    cut = max(ac, rc * smax_abs)
                    kept = ev_s[ev_s > cut]
                    ceff = float(np.max(kept) / np.min(kept)) if kept.size else np.inf
                elif solver == "cutoff":
                    cut = float((solver_kw or {}).get("rcond", 1e-6)) * smax_abs
                    kept = ev_s[ev_s > cut]
                    ceff = float(np.max(kept) / np.min(kept)) if kept.size else np.inf
                elif solver in ("tikhonov", "shift"):
                    cut = float((solver_kw or {}).get("lam", 1e-3))
                    posmin = max(float(np.min(ev_s)), 0.0)
                    ceff = float((float(np.max(ev_s)) + cut) / (posmin + cut))
                    kept = ev_s
                else:
                    cut = np.nan
                    kept = ev_s[ev_s > 0]
                    ceff = float(np.max(kept) / np.min(kept)) if kept.size else np.inf
                rec["condM_eff"].append(ceff)
                rec["metric_cut"].append(float(cut))
                rec["metric_retained"].append(int(kept.size))
            else:
                rec["condM_eff"].append(np.nan); rec["metric_cut"].append(np.nan); rec["metric_retained"].append(0)
            for k, op in observables.items():
                rec[k].append(eng.expectation(ev, alpha, op))
            if exact is not None and step % metrics_every == 0:
                rho = exact(t)
                sig = density_matrix(ev.Psi, alpha)
                rec["trace_dist"].append(trace_distance(rho, sig))
                rec["infidelity"].append(1.0 - fidelity_lowrank(rho, ev.Psi, lam))
                w = np.clip(np.linalg.eigvalsh(rho), 0, None)
                rec["S_exact"].append(von_neumann(w))
                rec["purity_exact"].append(float(np.sum(w ** 2)))
                for k, op in observables.items():
                    rec[k + "_exact"].append(float(np.real(np.trace(rho @ op.to_dense()))))
            else:
                for key in ["trace_dist", "infidelity", "S_exact", "purity_exact"]:
                    rec[key].append(np.nan)
                for k in observables:
                    rec[k + "_exact"].append(np.nan)
        if verbose and step % max(1, nsteps // 20) == 0:
            msg = f"t={t:6.3f} R={len(basis):3d} Nth={ansatz.num_parameters:4d} S={S_now:.4f} " \
                  f"leak={-np.sum(ev.V_alpha):.2e} D2={(ev.residual if ev.residual is not None else np.nan):.2e}"
            if exact is not None and rec["infidelity"] and not np.isnan(rec["infidelity"][-1]):
                msg += f" 1-F={rec['infidelity'][-1]:.2e}"
            print(msg, flush=True)
        if step == nsteps:
            break

        # ---------------- RK4 step (basis and circuit frozen) ------------------------------
        if ev.residual is not None:
            err_bound += np.sqrt(max(ev.residual, 0.0)) * dt

        def _clip_with_cost(x):
            """Project weights to the nonnegative orthant and return the exact l1 correction.

            For the orthogonal mixture components used here, changing weights by ``dx`` changes
            the unnormalised density operator by trace norm ``sum(abs(dx))``.
            """
            y = np.clip(x, 0.0, None)
            return y, float(np.sum(np.abs(y - x)))

        def rk_step(a0, th0, tt, h, first):
            k1a, k1t = first.alpha_dot, first.theta_dot
            stage_cost = 0.0
            if integrator == "euler":
                raw = a0 + h * k1a
                a1, final_cost = _clip_with_cost(raw)
                return a1, th0 + h * k1t, final_cost, stage_cost
            a2, c = _clip_with_cost(a0 + 0.5 * h * k1a); stage_cost += c
            e2 = f_eval(basis, a2, th0 + 0.5 * h * k1t, tt + 0.5 * h)
            a3, c = _clip_with_cost(a0 + 0.5 * h * e2.alpha_dot); stage_cost += c
            e3 = f_eval(basis, a3, th0 + 0.5 * h * e2.theta_dot, tt + 0.5 * h)
            a4, c = _clip_with_cost(a0 + h * e3.alpha_dot); stage_cost += c
            e4 = f_eval(basis, a4, th0 + h * e3.theta_dot, tt + h)
            raw = a0 + h / 6 * (k1a + 2 * e2.alpha_dot + 2 * e3.alpha_dot + e4.alpha_dot)
            t1 = th0 + h / 6 * (k1t + 2 * e2.theta_dot + 2 * e3.theta_dot + e4.theta_dot)
            a1, final_cost = _clip_with_cost(raw)
            return a1, t1, final_cost, stage_cost

        def advance(a0, th0, tt, h, first, depth):
            """Trust region in parameter space: halve the step while max|d theta| > dtheta_max.

            Returns accepted endpoint plus positivity-projection costs. Costs from rejected trial
            steps are discarded; accepted endpoint projection costs are certificate contributions.
            RK-stage projection cost is recorded separately as an integration diagnostic.
            """
            nonlocal n_sub
            a1, t1, c_final, c_stage = rk_step(a0, th0, tt, h, first)
            if dtheta_max is None or depth >= max_halvings or np.max(np.abs(t1 - th0)) <= dtheta_max:
                return a1, t1, c_final, c_stage
            n_sub += 1
            am, tm, c1f, c1s = advance(a0, th0, tt, 0.5 * h, first, depth + 1)
            mid = f_eval(basis, am, tm, tt + 0.5 * h)
            a2, t2, c2f, c2s = advance(am, tm, tt + 0.5 * h, 0.5 * h, mid, depth + 1)
            return a2, t2, c1f + c2f, c1s + c2s

        alpha, theta, clip_final, clip_stage = advance(alpha, theta, t, dt, ev, 0)
        if clip_final > 0.0:
            clip_cum += clip_final
            cert_B += clip_final
            cert_B_hw += clip_final
            events.append(dict(t=t + dt, kind="positivity_projection", weight=float(clip_final)))
        if clip_stage > 0.0:
            clip_stage_cum += clip_stage
            events.append(dict(t=t + dt, kind="rk_stage_projection", weight=float(clip_stage)))

    events.append(dict(t=T, kind="stats", substeps=n_sub))
    return RunResult(rec=rec, events=events, basis=basis, alpha=alpha, theta=theta, ansatz=ansatz,
                     wall=time.perf_counter() - t0)
