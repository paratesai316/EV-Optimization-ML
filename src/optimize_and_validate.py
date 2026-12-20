"""
Multi-objective EV design optimization with performance and range constraints.

WHY THIS EXISTS (read before changing this file)
----------------------------------------------------------------------
A pure "minimize energy consumption" optimization over this design space
has no genuine trade-off to resolve: lower mass, lower drag, lower rolling
resistance and higher regen efficiency are *always* better for energy use,
so the optimizer walks to the same box corner for every driving cycle.
Three ingredients make it a real design problem:

  1. COST OBJECTIVE: weighted-sum scalarization
         objective(x) = energy_100km(x) + lambda * relative_cost(x)
     swept over LAMBDA_SWEEP to trace an approximate Pareto frontier.
     lambda = 0 is the pure energy-minimizing baseline.

  2. PERFORMANCE CONSTRAINT: power-to-weight rho_pw = P_max / M_veh must be
     at least gamma_min (vehicle_design.MIN_POWER_TO_WEIGHT_KW_PER_KG),
     following Ramakrishnan, Mastinu & Gobbi (2019).

  3. RANGE CONSTRAINT: estimated range must be at least REQUIRED_RANGE_KM
     (250 km, Table 3 of the same paper). Without it battery capacity only
     adds mass and cost, so every design collapses to the smallest allowed
     battery.

HOW A CASE IS SOLVED (solve_case)
----------------------------------------------------------------------
  * Differential evolution (gradient-free, population based) is run from
    several seeds on the ML surrogate; the whole population is scored in one
    batched surrogate call (vectorized=True). The best feasible seed is kept
    and `seed_spread_pct` reports how much the seeds disagree.
  * The chosen design is re-simulated with the physics engine.
  * Physics-based correction loop: if the design fails the physics range
    check (or, in pure-surrogate mode with polish off, if the surrogate's
    error exceeds ERROR_TRIGGER_PCT), the surrogate's energy is rescaled to
    match physics at that design and the case is re-optimized (up to
    MAX_CORRECTION_ROUNDS times). It stops early when a round no longer cuts
    the error by 30%, because a single scale factor cannot fix an error in the
    surrogate's shape. With polish on, error alone does not trigger it: the
    final design is physics-optimized anyway, and keeping the first
    surrogate answer makes `surrogate_only_gap_pct` an honest measure of the
    surrogate.
  * Physics-verified selection: every candidate design produced along the
    way is scored with the physics engine, and the one with the lowest true
    objective (physics energy + lambda * cost) that satisfies both
    constraints under physics is returned. The loop can therefore never make
    a result worse than the first surrogate-only answer.
  * Because feasibility is verified with physics, the range safety margin
    can be small (RANGE_SAFETY_MARGIN = 0.5%) instead of the 2% that was
    previously needed to absorb surrogate error. The smaller margin removes
    most of the battery over-sizing seen before.

  * Motor trim (trim_motor): the surrogate cannot resolve the small effect of
    motor size on energy, so its optimum drifts to oversized motors. The motor
    is shrunk to the smallest size that still meets the power-to-weight floor
    (never worse in energy or cost; verified with physics before it is kept).
  * Physics polish (physics_polish): a short local constrained search with the
    physics engine, started from BOTH the surrogate's optimum and an
    independent efficiency-corner design (best result kept; `polish_start`
    says which won), removes the residual surrogate error. It is accepted only
    if feasible under physics
    and strictly better. `physics_objective_before_polish` and
    `polish_gain_pct` record the surrogate-only result so its optimality gap
    can be reported; use --no-polish / --no-trim for the pure surrogate answer.

If surrogate error at the optimum is still large, use refine_surrogate.py,
which adds training data around the optimized designs and retrains.
----------------------------------------------------------------------
"""

import argparse
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, NonlinearConstraint, brentq, minimize
from fastsim_engine import FastSimPhysicsEngine, USABLE_BATTERY_FRACTION
from vehicle_design import (
    BOUNDS, COL_NAMES, PARAM_RANGES, estimate_relative_cost,
    compute_total_mass_kg, power_to_weight_kw_per_kg, estimate_range_km,
    compute_battery_mass_kg, compute_motor_mass_kg, FIXED_PAYLOAD_MASS_KG,
    MIN_POWER_TO_WEIGHT_KW_PER_KG,   # gamma_min (single source of truth)
    REQUIRED_RANGE_KM,               # 250 km (single source of truth)
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = "best_ev_surrogate.pkl"
SEEDS = [42, 43, 44]

# Dense between 0 and 2e-3 where the energy/cost trade-off actually happens.
# The efficient end needs a fine grid: below a cycle-dependent threshold the
# optimum is the all-corner design (identical for every smaller lambda), and just
# above it the lightweighting optimum moves quickly (glider ~700 -> ~830 kg
# between 6e-5 and 1.5e-4). The threshold is below 6e-5 for highway and mixed
# and between 6e-5 and 8e-5 for city, so 6e-5 and 7e-5 are both kept; any
# resulting duplicate is labelled in `duplicate_of_lower_lambda`.
LAMBDA_SWEEP = [0.0, 6e-5, 7e-5, 8e-5, 1e-4, 1.5e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3]

DE_MAXITER = 600
DE_POPSIZE = 25
DE_TOL = 1e-3          # tight enough for insensitive variables to settle
POLISH = False         # DE's final local polish: ~80% of runtime for ~0.05% gain

# Small because feasibility is verified with physics (see module docstring).
RANGE_SAFETY_MARGIN = 0.005

# Physics-based correction loop
MAX_CORRECTION_ROUNDS = 3
# With physics polish ON the final design no longer depends on the surrogate's
# error, so re-optimizing because of error alone only costs time. The error
# trigger is therefore used only in pure-surrogate mode (polish off); a physics
# RANGE failure always triggers a correction.
ERROR_TRIGGER_PCT = 2.0
SCALE_CONVERGED_TOL = 0.002
# A multiplicative correction cannot fix a surrogate error in SHAPE, so stop as
# soon as a correction round no longer cuts the error by at least 30%.
CORRECTION_MIN_IMPROVEMENT = 0.7

# Post-processing stages (both can be switched off with --no-trim / --no-polish
# to report the pure surrogate-only result)
APPLY_MOTOR_TRIM = True
APPLY_PHYSICS_POLISH = True

# Feasibility tolerances
P2W_TOL = 1e-6
RANGE_TOL_KM = 1e-3


@dataclass
class ConstraintSpec:
    """Constraint levels. Overridden by sensitivity_analysis.py."""
    gamma_min: float = MIN_POWER_TO_WEIGHT_KW_PER_KG
    required_range_km: float = REQUIRED_RANGE_KM
    range_margin: float = RANGE_SAFETY_MARGIN

    @property
    def range_target(self):
        return self.required_range_km * (1.0 + self.range_margin)


# ---------------------------------------------------------------------------
# Surrogate evaluation (batched, with a one-entry cache so the objective and
# the range constraint do not each pay for a separate prediction)
# ---------------------------------------------------------------------------
class SurrogateEvaluator:
    def __init__(self, surrogate_model, cycle_name, energy_scale=1.0):
        self.surrogate_model = surrogate_model
        self.cycle_name = cycle_name
        self.energy_scale = energy_scale   # physics-correction factor (1.0 = raw surrogate)
        self._key = None
        self._energy = None

    def energy(self, X):
        """X: (N, 7) design matrix in COL_NAMES order -> (N,) kWh/100km
        (multiplied by energy_scale, which is 1.0 unless a correction is active)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        key = X.tobytes()
        if key != self._key:
            df = pd.DataFrame(X, columns=COL_NAMES)
            df['driving_cycle'] = self.cycle_name
            self._energy = self.energy_scale * np.asarray(self.surrogate_model.predict(df), dtype=float)
            self._key = key
        return self._energy


def _to_matrix(x):
    """SciPy passes (S, N) in vectorized mode and (S,) otherwise."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x[None, :], True
    return x.T, False


class ScalarizedObjective:
    """energy + lambda * cost"""
    def __init__(self, evaluator, lam):
        self.evaluator = evaluator
        self.lam = lam

    def __call__(self, x):
        X, single = _to_matrix(x)
        value = self.evaluator.energy(X) + self.lam * estimate_relative_cost(*X.T)
        return float(value[0]) if single else value


class ConstraintFn:
    """Returns [power_to_weight, estimated_range_km]."""
    def __init__(self, evaluator):
        self.evaluator = evaluator

    def __call__(self, x):
        X, single = _to_matrix(x)
        base_glider_mass, battery_kwh, motor_kw = X[:, 0], X[:, 1], X[:, 2]
        total_mass = compute_total_mass_kg(base_glider_mass, battery_kwh, motor_kw)
        p2w = power_to_weight_kw_per_kg(motor_kw, total_mass)
        rng = estimate_range_km(battery_kwh, self.evaluator.energy(X), USABLE_BATTERY_FRACTION)
        out = np.vstack([p2w, rng])          # shape (2, N)
        return out[:, 0] if single else out


def build_constraints(evaluator, spec):
    return NonlinearConstraint(
        ConstraintFn(evaluator),
        lb=[spec.gamma_min, spec.range_target],
        ub=[np.inf, np.inf],
    )


def check_feasible(evaluator, x, spec):
    p2w, rng = ConstraintFn(evaluator)(np.asarray(x))
    violation = (max(spec.gamma_min - p2w, 0.0) / spec.gamma_min
                 + max(spec.range_target - rng, 0.0) / spec.range_target)
    feasible = (p2w >= spec.gamma_min - P2W_TOL) and (rng >= spec.range_target - RANGE_TOL_KM)
    return bool(feasible), float(violation)


# ---------------------------------------------------------------------------
# Surrogate-level optimization (multi-seed)
# ---------------------------------------------------------------------------
def optimize_for_cycle(surrogate_model, cycle_name, lam, seeds=None, maxiter=None,
                       popsize=None, energy_scale=1.0, spec=None):
    spec = spec or ConstraintSpec()
    seeds = SEEDS if seeds is None else seeds
    maxiter = DE_MAXITER if maxiter is None else maxiter
    popsize = DE_POPSIZE if popsize is None else popsize

    evaluator = SurrogateEvaluator(surrogate_model, cycle_name, energy_scale)
    objective = ScalarizedObjective(evaluator, lam)
    constraints = build_constraints(evaluator, spec)

    runs = []
    for seed in seeds:
        res = differential_evolution(
            objective, bounds=BOUNDS, constraints=(constraints,), seed=seed,
            maxiter=maxiter, popsize=popsize, tol=DE_TOL,
            mutation=(0.5, 1.5), recombination=0.7, polish=POLISH,
            vectorized=True, updating='deferred',
        )
        feasible, violation = check_feasible(evaluator, res.x, spec)
        runs.append(dict(seed=seed, x=res.x, fun=float(objective(res.x)),
                         feasible=feasible, violation=violation,
                         success=bool(res.success), nit=int(res.nit),
                         nfev=int(res.nfev), message=str(res.message)))

    feasible_runs = [r for r in runs if r['feasible']]
    if feasible_runs:
        best = min(feasible_runs, key=lambda r: r['fun'])
        funs = np.array([r['fun'] for r in feasible_runs])
        spread_pct = float((funs.max() - funs.min()) / abs(best['fun']) * 100.0)
    else:
        best = min(runs, key=lambda r: r['violation'])
        spread_pct = np.nan
        print(f"  WARNING: no seed produced a surrogate-feasible design for "
              f"'{cycle_name}' (lambda={lam}); using the least-violating one.")

    best = dict(best)
    best['seeds_feasible'] = len(feasible_runs)
    best['n_seeds'] = len(runs)
    best['seed_spread_pct'] = spread_pct
    best['evaluator'] = evaluator
    return best


# ---------------------------------------------------------------------------
# Validation against the physics engine
# ---------------------------------------------------------------------------
def evaluate_design(physics_engine, x, cycle_name, ml_energy_pred, spec=None):
    spec = spec or ConstraintSpec()
    base_glider_mass, battery_kwh, motor_kw, cd, area, crr, eta_regen = x

    true_kwh, true_range, total_mass_kg = physics_engine.simulate(
        base_glider_mass=base_glider_mass, battery_kwh=battery_kwh, motor_kw=motor_kw,
        cd=cd, area=area, crr=crr, eta_regen=eta_regen, cycle_type=cycle_name,
    )

    if not np.isfinite(true_kwh) or true_kwh <= 0:
        error_pct = np.nan
    else:
        error_pct = abs(ml_energy_pred - true_kwh) / true_kwh * 100.0

    p2w = power_to_weight_kw_per_kg(motor_kw, total_mass_kg)
    cost = float(estimate_relative_cost(base_glider_mass, battery_kwh, motor_kw, cd, area, crr, eta_regen))
    range_ok = bool(np.isfinite(true_range) and true_range >= spec.required_range_km - RANGE_TOL_KM)
    p2w_ok = bool(p2w >= spec.gamma_min - P2W_TOL)

    return {
        "base_glider_mass": round(base_glider_mass, 1),
        "total_mass_kg": round(total_mass_kg, 1),
        "battery_kwh": round(battery_kwh, 2),
        "motor_kw": round(motor_kw, 1),
        "cd": round(cd, 3),
        "area_m2": round(area, 2),
        "crr": round(crr, 4),
        "regen_pct": round(eta_regen * 100, 1),
        "power_to_weight_kw_per_kg": round(p2w, 4),
        "relative_cost": round(cost, 1),
        "ml_pred_kwh_100km": round(ml_energy_pred, 3),
        "physics_true_kwh_100km": round(true_kwh, 3) if np.isfinite(true_kwh) else np.nan,
        "error_pct": round(error_pct, 3) if np.isfinite(error_pct) else np.nan,
        "range_km": round(true_range, 1) if np.isfinite(true_range) else np.nan,
        "meets_range_physics": range_ok,
        "meets_p2w_physics": p2w_ok,
    }


# ---------------------------------------------------------------------------
# Post-processing 1: motor trim
# ---------------------------------------------------------------------------
def trim_motor(x, gamma_min):
    """Shrink motor_kw to the smallest value that still satisfies the
    power-to-weight floor.

    Energy depends on motor_kw only through motor MASS (the motor power limit
    never binds on these cycles), and cost rises with motor_kw, so a smaller
    motor is never worse in either objective. The surrogate cannot resolve
    this tiny effect (SHAP importance of motor_kw is ~0.035), so its optimum
    drifts to oversized motors whenever the constraint is not active
    (e.g. 146 kW instead of 80 kW at lambda=0). Because motor mass itself
    depends on motor_kw, the exact minimum solves
        P = gamma_min * (M_other + M_motor(P))
    which is monotone in P and solved with a bracketing root finder."""
    x = np.array(x, dtype=float)
    other_mass = x[0] + compute_battery_mass_kg(x[1]) + FIXED_PAYLOAD_MASS_KG

    def f(p):
        return p - gamma_min * (other_mass + compute_motor_mass_kg(p))

    p_lo = PARAM_RANGES['motor_kw'][0]
    if f(x[2]) <= 0:                       # already at (or below) the constraint
        return x
    p_new = p_lo if f(p_lo) >= 0 else brentq(f, p_lo, x[2], xtol=1e-10)
    x[2] = min(x[2], p_new + 1e-6)
    return x


# ---------------------------------------------------------------------------
# Post-processing 2: local physics polish
# ---------------------------------------------------------------------------
def physics_polish(physics_engine, cycle, lam, x0, spec):
    """Local constrained refinement of a design with the PHYSICS engine
    (SLSQP on bounds-normalized variables). The physics model costs ~0.1 ms
    per evaluation, so this takes well under a second. It starts from the
    surrogate's optimum, so the surrogate does the global search and the
    physics model removes the residual surrogate error. The caller accepts the
    result only if it is feasible under physics and strictly better."""
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    span = hi - lo
    x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)

    def design(u):
        return lo + np.clip(u, 0.0, 1.0) * span

    def simulate(x):
        return physics_engine.simulate(
            base_glider_mass=x[0], battery_kwh=x[1], motor_kw=x[2], cd=x[3],
            area=x[4], crr=x[5], eta_regen=x[6], cycle_type=cycle)

    def objective(u):
        x = design(u)
        e, _, _ = simulate(x)
        if not np.isfinite(e):
            return 1e6
        return e + lam * float(estimate_relative_cost(*x))

    def constraints(u):
        x = design(u)
        _, rng, m = simulate(x)
        if not np.isfinite(rng):
            return np.array([-1.0, -1.0])
        return np.array([power_to_weight_kw_per_kg(x[2], m) / spec.gamma_min - 1.0,
                         rng / spec.required_range_km - 1.0])

    res = minimize(objective, (x0 - lo) / span, method='SLSQP',
                   bounds=[(0.0, 1.0)] * len(BOUNDS),
                   constraints=[{'type': 'ineq', 'fun': constraints}],
                   options=dict(maxiter=300, ftol=1e-12, eps=1e-6))
    return design(res.x)


def efficiency_corner(spec):
    """Second polish starting point: every efficiency lever at its efficient
    bound, motor at its lower bound, battery at a typical size (the polish
    adjusts it to meet the range requirement). The surrogate's optimum can sit
    in a poor basin when surrogate error is large; this start is independent
    of the surrogate."""
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    x = np.array([lo[0], 25.0, lo[2], lo[3], lo[4], lo[5], hi[6]], dtype=float)
    return np.clip(x, lo, hi)


# ---------------------------------------------------------------------------
# One (cycle, lambda) case: optimize -> trim -> verify -> correct -> select -> polish
# ---------------------------------------------------------------------------
def solve_case(surrogate, physics_engine, cycle, lam, seeds=None, maxiter=None,
               popsize=None, spec=None, use_correction=True, motor_trim=APPLY_MOTOR_TRIM,
               polish=APPLY_PHYSICS_POLISH, verbose=True):
    spec = spec or ConstraintSpec()

    def evaluate(x, evaluator, scale):
        ml_raw = float(evaluator.energy(np.asarray(x)[None, :])[0]) / scale
        rec = evaluate_design(physics_engine, x, cycle, ml_raw, spec)
        j = rec["physics_true_kwh_100km"] + lam * rec["relative_cost"]
        ok = rec["meets_range_physics"] and rec["meets_p2w_physics"]
        return rec, j, ok

    candidates = []
    scale = 1.0

    for round_ in range(MAX_CORRECTION_ROUNDS + 1):
        best = optimize_for_cycle(surrogate, cycle, lam, seeds=seeds, maxiter=maxiter,
                                  popsize=popsize, energy_scale=scale, spec=spec)
        x = np.array(best['x'], dtype=float)
        rec, j, ok = evaluate(x, best['evaluator'], scale)
        j_raw, ok_raw = j, ok          # the pure surrogate answer, before trim/polish

        trimmed_kw = 0.0
        if motor_trim:
            x_t = trim_motor(x, spec.gamma_min)
            if x_t[2] < x[2] - 1e-9:
                rec_t, j_t, ok_t = evaluate(x_t, best['evaluator'], scale)
                if ok_t and (not ok or j_t <= j):      # keep only if verified no worse
                    trimmed_kw = float(x[2] - x_t[2])
                    x, rec, j, ok = x_t, rec_t, j_t, ok_t

        candidates.append(dict(round=round_, scale=scale, x=x, rec=rec, j=j, ok=ok,
                               best=best, trimmed_kw=trimmed_kw, j_raw=j_raw, ok_raw=ok_raw))

        # stop when a correction round no longer reduces the error materially
        if len(candidates) >= 2:
            prev = candidates[-2]["rec"]
            if (rec["meets_range_physics"]
                    and rec["error_pct"] >= CORRECTION_MIN_IMPROVEMENT * prev["error_pct"]):
                break

        needs_correction = ((not rec["meets_range_physics"])
                            or ((not polish) and rec["error_pct"] > ERROR_TRIGGER_PCT))
        if not use_correction or not needs_correction or round_ == MAX_CORRECTION_ROUNDS:
            break
        new_scale = rec["physics_true_kwh_100km"] / rec["ml_pred_kwh_100km"]
        if abs(new_scale - scale) < SCALE_CONVERGED_TOL and round_ > 0:
            break
        if verbose:
            why = "range" if not rec["meets_range_physics"] else f"error {rec['error_pct']:.1f}%"
            print(f"  round {round_}: {why} -> re-optimizing with energy correction "
                  f"x{new_scale:.4f}", flush=True)
        scale = new_scale

    valid = [c for c in candidates if c["ok"]]
    if valid:
        chosen = min(valid, key=lambda c: c["j"])
    else:
        chosen = max(candidates, key=lambda c: c["rec"]["range_km"])
        print(f"  WARNING: no candidate met both constraints under physics for "
              f"'{cycle}' (lambda={lam}); returning the longest-range one.")

    rec, j_final = dict(chosen["rec"]), chosen["j"]
    j_before_polish = chosen["j"]
    polish_applied = False
    polish_start = ""
    if polish:
        best_p = None
        for name, x_start in (("surrogate", chosen["x"]), ("corner", efficiency_corner(spec))):
            x_p = physics_polish(physics_engine, cycle, lam, x_start, spec)
            rec_p, j_p, ok_p = evaluate(x_p, chosen["best"]["evaluator"], chosen["scale"])
            if ok_p and (best_p is None or j_p < best_p[1]):
                best_p = (rec_p, j_p, name)
        if best_p is not None and (best_p[1] < chosen["j"] - 1e-9 or not chosen["ok"]):
            rec, j_final, polish_start = dict(best_p[0]), best_p[1], best_p[2]
            polish_applied = True

    best = chosen["best"]
    rec.update({
        "scenario": cycle.upper(),
        "lambda": lam,
        "feasible": bool(rec["meets_range_physics"] and rec["meets_p2w_physics"]),
        "surrogate_feasible": best["feasible"],
        "seeds_feasible": f"{best['seeds_feasible']}/{best['n_seeds']}",
        "seed_spread_pct": round(best["seed_spread_pct"], 3) if np.isfinite(best["seed_spread_pct"]) else np.nan,
        "seed_used": best["seed"],
        "de_success": best["success"],
        "nit": best["nit"],
        "nfev": best["nfev"],
        "correction_rounds": len(candidates) - 1,
        "selected_round": chosen["round"],
        "energy_correction_factor": round(chosen["scale"], 4),
        "motor_trim_kw": round(chosen["trimmed_kw"], 2),
        "polish_applied": polish_applied,
        "polish_start": polish_start,
        "physics_objective_before_polish": round(j_before_polish, 4),
        # optimality gap of the pure surrogate answer (before trim and polish),
        # measured in the physics objective; the figure to report for the surrogate.
        # Blank when polish is off (nothing to compare against) or when the raw
        # surrogate design itself violates a constraint under physics (then its
        # objective is not comparable; see surrogate_only_feasible).
        "surrogate_only_feasible": bool(chosen["ok_raw"]),
        "surrogate_only_gap_pct": (round((chosen["j_raw"] / j_final - 1.0) * 100.0, 3)
                                   if (polish and chosen["ok_raw"]) else np.nan),
        "polish_gain_pct": round((1.0 - j_final / j_before_polish) * 100.0, 3),
        "physics_objective": round(j_final, 4),
    })
    return rec


def flag_duplicates(df):
    """True when a design has the same energy and cost (to display precision) as a
    row with a smaller lambda in the same scenario, i.e. it adds no new frontier point."""
    flags = np.zeros(len(df), dtype=bool)
    for scen, grp in df.groupby("scenario"):
        seen = set()
        for i, row in grp.sort_values("lambda").iterrows():
            key = (round(row["physics_true_kwh_100km"], 3), round(row["relative_cost"], 0))
            flags[df.index.get_loc(i)] = key in seen
            seen.add(key)
    return flags


def flag_pareto(df):
    """Mark designs not dominated in (relative_cost, physics_true_kwh_100km)
    within the same scenario. Only physics-feasible designs can be Pareto-optimal."""
    flags = np.zeros(len(df), dtype=bool)
    for scen, grp in df.groupby("scenario"):
        grp = grp[grp["feasible"]]
        for i, row in grp.iterrows():
            dominated = (
                (grp["relative_cost"] <= row["relative_cost"])
                & (grp["physics_true_kwh_100km"] <= row["physics_true_kwh_100km"])
                & ((grp["relative_cost"] < row["relative_cost"])
                   | (grp["physics_true_kwh_100km"] < row["physics_true_kwh_100km"]))
            ).any()
            if not dominated:
                flags[df.index.get_loc(i)] = True
    return flags


def run_framework(cycles=None, lambdas=None, seeds=None, maxiter=None, popsize=None,
                  output_path="optimization_validation_results.csv",
                  model_path=DEFAULT_MODEL_PATH, spec=None, quiet=False,
                  motor_trim=APPLY_MOTOR_TRIM, polish=APPLY_PHYSICS_POLISH):
    cycles = cycles or ['city', 'highway', 'mixed']
    lambdas = LAMBDA_SWEEP if lambdas is None else lambdas
    seeds = SEEDS if seeds is None else seeds
    spec = spec or ConstraintSpec()

    with open(model_path, "rb") as f:
        surrogate = pickle.load(f)
    physics_engine = FastSimPhysicsEngine()

    print("=" * 110)
    print("MULTI-OBJECTIVE EV OPTIMIZATION (ENERGY vs. COST) WITH PERFORMANCE + RANGE CONSTRAINTS")
    print(f"Surrogate: {model_path}   |   real FASTSim cycle traces: {physics_engine.use_fastsim_cycles}")
    print(f"Constraints: power-to-weight >= {spec.gamma_min} kW/kg,  range >= "
          f"{spec.required_range_km:.0f} km (optimizer targets {spec.range_target:.1f} km)")
    print(f"Post-processing: motor trim = {motor_trim}, physics polish = {polish}")
    print(f"Lambda sweep: {lambdas}   |   seeds: {seeds}   "
          f"(maxiter={maxiter or DE_MAXITER}, popsize={popsize or DE_POPSIZE}, tol={DE_TOL})")
    print("=" * 110)

    records = []
    for cycle in cycles:
        for lam in lambdas:
            print(f"\nOptimizing '{cycle}', lambda={lam} ...", flush=True)
            records.append(solve_case(surrogate, physics_engine, cycle, lam, seeds=seeds,
                                      maxiter=maxiter, popsize=popsize, spec=spec,
                                      motor_trim=motor_trim, polish=polish))

    df = pd.DataFrame(records)
    df["pareto_optimal"] = flag_pareto(df)
    df["duplicate_of_lower_lambda"] = flag_duplicates(df)

    front = ["scenario", "lambda", "feasible", "pareto_optimal", "duplicate_of_lower_lambda",
             "correction_rounds",
             "selected_round", "energy_correction_factor", "motor_trim_kw", "polish_applied",
             "polish_start", "polish_gain_pct", "surrogate_only_feasible",
             "surrogate_only_gap_pct", "seeds_feasible",
             "seed_spread_pct", "de_success", "nit", "nfev"]
    df = df[front + [c for c in df.columns if c not in front]]

    if not quiet:
        print("\n" + "=" * 110)
        print("OPTIMIZATION & VALIDATION SUMMARY")
        print("=" * 110)
        show = ["lambda", "feasible", "pareto_optimal", "correction_rounds", "seed_spread_pct",
                "base_glider_mass", "battery_kwh", "motor_kw", "cd", "area_m2",
                "power_to_weight_kw_per_kg", "relative_cost", "physics_true_kwh_100km",
                "error_pct", "range_km"]
        for cycle in cycles:
            print(f"\n--- {cycle.upper()} ---")
            print(df[df["scenario"] == cycle.upper()][show].to_string(index=False))

    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    print("NOTE: relative_cost is an illustrative unit-less score, so conclusions that depend on "
          "cost are conditional on the cost coefficients in vehicle_design.py; run "
          "sensitivity_analysis.py to see how much they move.")
    print("`feasible` = both constraints satisfied under the PHYSICS engine. "
          "`seed_spread_pct` = disagreement between seeds on the objective (small = robust). "
          "`de_success` is SciPy's own flag.")
    return df


def _parse_args():
    p = argparse.ArgumentParser(description="Constrained multi-objective EV design optimization")
    p.add_argument("--cycles", nargs="+", default=None, help="subset of: city highway mixed")
    p.add_argument("--lambdas", nargs="+", type=float, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--maxiter", type=int, default=None)
    p.add_argument("--popsize", type=int, default=None)
    p.add_argument("--model", default=DEFAULT_MODEL_PATH, help="surrogate pickle to optimize with")
    p.add_argument("--gamma-min", type=float, default=MIN_POWER_TO_WEIGHT_KW_PER_KG)
    p.add_argument("--required-range", type=float, default=REQUIRED_RANGE_KM)
    p.add_argument("--no-trim", action="store_true", help="disable the motor trim step")
    p.add_argument("--no-polish", action="store_true", help="disable the physics polish step")
    p.add_argument("--output", default="optimization_validation_results.csv")
    return p.parse_args()


if __name__ == '__main__':
    a = _parse_args()
    run_framework(cycles=a.cycles, lambdas=a.lambdas, seeds=a.seeds, maxiter=a.maxiter,
                  popsize=a.popsize, output_path=a.output, model_path=a.model,
                  spec=ConstraintSpec(gamma_min=a.gamma_min, required_range_km=a.required_range),
                  motor_trim=not a.no_trim, polish=not a.no_polish)