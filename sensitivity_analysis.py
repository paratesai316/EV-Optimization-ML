"""
Sensitivity of the optimized designs to hand-chosen assumptions.

Three inputs to the optimization were chosen by judgement, not measured:
  * the power-to-weight floor gamma_min,
  * the required range,
  * every coefficient of the illustrative relative-cost model.
This script re-solves the optimization at one trade-off weight (default
lambda = 5e-4, the knee of the frontier) while varying each assumption one
at a time, and reports how the optimal design, energy and cost move. The
point is to separate conclusions that are robust from ones that merely
reflect a particular assumption.

Costs are always reported at the BASELINE coefficients (`baseline_cost`) so
designs from different cost models can be compared on one scale.
"""

import argparse
import pickle

import numpy as np
import pandas as pd

import optimize_and_validate as ov
import vehicle_design as vd
from fastsim_engine import FastSimPhysicsEngine

DESIGN_COLS = ["base_glider_mass", "battery_kwh", "motor_kw", "cd", "area_m2", "crr", "regen_pct"]


def build_variations():
    v = [("baseline", {}, None)]
    for g in (0.06, 0.10, 0.12):
        v.append((f"gamma_min = {g}", dict(gamma_min=g), None))
    for rr in (200.0, 300.0):
        v.append((f"required range = {rr:.0f} km", dict(required_range_km=rr), None))
    for key in vd.COST_COEFFICIENTS:
        for f in (0.5, 2.0):
            v.append((f"cost[{key}] x{f}", {}, (key, f)))
    return v


def main():
    ap = argparse.ArgumentParser(description="One-at-a-time sensitivity analysis")
    ap.add_argument("--model", default=ov.DEFAULT_MODEL_PATH)
    ap.add_argument("--cycles", nargs="+", default=["city", "highway", "mixed"])
    ap.add_argument("--lambda-ref", type=float, default=5e-4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--popsize", type=int, default=20)
    ap.add_argument("--no-trim", action="store_true", help="disable the motor trim step")
    ap.add_argument("--no-polish", action="store_true", help="disable the physics polish step")
    ap.add_argument("--output", default="sensitivity_results.csv")
    a = ap.parse_args()

    with open(a.model, "rb") as f:
        surrogate = pickle.load(f)
    engine = FastSimPhysicsEngine()
    original_coeffs = dict(vd.COST_COEFFICIENTS)

    rows = []
    variations = build_variations()
    for cycle in a.cycles:
        for label, spec_kw, cost_change in variations:
            if cost_change:
                vd.COST_COEFFICIENTS[cost_change[0]] = original_coeffs[cost_change[0]] * cost_change[1]
            try:
                spec = ov.ConstraintSpec(**spec_kw)
                rec = ov.solve_case(surrogate, engine, cycle, a.lambda_ref, seeds=a.seeds,
                                    maxiter=a.maxiter, popsize=a.popsize, spec=spec, verbose=False,
                                    motor_trim=not a.no_trim, polish=not a.no_polish)
            finally:
                vd.COST_COEFFICIENTS.clear()
                vd.COST_COEFFICIENTS.update(original_coeffs)
            rec["baseline_cost"] = float(vd.estimate_relative_cost(
                rec["base_glider_mass"], rec["battery_kwh"], rec["motor_kw"], rec["cd"],
                rec["area_m2"], rec["crr"], rec["regen_pct"] / 100.0))
            rec["variation"] = label
            rows.append(rec)
            print(f"[{cycle}] {label:42s} energy {rec['physics_true_kwh_100km']:6.3f}  "
                  f"cost {rec['baseline_cost']:8.0f}  battery {rec['battery_kwh']:5.1f}  "
                  f"feasible={rec['feasible']}", flush=True)

    df = pd.DataFrame(rows)
    lead = ["scenario", "variation", "feasible", "physics_true_kwh_100km", "baseline_cost"]
    df = df[lead + DESIGN_COLS + ["power_to_weight_kw_per_kg", "range_km", "error_pct"]]
    df.to_csv(a.output, index=False)

    print("\n" + "=" * 110)
    print(f"SENSITIVITY AT lambda = {a.lambda_ref} (changes relative to the baseline assumptions)")
    print("=" * 110)
    for cycle in a.cycles:
        g = df[df.scenario == cycle.upper()].reset_index(drop=True)
        base = g[g.variation == "baseline"].iloc[0]
        g = g.assign(
            d_energy_pct=(g.physics_true_kwh_100km / base.physics_true_kwh_100km - 1) * 100,
            d_cost_pct=(g.baseline_cost / base.baseline_cost - 1) * 100)
        print(f"\n--- {cycle.upper()} ---")
        print(g[["variation", "feasible", "d_energy_pct", "d_cost_pct", "battery_kwh",
                 "base_glider_mass", "motor_kw", "cd", "area_m2", "crr", "regen_pct"]]
              .round(2).to_string(index=False))
        ranked = g[g.variation != "baseline"].assign(
            impact=lambda d: d.d_energy_pct.abs() + d.d_cost_pct.abs()).sort_values("impact", ascending=False)
        top = ", ".join(f"{r.variation} ({r.d_energy_pct:+.1f}% energy, {r.d_cost_pct:+.1f}% cost)"
                        for r in ranked.head(3).itertuples())
        print(f"Most influential assumptions: {top}")
        lo, hi = vd.PARAM_RANGES["battery_kwh"]
        interior = ((g.battery_kwh > lo + 0.5) & (g.battery_kwh < hi - 0.5)).sum()
        print(f"Battery strictly inside its bounds in {interior}/{len(g)} variations; "
              f"energy range across variations {g.physics_true_kwh_100km.min():.2f}-"
              f"{g.physics_true_kwh_100km.max():.2f} kWh/100km")
    # ---- how conditional are the conclusions? ----
    summary = []
    for cycle in a.cycles:
        g = df[df.scenario == cycle.upper()].reset_index(drop=True)
        base = g[g.variation == "baseline"].iloc[0]
        g = g.assign(
            d_energy_pct=(g.physics_true_kwh_100km / base.physics_true_kwh_100km - 1) * 100,
            d_cost_pct=(g.baseline_cost / base.baseline_cost - 1) * 100)
        g["group"] = np.where(g.variation.str.startswith("cost["), "cost coefficient",
                              np.where(g.variation == "baseline", "baseline", "constraint level"))
        for grp, h in g[g.group != "baseline"].groupby("group"):
            summary.append(dict(scenario=cycle.upper(), assumption_group=grp, n_variations=len(h),
                                energy_change_min_pct=h.d_energy_pct.min(), energy_change_max_pct=h.d_energy_pct.max(),
                                cost_change_min_pct=h.d_cost_pct.min(), cost_change_max_pct=h.d_cost_pct.max(),
                                battery_min_kwh=h.battery_kwh.min(), battery_max_kwh=h.battery_kwh.max(),
                                all_feasible=bool(h.feasible.all())))
    summ = pd.DataFrame(summary)
    summ.to_csv("sensitivity_summary.csv", index=False)
    print("\n" + "=" * 110)
    print("HOW CONDITIONAL ARE THE CONCLUSIONS?  (range of change versus baseline, by assumption group)")
    print("=" * 110)
    print(summ.round(2).to_string(index=False))
    print("Report cost-dependent conclusions as conditional on the cost model; the 'constraint level' "
          "rows show how much the requirements themselves matter.")
    print(f"\nSaved: {a.output}, sensitivity_summary.csv")


if __name__ == "__main__":
    main()