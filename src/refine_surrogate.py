"""
Adaptive surrogate refinement.

WHY THIS EXISTS
----------------------------------------------------------------------
The surrogate is trained on a space-filling (Latin hypercube) sample. An
optimizer then deliberately drives designs to the EDGES and CORNERS of the
design space (lightest glider, lowest drag, smallest battery, ...), exactly
where a space-filling sample is sparsest. Surrogate error there was 4-5%
versus ~0.3% on the random test set, and the optimizer exploits such errors
(for example it kept frontal area at 2.29 m2 for a design whose true optimum
was 1.8 m2). Two things were making this worse:
  * the lowest-energy 1% of rows used to be trimmed from the training data
    (now off by default in train_surrogate_models.py), and
  * the best designs have lower energy than ANY LHS sample.

WHAT IT DOES
----------------------------------------------------------------------
  round 0: optimize with the current surrogate (optimize_and_validate.py)
  if max ML-vs-physics error at the optimized designs > target:
      1. sample points in a local box around every optimized design
         (Latin hypercube, clipped to the global bounds),
      2. simulate them with the physics engine,
      3. add most of them to the training data (the rest are held out to
         measure the improvement), retrain the same model type and
         hyperparameters on base + all local data,
      4. re-optimize with the refined surrogate
  repeat until the error target is met or --rounds is reached.

Original files are never overwritten: the refined surrogate is saved as
best_ev_surrogate_refined.pkl and the enlarged dataset as
ev_energy_dataset_refined.csv.
----------------------------------------------------------------------
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.base import clone
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split

import optimize_and_validate as ov
from fastsim_engine import FastSimPhysicsEngine
from vehicle_design import COL_NAMES, PARAM_RANGES

TARGET = 'energy_consumption_kwh_100km'
FEATURES = COL_NAMES + ['driving_cycle']
RANDOM_STATE = 42


def load_base_data(path):
    df = pd.read_csv(path)
    if 'sim_error' in df.columns:
        df = df[df['sim_error'].isna()]
    df = df[FEATURES + [TARGET]].dropna()
    df = df[df[TARGET] > 0].copy()
    df['source'] = 'lhs'
    return df.reset_index(drop=True)


def design_rows_to_params(results_df):
    """Optimization-results rows -> (cycle, parameter vector in COL_NAMES order)."""
    out = []
    for _, r in results_df.iterrows():
        vec = [r['base_glider_mass'], r['battery_kwh'], r['motor_kw'], r['cd'],
               r['area_m2'], r['crr'], r['regen_pct'] / 100.0]
        out.append((r['scenario'].lower(), np.asarray(vec, dtype=float)))
    return out


def sample_local_points(designs, n_per_design, width_frac, seed):
    """Latin-hypercube points in a box of +/- width_frac * (global range)
    around each design, clipped to the global bounds."""
    lows_g = np.array([PARAM_RANGES[c][0] for c in COL_NAMES])
    highs_g = np.array([PARAM_RANGES[c][1] for c in COL_NAMES])
    span = highs_g - lows_g
    rows = []
    for k, (cycle, center) in enumerate(designs):
        lo = np.clip(center - width_frac * span, lows_g, highs_g)
        hi = np.clip(center + width_frac * span, lows_g, highs_g)
        sampler = qmc.LatinHypercube(d=len(COL_NAMES), seed=seed + k)
        pts = qmc.scale(sampler.random(n=n_per_design), lo, hi)
        block = pd.DataFrame(pts, columns=COL_NAMES)
        block['driving_cycle'] = cycle
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def simulate_points(engine, pts):
    energies = []
    for _, r in pts.iterrows():
        e, _, _ = engine.simulate(
            base_glider_mass=r['base_glider_mass'], battery_kwh=r['battery_kwh'],
            motor_kw=r['motor_kw'], cd=r['cd'], area=r['area'], crr=r['crr'],
            eta_regen=r['eta_regen'], cycle_type=r['driving_cycle'])
        energies.append(e)
    out = pts.copy()
    out[TARGET] = energies
    out = out[np.isfinite(out[TARGET]) & (out[TARGET] > 0)]
    return out.reset_index(drop=True)


def mape(model, df):
    return float(mean_absolute_percentage_error(df[TARGET], model.predict(df[FEATURES])) * 100.0)


def error_stats(res_df, thr):
    e = res_df['error_pct']
    g = res_df['surrogate_only_gap_pct']          # NaN when polish is off / raw design infeasible
    n_raw_infeasible = (int((~res_df['surrogate_only_feasible'].astype(bool)).sum())
                        if 'surrogate_only_feasible' in res_df else 0)
    return dict(n=len(res_df), mean_err=float(e.mean()), median_err=float(e.median()),
                max_err=float(e.max()), n_over_thr=int((e > thr).sum()),
                mean_gap=float(g.mean()) if g.notna().any() else 0.0,
                max_gap=float(g.max()) if g.notna().any() else 0.0,
                n_surrogate_only_infeasible=n_raw_infeasible,
                n_feasible=int(res_df['feasible'].sum()))


def main():
    ap = argparse.ArgumentParser(description="Adaptive refinement of the EV energy surrogate")
    ap.add_argument("--model", default=ov.DEFAULT_MODEL_PATH)
    ap.add_argument("--data", default="ev_energy_dataset.csv",
                    help="raw (untrimmed) simulation dataset from generate_dataset.py")
    ap.add_argument("--rounds", type=int, default=3, help="maximum refinement rounds")
    ap.add_argument("--points-per-design", type=int, default=300)
    ap.add_argument("--width", type=float, default=0.10,
                    help="half-width of the local sampling box as a fraction of each parameter range")
    ap.add_argument("--target-max-error", type=float, default=1.5,
                    help="stop when the max ML-vs-physics error (%%) at optimized designs is below this")
    ap.add_argument("--target-max-gap", type=float, default=0.5,
                    help="also require the surrogate-only optimality gap (%%, vs the physics-polished "
                         "design) to be below this; ignored with --no-polish")
    ap.add_argument("--no-trim", action="store_true", help="disable the motor trim step")
    ap.add_argument("--no-polish", action="store_true", help="disable the physics polish step")
    ap.add_argument("--cycles", nargs="+", default=None)
    ap.add_argument("--lambdas", nargs="+", type=float, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--maxiter", type=int, default=None)
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--prefix", default="optimization_validation_results")
    a = ap.parse_args()

    engine = FastSimPhysicsEngine()
    base = load_base_data(a.data)
    base_train, base_test = train_test_split(base, test_size=0.20, random_state=RANDOM_STATE)
    print(f"Base data: {len(base)} rows ({len(base_train)} train / {len(base_test)} global test)")

    refined_model_path = "best_ev_surrogate_refined.pkl"
    current_model_path = a.model
    local_train = pd.DataFrame(columns=FEATURES + [TARGET, 'source'])
    all_local = []
    history = []

    for r in range(a.rounds + 1):
        print("\n" + "#" * 100)
        print(f"# ROUND {r}: optimizing with {current_model_path}")
        print("#" * 100)
        res = ov.run_framework(cycles=a.cycles, lambdas=a.lambdas, seeds=a.seeds,
                               maxiter=a.maxiter, popsize=a.popsize,
                               output_path=f"{a.prefix}_round{r}.csv",
                               model_path=current_model_path, quiet=True,
                               motor_trim=not a.no_trim, polish=not a.no_polish)
        st = error_stats(res, a.target_max_error)
        st.update(round=r, model=current_model_path, local_points_in_training=len(local_train))
        print(f"\nRound {r} error at optimized designs: mean {st['mean_err']:.2f}%  "
              f"median {st['median_err']:.2f}%  max {st['max_err']:.2f}%  "
              f"({st['n_over_thr']}/{st['n']} above {a.target_max_error}%)")
        print(f"Surrogate-only optimality gap vs physics-refined design: mean {st['mean_gap']:.3f}%  "
              f"max {st['max_gap']:.3f}%  (raw surrogate designs infeasible under physics: "
              f"{st['n_surrogate_only_infeasible']}/{st['n']})")
        history.append(st)

        gap_ok = a.no_polish or st['max_gap'] <= a.target_max_gap
        if st['max_err'] <= a.target_max_error and gap_ok:
            print(f"Targets met (max error <= {a.target_max_error}%"
                  + ("" if a.no_polish else f", max gap <= {a.target_max_gap}%") + "). Stopping refinement.")
            break
        if r == a.rounds:
            print("Maximum refinement rounds reached.")
            break

        # ---- refine: local samples around every optimized design ----
        designs = design_rows_to_params(res)
        pts = sample_local_points(designs, a.points_per_design, a.width, seed=1000 * (r + 1))
        sim = simulate_points(engine, pts)
        sim['source'] = f'local_round{r + 1}'
        all_local.append(sim)
        new_train, new_test = train_test_split(sim, test_size=0.20, random_state=RANDOM_STATE)

        with open(current_model_path, "rb") as f:
            old_model = pickle.load(f)
        before_local = mape(old_model, new_test)
        before_global = mape(old_model, base_test)

        local_train = pd.concat([local_train, new_train], ignore_index=True)
        train_all = pd.concat([base_train, local_train], ignore_index=True)
        print(f"\nRetraining on {len(train_all)} rows "
              f"({len(base_train)} LHS + {len(local_train)} local)...", flush=True)
        new_model = clone(old_model)
        new_model.fit(train_all[FEATURES], train_all[TARGET])

        after_local = mape(new_model, new_test)
        after_global = mape(new_model, base_test)
        r2_global = float(r2_score(base_test[TARGET], new_model.predict(base_test[FEATURES])))
        print(f"  MAPE on held-out LOCAL points : {before_local:.3f}%  ->  {after_local:.3f}%")
        print(f"  MAPE on global LHS test set   : {before_global:.3f}%  ->  {after_global:.3f}%   "
              f"(R2 {r2_global:.5f})")
        history[-1].update(local_mape_before=before_local, local_mape_after=after_local,
                           global_mape_before=before_global, global_mape_after=after_global)

        with open(refined_model_path, "wb") as f:
            pickle.dump(new_model, f)
        current_model_path = refined_model_path

    if all_local:
        pd.concat([base] + all_local, ignore_index=True).to_csv("ev_energy_dataset_refined.csv", index=False)
        print("\nSaved: ev_energy_dataset_refined.csv, " + refined_model_path)
    hist = pd.DataFrame(history)
    hist.to_csv("refinement_history.csv", index=False)
    print("\nREFINEMENT HISTORY")
    print(hist[["round", "n_feasible", "mean_err", "median_err", "max_err", "n_over_thr",
                "mean_gap", "max_gap", "n_surrogate_only_infeasible",
                "local_points_in_training"]].round(3).to_string(index=False))
    print("Saved: refinement_history.csv")


if __name__ == "__main__":
    main()