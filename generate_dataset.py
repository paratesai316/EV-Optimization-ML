import numpy as np
import pandas as pd
from scipy.stats import qmc
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from fastsim_engine import FastSimPhysicsEngine
from vehicle_design import PARAM_RANGES  # single source of truth (see vehicle_design.py)

# Worker-level global cache to avoid reloading drive cycles per sample
_worker_engine = None

def _init_worker():
    global _worker_engine
    _worker_engine = FastSimPhysicsEngine()

def simulate_row(args):
    global _worker_engine
    row_dict, cycle = args
    if _worker_engine is None:
        _worker_engine = FastSimPhysicsEngine()

    result = dict(row_dict)
    result['driving_cycle'] = cycle

    try:
        energy_100km, range_km, total_mass_kg = _worker_engine.simulate(
            base_glider_mass=row_dict['base_glider_mass'],
            battery_kwh=row_dict['battery_kwh'],
            motor_kw=row_dict['motor_kw'],
            cd=row_dict['cd'],
            area=row_dict['area'],
            crr=row_dict['crr'],
            eta_regen=row_dict['eta_regen'],
            cycle_type=cycle
        )
    except Exception as e:
        # Don't let one bad parameter combination kill the whole pool run.
        # Record NaNs + the error so it can be inspected/filtered later
        # instead of silently disappearing or crashing the batch.
        energy_100km, range_km, total_mass_kg = np.nan, np.nan, np.nan
        result['sim_error'] = str(e)

    result['energy_consumption_kwh_100km'] = energy_100km
    result['range_km'] = range_km
    # total_mass_kg is a DERIVED value (function of base_glider_mass,
    # battery_kwh, motor_kw) kept for reporting/analysis only -- it is
    # deliberately excluded from the ML feature set in
    # train_surrogate_models.py to avoid multicollinearity/redundant
    # attribution in SHAP, since it carries no information the model
    # doesn't already have via its three input components.
    result['total_mass_kg'] = total_mass_kg
    return result

def generate_lhs_dataset(n_samples=20000, output_path="ev_energy_dataset.csv"):
    sampler = qmc.LatinHypercube(d=len(PARAM_RANGES), seed=42)
    sample_unit = sampler.random(n=n_samples)

    l_bounds = [v[0] for v in PARAM_RANGES.values()]
    u_bounds = [v[1] for v in PARAM_RANGES.values()]
    scaled_samples = qmc.scale(sample_unit, l_bounds, u_bounds)

    df_base = pd.DataFrame(scaled_samples, columns=list(PARAM_RANGES.keys()))
    cycles = ['city', 'highway', 'mixed']

    tasks = []
    for _, row in df_base.iterrows():
        for c in cycles:
            tasks.append((row.to_dict(), c))

    total_rows = len(tasks)
    print(f"LHS design points: {n_samples}  x  driving cycles: {len(cycles)}  "
          f"=  {total_rows} total simulation rows")
    print("Executing FASTSim-cycle-based physics simulations across multi-core workers...")

    with ProcessPoolExecutor(initializer=_init_worker) as executor:
        results = list(tqdm(executor.map(simulate_row, tasks, chunksize=50), total=total_rows))

    df_final = pd.DataFrame(results)

    n_failed = int(df_final['energy_consumption_kwh_100km'].isna().sum()) if len(df_final) else 0
    if n_failed:
        print(f"\nWARNING: {n_failed} of {total_rows} rows failed simulation "
              f"(kept as NaN rows with a 'sim_error' message; will be dropped "
              f"during preprocessing in the next step).")

    df_final.to_csv(output_path, index=False)
    print(f"\nDataset successfully generated and saved to '{output_path}'. "
          f"Total rows: {len(df_final)} ({total_rows - n_failed} valid, {n_failed} failed)")

if __name__ == '__main__':
    generate_lhs_dataset(n_samples=20000)