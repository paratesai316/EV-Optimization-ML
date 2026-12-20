import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
import xgboost as xgb

from vehicle_design import COL_NAMES  # single source of truth for feature names

# SVR (RBF kernel) scales roughly O(n^2)-O(n^3) with training set size.
# At ~60,000 rows this is impractical inside 5-fold CV (6 full fits per
# model). We cap the *training* data used for SVR specifically; every
# other model still trains on the full dataset. This is reported clearly
# in the results table/printout so it's not a silent inconsistency.
SVR_MAX_TRAIN_ROWS = 5000
TRIM_OUTLIERS = False   # see load_and_preprocess: keep legitimate extreme rows
RANDOM_STATE = 42


def load_and_preprocess(dataset_path="ev_energy_dataset.csv",
                         clean_output_path="ev_energy_dataset_clean.csv"):
    df = pd.read_csv(dataset_path)
    n_raw = len(df)

    # 1. Drop rows that failed simulation (see generate_dataset.py:
    #    simulate_row records NaN + a 'sim_error' message rather than
    #    crashing the batch; those rows must not reach model training).
    if 'sim_error' in df.columns:
        n_sim_failed = int(df['sim_error'].notna().sum())
        df = df.drop(columns=['sim_error'])
    else:
        n_sim_failed = 0

    df.dropna(inplace=True)
    df = df[df['energy_consumption_kwh_100km'] > 0]

    # 2. Optional outlier trimming by percentile (1st-99th), OFF by default.
    #    The data come from a deterministic physics simulator, so there is no
    #    measurement noise and the extreme rows are legitimate. Trimming the
    #    lowest 1% of energy removed exactly the efficient designs the
    #    optimizer later targets, forcing the surrogate to extrapolate there
    #    (the cause of the 4-5% errors seen at the lambda=0 corner designs).
    #    Note this is a simple percentile trim, not the classic IQR rule.
    if TRIM_OUTLIERS:
        p01 = df['energy_consumption_kwh_100km'].quantile(0.01)
        p99 = df['energy_consumption_kwh_100km'].quantile(0.99)
        df = df[(df['energy_consumption_kwh_100km'] >= p01) & (df['energy_consumption_kwh_100km'] <= p99)]

    n_clean = len(df)
    print(f"Dataset cleaning: {n_raw} raw rows -> {n_sim_failed} failed simulations dropped, "
          f"{n_raw - n_sim_failed - n_clean} NaN/non-positive/outlier rows dropped -> "
          f"{n_clean} clean rows retained.")

    # Persist the exact cleaned dataset used for training, so downstream
    # steps (SHAP analysis) explain the model on the same data distribution
    # it was actually trained on, not the raw unfiltered CSV.
    df.to_csv(clean_output_path, index=False)
    print(f"Saved cleaned dataset to '{clean_output_path}' for downstream use.")

    # total_mass_kg is dropped from the ML feature set: it's a DERIVED
    # value (base_glider_mass + battery_kwh + motor_kw -> mass, see
    # vehicle_design.py), so including it alongside its own inputs would
    # just introduce multicollinearity and split SHAP attribution between
    # a feature and the components that fully determine it, without adding
    # any information the model doesn't already have.
    drop_cols = ['energy_consumption_kwh_100km', 'range_km']
    if 'total_mass_kg' in df.columns:
        drop_cols.append('total_mass_kg')
    X = df.drop(columns=drop_cols)
    y = df['energy_consumption_kwh_100km']
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)


def evaluate_models(X_train, X_test, y_train, y_test):
    num_cols = COL_NAMES  # ['base_glider_mass', 'battery_kwh', 'motor_kw', 'cd', 'area', 'crr', 'eta_regen']
    cat_cols = ['driving_cycle']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_cols)
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Support Vector Regressor": SVR(C=50.0, epsilon=0.05),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(64, 32, 16), max_iter=300, random_state=RANDOM_STATE
        ),
        "XGBoost Regressor": xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    results_table = []
    trained_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(steps=[('prep', preprocessor), ('model', model)])

        is_svr = (name == "Support Vector Regressor")
        if is_svr and len(X_train) > SVR_MAX_TRAIN_ROWS:
            print(f"[{name}] Subsampling training data from {len(X_train)} to "
                  f"{SVR_MAX_TRAIN_ROWS} rows for tractable runtime (RBF-SVR "
                  f"does not scale to the full dataset).")
            X_tr_full, _, y_tr_full, _ = train_test_split(
                X_train, y_train, train_size=SVR_MAX_TRAIN_ROWS,
                random_state=RANDOM_STATE
            )
        else:
            X_tr_full, y_tr_full = X_train, y_train

        # 5-Fold Cross Validation
        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_r2, cv_mape = [], []

        for train_idx, val_idx in kf.split(X_tr_full):
            X_tr, X_val = X_tr_full.iloc[train_idx], X_tr_full.iloc[val_idx]
            y_tr, y_val = y_tr_full.iloc[train_idx], y_tr_full.iloc[val_idx]

            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_val)
            cv_r2.append(r2_score(y_val, preds))
            cv_mape.append(mean_absolute_percentage_error(y_val, preds))

        # Final fit (on the subsampled set for SVR, full set otherwise)
        pipe.fit(X_tr_full, y_tr_full)
        test_preds = pipe.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        mae = mean_absolute_error(y_test, test_preds)
        r2 = r2_score(y_test, test_preds)
        mape = mean_absolute_percentage_error(y_test, test_preds) * 100

        results_table.append({
            "Model": name,
            "Train Rows Used": len(X_tr_full),
            "CV R2 (Mean)": np.mean(cv_r2),
            "Test RMSE": rmse,
            "Test MAE": mae,
            "Test R2": r2,
            "Test MAPE (%)": mape
        })
        trained_pipelines[name] = pipe
        print(f"[{name}] Test R2={r2:.4f}  RMSE={rmse:.4f}  MAPE={mape:.2f}%")

    res_df = pd.DataFrame(results_table).sort_values(by="Test R2", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 90)
    print("SURROGATE MODEL BENCHMARK RESULTS")
    print("=" * 90)
    print(res_df.to_string(index=False))
    res_df.to_csv("surrogate_benchmark_results.csv", index=False)

    # Select the best model by Test R2 -- actually driven by the benchmark
    # table, not hardcoded. (An earlier version of this script printed the
    # ranked comparison and then exported XGBoost unconditionally regardless
    # of what the table showed.)
    best_model_name = res_df.iloc[0]["Model"]
    best_pipe = trained_pipelines[best_model_name]

    with open("best_ev_surrogate.pkl", "wb") as f:
        pickle.dump(best_pipe, f)

    note = " (trained on a subsample -- see above)" if best_model_name == "Support Vector Regressor" else ""
    print(f"\nBest model by Test R2: {best_model_name}{note}")
    print("Saved best surrogate model to 'best_ev_surrogate.pkl'")

    return res_df, best_model_name


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_preprocess()
    evaluate_models(X_train, X_test, y_train, y_test)