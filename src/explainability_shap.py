import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend; must be set before pyplot import
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from vehicle_design import COL_NAMES  # single source of truth for feature names

# Explainability must run on the SAME cleaned data distribution the model
# was actually trained on (produced by train_surrogate_models.py), not the
# raw unfiltered dataset -- otherwise SHAP may explain behavior on rows
# (failed simulations, outliers) the model never saw during training.
CLEAN_DATASET_PATH = "ev_energy_dataset_clean.csv"
RAW_DATASET_PATH = "ev_energy_dataset.csv"

TREE_SAMPLE_SIZE = 3000       # TreeSHAP (XGBoost/Random Forest) is fast & exact
NON_TREE_SAMPLE_SIZE = 300    # Permutation/Kernel SHAP is much slower
NON_TREE_BACKGROUND_SIZE = 100
RANDOM_STATE = 42


def _load_sample_data(sample_size):
    if os.path.exists(CLEAN_DATASET_PATH):
        df = pd.read_csv(CLEAN_DATASET_PATH)
        print(f"Loaded cleaned dataset '{CLEAN_DATASET_PATH}' ({len(df)} rows) "
              f"-- matches the data the surrogate model was trained on.")
    else:
        print(f"WARNING: '{CLEAN_DATASET_PATH}' not found; falling back to "
              f"'{RAW_DATASET_PATH}' and re-applying basic cleaning. Run "
              f"train_surrogate_models.py first to avoid this.")
        df = pd.read_csv(RAW_DATASET_PATH)
        if 'sim_error' in df.columns:
            df = df.drop(columns=['sim_error'])
        df = df.dropna()
        df = df[df['energy_consumption_kwh_100km'] > 0]

    n = min(sample_size, len(df))
    df_sample = df.sample(n=n, random_state=RANDOM_STATE)
    # total_mass_kg is derived (see vehicle_design.py) and was excluded from
    # the model's training features -- exclude it here too so X_sample
    # matches exactly what the pipeline's preprocessor was fit on.
    drop_cols = ['energy_consumption_kwh_100km', 'range_km']
    if 'total_mass_kg' in df_sample.columns:
        drop_cols.append('total_mass_kg')
    X_sample = df_sample.drop(columns=drop_cols)
    return X_sample


def _compute_shap_values(model, X_trans, feature_names):
    """Dispatch to the appropriate SHAP explainer for whichever model
    actually won the benchmark in train_surrogate_models.py -- the
    original script only had a real (non-placeholder) path for XGBoost
    and silently used a slow, background-mismatched fallback for
    everything else. This makes the choice explicit per model family."""

    if isinstance(model, xgb.XGBRegressor):
        print("Model type: XGBoost -> using native TreeSHAP (exact, fast).")
        booster = model.get_booster()
        dmatrix = xgb.DMatrix(X_trans, feature_names=feature_names)
        # pred_contribs=True returns (N, M+1); last column is bias/base_score
        contribs = booster.predict(dmatrix, pred_contribs=True)
        return contribs[:, :-1], X_trans

    elif isinstance(model, RandomForestRegressor):
        print("Model type: Random Forest -> using TreeSHAP (exact, fast).")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_trans)
        return shap_values, X_trans

    else:
        # Linear Regression, SVR, MLP, etc. have no exact tree-based
        # shortcut. Use a small background set (not the full evaluation
        # sample) and a reduced evaluation sample, since Permutation/Kernel
        # SHAP scales poorly -- otherwise this step can silently take a
        # very long time or appear to hang.
        model_name = type(model).__name__
        n_eval = min(NON_TREE_SAMPLE_SIZE, X_trans.shape[0])
        n_bg = min(NON_TREE_BACKGROUND_SIZE, X_trans.shape[0])
        print(f"Model type: {model_name} -> no exact TreeSHAP path available. "
              f"Using shap.Explainer with a {n_bg}-row background sample and "
              f"a reduced {n_eval}-row evaluation sample for tractable "
              f"runtime (Permutation/Kernel SHAP is far slower than TreeSHAP).")

        eval_idx = np.random.RandomState(RANDOM_STATE).choice(
            X_trans.shape[0], size=n_eval, replace=False
        )
        X_eval = X_trans[eval_idx]
        background = shap.sample(X_trans, n_bg, random_state=RANDOM_STATE)

        explainer = shap.Explainer(model.predict, background)
        shap_values = explainer(X_eval).values
        return shap_values, X_eval


def run_shap_analysis():
    # 1. Load trained surrogate pipeline (whichever model actually won
    #    the benchmark in train_surrogate_models.py)
    with open("best_ev_surrogate.pkl", "rb") as f:
        pipeline = pickle.load(f)

    preprocessor = pipeline.named_steps['prep']
    model = pipeline.named_steps['model']

    # 2. Sample data for interpretability. Tree models can handle a larger
    #    sample (TreeSHAP is fast); non-tree models use a smaller one.
    is_tree_model = isinstance(model, (xgb.XGBRegressor, RandomForestRegressor))
    sample_size = TREE_SAMPLE_SIZE if is_tree_model else NON_TREE_SAMPLE_SIZE
    X_sample = _load_sample_data(sample_size)

    # 3. Transform inputs through the pipeline's preprocessor
    X_trans = preprocessor.transform(X_sample)

    cat_names = list(preprocessor.named_transformers_['cat'].get_feature_names_out(['driving_cycle']))
    feature_names = COL_NAMES + cat_names

    print("Computing SHAP feature attributions...")
    shap_values, X_explained = _compute_shap_values(model, X_trans, feature_names)

    # 4. Generate and save Global Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_explained,
        feature_names=feature_names,
        show=False
    )
    plt.title("SHAP Global Feature Importance (Energy Consumption Surrogate)", fontsize=13, pad=15)
    plt.tight_layout()
    plt.savefig("shap_global_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: shap_global_summary.png")

    # 5. Generate and save Aerodynamic Interaction Plot (Cd vs Area)
    cd_idx = feature_names.index('cd')
    area_idx = feature_names.index('area')

    plt.figure(figsize=(9, 5.5))
    shap.dependence_plot(
        ind=cd_idx,
        shap_values=shap_values,
        features=X_explained,
        feature_names=feature_names,
        interaction_index=area_idx,
        show=False
    )
    plt.title("SHAP Interaction Effect: Drag Coefficient vs. Frontal Area", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig("shap_cd_area_interaction.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: shap_cd_area_interaction.png")

    # 6. Print mean |SHAP| ranking as a plain-text summary too, useful for
    #    the results/analysis section without having to eyeball the plot.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    print("\nFeature importance ranking (mean |SHAP value|):")
    print(importance_df.to_string(index=False))
    importance_df.to_csv("shap_feature_importance.csv", index=False)

    print("\nSHAP interpretability analysis completed successfully.")


if __name__ == '__main__':
    run_shap_analysis()