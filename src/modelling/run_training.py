from __future__ import annotations

import json
import os
from typing import Any, Dict

import pandas as pd

from .data_split import add_time_features, time_split
from .model_preprocessing import build_feature_spec, dropped_features_report
from .train_logistic import build_logistic_pipeline, coefficient_table, filtered_coefficient_table
from .train_tree import build_rf_pipeline, feature_importance
from .evaluate import evaluate_binary, lift_table, top_k_summary
from .policy import capacity_policy_report, save_policy_outputs
from .thresholding import walk_forward_select_topk

OUTPUT_DIR = r"D:\Projects\DataCo Analytics\outputs\modelling"

def load_parquet(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    # Dates
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["shipping_date"] = pd.to_datetime(df["shipping_date"], errors="coerce")

    # These sometimes come in as strings depending on upstream
    df["days_for_shipping_real"] = pd.to_numeric(df["days_for_shipping_real"], errors="coerce")
    df["days_for_shipment_schedule"] = pd.to_numeric(df["days_for_shipment_schedule"], errors="coerce")

    return df

def make_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["delay_days"] = out["days_for_shipping_real"] - out["days_for_shipment_schedule"]
    out["is_delayed"] = (out["delay_days"] > 0).astype(int)
    return out

def run_ranking_diagnostics(y_true, proba, output_dir: str, prefix: str) -> Dict[str, Any]:
    """
    Keeps run_training.py clean by bundling:
      - lift_table
      - top_k_summary
      - printing + saving CSVs
      - returning JSON-friendly results
    """
    lift = lift_table(y_true, proba, n_bins=10)
    topk = top_k_summary(y_true, proba, ks=(0.05, 0.10, 0.20))

    print(f"\n{prefix.upper()} lift table (deciles, bin 1 = highest risk):")
    print(lift.to_string(index=False))

    print(f"\n{prefix.upper()} top-K summary:")
    print(topk.to_string(index=False))

    lift_path = os.path.join(output_dir, f"lift_table_{prefix}.csv")
    topk_path = os.path.join(output_dir, f"topk_summary_{prefix}.csv")

    lift.to_csv(lift_path, index=False)
    topk.to_csv(topk_path, index=False)

    return {
        "lift_path": lift_path,
        "topk_path": topk_path,
        "lift_table": lift.to_dict(orient="records"),
        "topk_summary": topk.to_dict(orient="records"),
    }

def main(
    data_path: str = r"D:\Projects\DataCo Analytics\data\processed\dataco_supply_chain_data.parquet",
    output_dir: str = OUTPUT_DIR,
    threshold: float = 0.5,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    results: Dict[str, Any] = {
        "config": {
            "data_path": data_path,
            "output_dir": output_dir,
            "threshold": threshold,
            "split_strategy": "Train: <=2016-12-31, Test: >=2017-01-01",
            "prediction_moment": "order_time",
        }
    }

    # Load + label + time features

    df = load_parquet(data_path)
    df = make_label(df)
    df = add_time_features(df)

    results["data_shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    results["order_date_range"] = {"min": str(df["order_date"].min()), "max": str(df["order_date"].max())}

    # Label distribution
    dist = df["is_delayed"].value_counts(normalize=True).rename("pct").to_frame()
    dist["pct"] = (dist["pct"] * 100).round(2)

    print("Label distribution (%):")
    print(dist)

    results["label_distribution_pct"] = dist["pct"].to_dict()

    # Split

    train_df, test_df = time_split(df)
    print(f"\nTrain rows: {len(train_df):,} | Test rows: {len(test_df):,}")

    results["split"] = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_order_date_min": str(train_df["order_date"].min()),
        "train_order_date_max": str(train_df["order_date"].max()),
        "test_order_date_min": str(test_df["order_date"].min()),
        "test_order_date_max": str(test_df["order_date"].max()),
    }

    # Feature spec + dropped report

    spec = build_feature_spec(df)

    print("\nFeatures kept:")
    for c in spec.features:
        print("  -", c)

    results["features_kept"] = list(spec.features)
    results["feature_groups"] = {"numeric": list(spec.numeric), "categorical": list(spec.categorical)}

    report = dropped_features_report(df, spec.features)
    print("\nDropped (explicit reasons):")
    for group in ["leakage", "pii", "high_card_text", "id_like"]:
        for item in report[group]:
            print(f"  - {item['col']}: {item['reason']}")

    results["dropped_report"] = report

    # Matrices

    X_train, y_train = train_df[spec.features], train_df["is_delayed"].astype(int)
    X_test, y_test = test_df[spec.features], test_df["is_delayed"].astype(int)

    model_builder = lambda: build_logistic_pipeline(spec.numeric, spec.categorical)

    topk_sel = walk_forward_select_topk(
        df_train_window=train_df,
        features=spec.features,
        target_col="is_delayed",
        date_col="order_date",
        model_builder=model_builder,
        ks=(0.05, 0.10, 0.20),
        min_precision=0.70,
        output_dir=output_dir,
        output_filename="threshold_selection_summary.csv",
    )

    print(f"\nChosen top-K policy from walk-forward (logistic): top {int(topk_sel.chosen_k * 100)}%")
    print(f"Saved walk-forward summary: {topk_sel.summary_path}")

    results["walk_forward_topk_selection"] = {
        "chosen_k": topk_sel.chosen_k,
        "summary_path": topk_sel.summary_path,
    }

    # Logistic Regression

    logit = build_logistic_pipeline(spec.numeric, spec.categorical)
    logit.fit(X_train, y_train)
    proba_logit = logit.predict_proba(X_test)[:, 1]

    logit_metrics = evaluate_binary(y_test, proba_logit, threshold=threshold)
    print("\nLOGISTIC metrics (test):")
    print(logit_metrics)

    results["logistic"] = logit_metrics

    chosen_k = results["walk_forward_topk_selection"]["chosen_k"]

    chosen_policy = top_k_summary(y_test, proba_logit, ks=(chosen_k,))
    print("\nLOGISTIC chosen top-K policy on test:")
    print(chosen_policy.to_string(index=False))

    chosen_path = os.path.join(output_dir, "chosen_topk_policy_logistic_test.csv")
    chosen_policy.to_csv(chosen_path, index=False)
    results["chosen_topk_policy_logistic_test_path"] = chosen_path
    results["chosen_topk_policy_logistic_test"] = chosen_policy.to_dict(orient="records")
    
    coef_tables = filtered_coefficient_table(
        logit,
        X_train=X_train,
        categorical_cols=spec.categorical,
        top_n=15,
        min_count=500,          # tweak: 200 if you want more levels shown
        drop_state_block=True,
    )

    print("\nTop positive coefficients (count-filtered):")
    print(coef_tables["top_positive"].to_string(index=False))
    print("\nTop negative coefficients (count-filtered):")
    print(coef_tables["top_negative"].to_string(index=False))

    results["logistic_coefficients_top_positive"] = coef_tables["top_positive"].to_dict(orient="records")
    results["logistic_coefficients_top_negative"] = coef_tables["top_negative"].to_dict(orient="records")
    results["logistic_coef_min_count_filter"] = 500

    results["logistic_ranking_diagnostics"] = run_ranking_diagnostics(
        y_test, proba_logit, output_dir=output_dir, prefix="logistic"
    )

    # Capacity-based policy (logistic), no extra clutter
    logit_policy = capacity_policy_report(y_test, proba_logit, ks=(0.05, 0.10, 0.20))
    print("\nLOGISTIC capacity policy (top-K slices):")
    print(logit_policy.to_string(index=False))

    logit_policy_payload = save_policy_outputs(
        logit_policy,
        output_dir=output_dir,
        filename_prefix="logistic",
    )

    results["capacity_policy_logistic"] = logit_policy_payload

    # Random Forest 

    cat_rf = [c for c in spec.categorical if c != "order_state"]
    feats_rf = [c for c in spec.features if c != "order_state"]
    num_rf = [c for c in spec.numeric if c in feats_rf]

    rf = build_rf_pipeline(num_rf, cat_rf)
    rf.fit(train_df[feats_rf], y_train)
    proba_rf = rf.predict_proba(test_df[feats_rf])[:, 1]

    rf_metrics = evaluate_binary(y_test, proba_rf, threshold=threshold)
    print("\nRANDOM FOREST metrics (test):")
    print(rf_metrics)

    results["random_forest"] = rf_metrics

    rf_imp = feature_importance(rf, top_n=20)
    print("\nRF feature importance (top 20):")
    print(rf_imp.to_string(index=False))

    results["rf_feature_importance_top20"] = rf_imp.to_dict(orient="records")

    results["random_forest_ranking_diagnostics"] = run_ranking_diagnostics(
        y_test, proba_rf, output_dir=output_dir, prefix="random_forest"
    )

    # Capacity-based policy (random forest)
    rf_policy = capacity_policy_report(y_test, proba_rf, ks=(0.05, 0.10, 0.20))
    print("\nRANDOM FOREST capacity policy (top-K slices):")
    print(rf_policy.to_string(index=False))

    rf_policy_payload = save_policy_outputs(
        rf_policy,
        output_dir=output_dir,
        filename_prefix="random_forest",
    )

    results["capacity_policy_random_forest"] = rf_policy_payload

    # No-leakage checklist

    checklist = [
        "Label built from days_for_shipping_real and days_for_shipment_schedule only",
        "days_for_shipping_real and delay_days excluded from model features",
        "delivery_status and late_delivery_risk excluded (outcome encoding)",
        "shipping_date excluded (future info)",
        "time split by order_date, no shuffle",
        "preprocessing fit only on train via sklearn Pipeline",
    ]

    print("\nNo-leakage checklist:")
    for line in checklist:
        print("  -", line)

    results["no_leakage_checklist"] = checklist

    # Save summary JSON

    out_path = os.path.join(output_dir, "predictive_training_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved: {out_path}")
    return results

if __name__ == "__main__":
    main()