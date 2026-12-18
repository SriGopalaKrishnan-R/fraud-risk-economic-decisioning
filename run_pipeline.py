"""End-to-end execution script for Project 01: Fraud Risk & Economic Decisioning."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_features import (
    engineer_features,
    get_feature_columns,
    run_sql_cohort_profile,
    temporal_train_val_test_split,
)
from src.economics import (
    evaluate_bayesian_ev_policy,
    evaluate_three_tier_policy,
    optimize_three_tier_thresholds,
    sweep_binary_thresholds,
)
from src.models import (
    compute_exact_treeshap,
    compute_psi,
    run_active_learning_simulation,
    train_and_benchmark_models,
)
from src.plots import (
    plot_eda_fraud_patterns,
    plot_economic_decision_engine,
    plot_model_benchmark_and_active_learning,
    plot_shap_calibration_stability,
)


def main() -> None:
    proj_dir = Path(__file__).resolve().parent
    local_data = proj_dir / "data" / "creditcard.csv"
    data_path = local_data if local_data.exists() else proj_dir.parent / "data" / "creditcard.csv"
    fig_dir = proj_dir / "figures"
    out_dir = proj_dir / "outputs"
    fig_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    print("[1/6] Running DuckDB SQL cohort profiling & causal feature engineering...")
    cohort_sql = run_sql_cohort_profile(str(data_path))
    cohort_sql.to_csv(out_dir / "sql_amount_cohort_profile.csv", index=False)

    raw_df = pd.read_csv(data_path)
    feat_df = engineer_features(raw_df)
    train_df, val_df, test_df = temporal_train_val_test_split(feat_df, train_frac=0.70, val_frac=0.10)
    feat_cols = get_feature_columns(feat_df)

    X_train, y_train = train_df[feat_cols], train_df["Class"].to_numpy()
    X_val, y_val = val_df[feat_cols], val_df["Class"].to_numpy()
    X_test, y_test = test_df[feat_cols], test_df["Class"].to_numpy()

    print(
        f"Temporal splits -> Train: {len(train_df):,} ({int(y_train.sum())} frauds) | "
        f"Val: {len(val_df):,} ({int(y_val.sum())} frauds) | "
        f"OOT Test: {len(test_df):,} ({int(y_test.sum())} frauds)"
    )

    print("[2/6] Training & benchmarking Logistic Regression, Neural MLP, HistGB, and XGBoost...")
    results = train_and_benchmark_models(X_train, y_train, X_val, y_val, X_test, y_test)
    benchmark_rows = []
    for name, res in results.items():
        m = res["test_metrics"]
        benchmark_rows.append({"model": name, **m})
    bench_df = pd.DataFrame(benchmark_rows)
    bench_df.to_csv(out_dir / "model_benchmark_oot.csv", index=False)
    print(bench_df[["model", "pr_auc", "roc_auc", "brier", "precision_at_05", "recall_at_05"]].to_string(index=False))

    print("[3/6] Running Active Learning simulation (Uncertainty Sampling vs. Random)...")
    al_df = run_active_learning_simulation(X_train, y_train, X_test, y_test)
    al_df.to_csv(out_dir / "active_learning_curve.csv", index=False)

    print("[4/6] Optimizing 3-Tier CFR Economic Decision Engine on Validation -> Evaluating OOT...")
    cal_val_prob = results["XGBoost (Calibrated)"]["val_prob"]
    cal_test_prob = results["XGBoost (Calibrated)"]["test_prob"]
    amt_val = val_df["Amount"].to_numpy()
    amt_test = test_df["Amount"].to_numpy()

    val_sweep = sweep_binary_thresholds(y_val, amt_val, cal_val_prob)
    opt_bin_t = float(val_sweep.loc[val_sweep["incremental_savings_vs_approve_all_eur"].idxmax(), "t_decline"])
    t_stepup, t_decline = optimize_three_tier_thresholds(y_val, amt_val, cal_val_prob, max_disruption_pct=0.25)

    test_sweep = sweep_binary_thresholds(y_test, amt_test, cal_test_prob)
    test_sweep.to_csv(out_dir / "threshold_sweep_oot.csv", index=False)

    policies = [
        ("Naive p>=0.50", 0.50, 0.50),
        ("Binary Econ Opt", opt_bin_t, opt_bin_t),
        ("3-Tier Static", t_stepup, t_decline),
    ]
    policy_rows = []
    # Include Approve All baseline explicitly
    approve_all = evaluate_three_tier_policy(y_test, amt_test, cal_test_prob, 1.01, 1.01)
    policy_rows.append({"policy": "Approve All", **approve_all})
    for label, ts, td in policies:
        res = evaluate_three_tier_policy(y_test, amt_test, cal_test_prob, ts, td)
        policy_rows.append({"policy": label, **res})
    bayes_ev = evaluate_bayesian_ev_policy(y_test, amt_test, cal_test_prob)
    policy_rows.append({"policy": "Bayesian EV 3-Tier", **bayes_ev})
    policy_df = pd.DataFrame(policy_rows)
    policy_df.to_csv(out_dir / "economic_policy_comparison.csv", index=False)
    print(
        policy_df[
            [
                "policy",
                "t_stepup",
                "t_decline",
                "incremental_savings_vs_approve_all_eur",
                "fraud_dollar_capture_pct",
                "good_spend_disruption_pct",
            ]
        ].to_string(index=False)
    )

    print("[5/6] Computing exact TreeSHAP explanations & Out-of-Time PSI stability audit...")
    xgb_champ = results["XGBoost (CFR Champion)"]["model"]
    sample_idx = np.random.default_rng(42).choice(len(X_test), size=min(10000, len(X_test)), replace=False)
    _, imp_df = compute_exact_treeshap(xgb_champ, X_test.iloc[sample_idx])
    imp_df.to_csv(out_dir / "treeshap_importance.csv", index=False)

    # PSI on calibrated score & top engineered/latent features
    train_raw_prob = xgb_champ.predict_proba(X_train)[:, 1]
    test_raw_prob = results["XGBoost (CFR Champion)"]["test_prob"]
    psi_items = [("Calibrated Score", train_raw_prob, test_raw_prob)]
    for col in ["Amount", "v_fraud_composite", "v_l2_norm", "V14", "V12", "V17", "amt_zscore_100"]:
        psi_items.append((col, train_df[col].to_numpy(), test_df[col].to_numpy()))
    psi_df = pd.DataFrame([{"item": name, "psi": compute_psi(exp, act)} for name, exp, act in psi_items])
    psi_df.to_csv(out_dir / "psi_report.csv", index=False)

    print("[6/6] Rendering publication-grade visualizations to figures/...")
    plot_eda_fraud_patterns(feat_df, cohort_sql, fig_dir)
    plot_model_benchmark_and_active_learning(results, y_test, al_df, fig_dir)
    plot_economic_decision_engine(test_sweep, policy_df, fig_dir)
    plot_shap_calibration_stability(imp_df, y_test, test_raw_prob, cal_test_prob, psi_df, fig_dir)

    summary = {
        "dataset": "creditcard.csv",
        "total_rows": int(len(feat_df)),
        "total_frauds": int(feat_df["Class"].sum()),
        "oot_test_rows": int(len(test_df)),
        "oot_test_frauds": int(y_test.sum()),
        "optimal_binary_threshold": opt_bin_t,
        "optimal_three_tier_thresholds": {"t_stepup": t_stepup, "t_decline": t_decline},
        "top_5_shap_features": imp_df.head(5).to_dict(orient="records"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("Done! All artifacts and figures generated in:", proj_dir)


if __name__ == "__main__":
    main()
