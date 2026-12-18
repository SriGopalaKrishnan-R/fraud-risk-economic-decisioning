"""Model benchmarking, probability calibration, active learning, TreeSHAP, and PSI stability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute imbalance-aware classification and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "precision_at_05": float(precision),
        "recall_at_05": float(recall),
        "f1_at_05": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def train_and_benchmark_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict:
    """Train Logistic Regression, Neural MLP, HistGB, and XGBoost; return OOT test predictions and metrics."""
    pos_count = max(int(y_train.sum()), 1)
    neg_count = int((y_train == 0).sum())
    scale_pos = neg_count / pos_count

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)),
        ]),
        "Neural Network (MLP)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-3,
                batch_size=1024,
                learning_rate_init=1e-3,
                max_iter=35,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=42,
            )),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_depth=6,
            min_samples_leaf=30,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost (CFR Champion)": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    for name, model in models.items():
        if "XGBoost" in name:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model": model,
            "val_prob": val_prob,
            "test_prob": test_prob,
            "val_metrics": compute_binary_metrics(y_val, val_prob),
            "test_metrics": compute_binary_metrics(y_test, test_prob),
        }

    # Post-hoc Platt (Sigmoid) calibration on validation set for champion XGBoost (preserves exact ranking & PR-AUC)
    champ = results["XGBoost (CFR Champion)"]
    val_logits = logit(np.clip(champ["val_prob"], 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    test_logits = logit(np.clip(champ["test_prob"], 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    platt = LogisticRegression(C=10.0, solver="lbfgs")
    platt.fit(val_logits, y_val)
    cal_val_prob = platt.predict_proba(val_logits)[:, 1]
    cal_test_prob = platt.predict_proba(test_logits)[:, 1]

    results["XGBoost (Calibrated)"] = {
        "model": champ["model"],
        "calibrator": platt,
        "val_prob": cal_val_prob,
        "test_prob": cal_test_prob,
        "val_metrics": compute_binary_metrics(y_val, cal_val_prob),
        "test_metrics": compute_binary_metrics(y_test, cal_test_prob),
    }
    return results


def run_active_learning_simulation(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    seed_size: int = 1500,
    batch_sizes: tuple[int, ...] = (1500, 2500, 4000, 6000, 9000, 12000),
) -> pd.DataFrame:
    """Compare Uncertainty Sampling (Active Learning) vs. Random Sampling under fixed analyst label budgets."""
    rng = np.random.default_rng(42)
    n_pool = len(X_train)

    # Guarantee initial seed has positive fraud examples
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    init_pos = rng.choice(pos_idx, size=min(15, len(pos_idx)), replace=False)
    init_neg = rng.choice(neg_idx, size=seed_size - len(init_pos), replace=False)
    base_seed = np.concatenate([init_pos, init_neg])

    rows = []
    for strategy in ("Uncertainty Sampling (Active)", "Random Sampling (Baseline)"):
        labeled_mask = np.zeros(n_pool, dtype=bool)
        labeled_mask[base_seed] = True

        for target_budget in batch_sizes:
            current_n = int(labeled_mask.sum())
            if current_n < target_budget:
                needed = target_budget - current_n
                unlabeled_idx = np.where(~labeled_mask)[0]
                if strategy.startswith("Random"):
                    chosen = rng.choice(unlabeled_idx, size=needed, replace=False)
                else:
                    # Query highest binary Shannon entropy predictions from current model
                    X_u = X_train.iloc[unlabeled_idx]
                    p_u = np.clip(clf.predict_proba(X_u)[:, 1], 1e-6, 1 - 1e-6)
                    entropy = -(p_u * np.log2(p_u) + (1 - p_u) * np.log2(1 - p_u))
                    top_k = np.argpartition(entropy, -needed)[-needed:]
                    chosen = unlabeled_idx[top_k]
                labeled_mask[chosen] = True

            X_l = X_train.iloc[labeled_mask]
            y_l = y_train[labeled_mask]
            spw = max(int((y_l == 0).sum()), 1) / max(int(y_l.sum()), 1)
            clf = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.08,
                scale_pos_weight=spw,
                tree_method="hist",
                n_jobs=-1,
                random_state=42,
            )
            clf.fit(X_l, y_l, verbose=False)
            test_prob = clf.predict_proba(X_test)[:, 1]
            rows.append({
                "strategy": strategy,
                "labels_queried": int(labeled_mask.sum()),
                "frauds_discovered_in_pool": int(y_l.sum()),
                "oot_pr_auc": float(average_precision_score(y_test, test_prob)),
                "oot_roc_auc": float(roc_auc_score(y_test, test_prob)),
            })
    return pd.DataFrame(rows)


def compute_exact_treeshap(
    xgb_model: xgb.XGBClassifier,
    X_sample: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute exact TreeSHAP values using XGBoost native pred_contribs."""
    dmat = xgb.DMatrix(X_sample)
    contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)
    shap_values = contribs[:, :-1]  # last column is bias term
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    imp_df = (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return shap_values, imp_df


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins on expected distribution."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts = np.histogram(expected, bins=edges)[0] / len(expected)
    act_counts = np.histogram(actual, bins=edges)[0] / len(actual)
    exp_counts = np.clip(exp_counts, 1e-6, None)
    act_counts = np.clip(act_counts, 1e-6, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))
