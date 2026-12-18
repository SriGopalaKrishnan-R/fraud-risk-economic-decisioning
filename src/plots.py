"""Publication-grade visualizations for Fraud Risk & Economic Decisioning."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

# Consistent executive color palette
NAVY = "#00175A"
BLUE = "#006FCF"
TEAL = "#00875A"
RED = "#D9381E"
AMBER = "#D97706"
SLATE = "#64748B"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.7)


def plot_eda_fraud_patterns(df: pd.DataFrame, cohort_sql: pd.DataFrame, out_dir: Path) -> None:
    """Figure 1: Hourly fraud seasonality, amount tier exposure, and log-amount density."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Fraud rate and volume by hour of day
    hourly = (
        df.assign(hr=np.floor(df["hour_of_day"]).astype(int))
        .groupby("hr", as_index=False)
        .agg(tx_count=("Class", "count"), fraud_rate=("Class", "mean"))
    )
    ax = axes[0]
    _style_ax(ax)
    ax.bar(hourly["hr"], hourly["tx_count"] / 1000.0, color="#CBD5E1", alpha=0.85, label="Tx Volume (k)")
    ax.set_xlabel("Hour of Day (Elapsed Cycle)", fontsize=10)
    ax.set_ylabel("Transaction Volume (Thousands)", fontsize=10, color=SLATE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(hourly["hr"], hourly["fraud_rate"] * 100.0, color=RED, marker="o", markersize=3.5, linewidth=2.0, label="Fraud Rate (%)")
    ax2.set_ylabel("Fraud Rate (%)", fontsize=10, color=RED)
    ax.set_title("A. Nighttime Spike in Fraud Rate", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.set_xticks(range(0, 24, 4))

    # Panel B: SQL Amount Tier Fraud Exposure
    ax = axes[1]
    _style_ax(ax)
    tiers = cohort_sql["amount_tier"].str.replace(r"^\d_", "", regex=True)
    bars = ax.bar(tiers, cohort_sql["fraud_rate_pct"], color=[BLUE, TEAL, AMBER, RED], width=0.58)
    for bar, exp in zip(bars, cohort_sql["fraud_exposure_eur"]):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.015,
            f"{h:.2f}%\n(€{exp/1000:.1f}k)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_ylim(0, max(cohort_sql["fraud_rate_pct"]) * 1.32)
    ax.set_ylabel("Fraud Rate (%)", fontsize=10)
    ax.set_title("B. Fraud Rate & Exposure by Ticket Tier", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.tick_params(axis="x", labelsize=8.5, rotation=12)

    # Panel C: Log Amount Density (Card-Testing vs High-Ticket)
    ax = axes[2]
    _style_ax(ax)
    legit_log = np.log1p(df.loc[df["Class"] == 0, "Amount"])
    fraud_log = np.log1p(df.loc[df["Class"] == 1, "Amount"])
    bins = np.linspace(0, 8.5, 36)
    ax.hist(legit_log, bins=bins, density=True, alpha=0.45, color=BLUE, label="Legitimate (99.83%)")
    ax.hist(fraud_log, bins=bins, density=True, alpha=0.60, color=RED, label="Fraud (0.17%)")
    ax.set_xlabel("log(1 + Transaction Amount €)", fontsize=10)
    ax.set_ylabel("Probability Density", fontsize=10)
    ax.set_title("C. Card-Testing Micro-Tx vs. High-Value Tail", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle(
        "Credit Card Fraud Risk Profile — Real-World Transaction Behavior (N = 284,807)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "01_eda_fraud_patterns.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_benchmark_and_active_learning(
    results: dict,
    y_test: np.ndarray,
    al_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 2: Out-of-time Precision-Recall, ROC curves, and Active Learning label efficiency."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    palette = {
        "Logistic Regression": SLATE,
        "Neural Network (MLP)": AMBER,
        "HistGradientBoosting": TEAL,
        "XGBoost (CFR Champion)": BLUE,
        "XGBoost (Calibrated)": NAVY,
    }

    # Panel A: Precision-Recall Curve
    ax = axes[0]
    _style_ax(ax)
    for name, res in results.items():
        if name == "XGBoost (Calibrated)":
            continue
        prec, rec, _ = precision_recall_curve(y_test, res["test_prob"])
        ap = res["test_metrics"]["pr_auc"]
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})", color=palette[name], linewidth=2.0)
    base_rate = float(np.mean(y_test))
    ax.axhline(base_rate, linestyle=":", color=RED, linewidth=1.2, label=f"Baseline ({base_rate*100:.2f}%)")
    ax.set_xlabel("Recall (Fraud Capture Rate)", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_title("A. OOT Precision-Recall Curve (Primary)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    # Panel B: ROC Curve
    ax = axes[1]
    _style_ax(ax)
    for name, res in results.items():
        if name == "XGBoost (Calibrated)":
            continue
        fpr, tpr, _ = roc_curve(y_test, res["test_prob"])
        auc = res["test_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=palette[name], linewidth=2.0)
    ax.plot([0, 1], [0, 1], linestyle=":", color=SLATE, linewidth=1.0)
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.set_title("B. OOT ROC-AUC Comparison", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # Panel C: Active Learning Curve
    ax = axes[2]
    _style_ax(ax)
    for strat, col, mk in [
        ("Uncertainty Sampling (Active)", BLUE, "o"),
        ("Random Sampling (Baseline)", SLATE, "s"),
    ]:
        sub = al_df[al_df["strategy"] == strat]
        ax.plot(
            sub["labels_queried"] / 1000.0,
            sub["oot_pr_auc"],
            marker=mk,
            linewidth=2.2,
            color=col,
            label=strat,
        )
    ax.set_xlabel("Manual Fraud Labels Queried (Thousands)", fontsize=10)
    ax.set_ylabel("Out-of-Time PR-AUC", fontsize=10)
    ax.set_title("C. Active Learning Label Efficiency", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Out-of-Time Model Benchmark & Active Learning Analyst Efficiency (Final 20% Chronological Split)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "02_model_benchmark_and_active_learning.png", bbox_inches="tight")
    plt.close(fig)


def plot_economic_decision_engine(
    sweep_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 3: Economic net savings vs. disruption tradeoff & 3-tier decision policy impact."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0), dpi=300)

    # Panel A: Threshold Sweep (Net Savings vs False Decline Disruption)
    ax = axes[0]
    _style_ax(ax)
    ax.plot(
        sweep_df["t_decline"],
        sweep_df["incremental_savings_vs_approve_all_eur"],
        color=BLUE,
        linewidth=2.3,
        label="Incremental Net Savings (€)",
    )
    best_idx = sweep_df["incremental_savings_vs_approve_all_eur"].idxmax()
    best_row = sweep_df.loc[best_idx]
    ax.axvline(best_row["t_decline"], color=TEAL, linestyle="--", linewidth=1.4)
    ax.scatter([best_row["t_decline"]], [best_row["incremental_savings_vs_approve_all_eur"]], color=TEAL, s=60, zorder=5)
    ax.annotate(
        f"Binary Opt t={best_row['t_decline']:.2f}\n+€{best_row['incremental_savings_vs_approve_all_eur']:,.0f}",
        xy=(best_row["t_decline"], best_row["incremental_savings_vs_approve_all_eur"]),
        xytext=(max(best_row["t_decline"] - 0.36, 0.08), best_row["incremental_savings_vs_approve_all_eur"] * 0.45),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=TEAL,
    )
    ax.set_xlabel("Decline Probability Threshold (Calibrated P(Fraud))", fontsize=10)
    ax.set_ylabel("Incremental Net Savings vs. Approve All (€)", fontsize=10, color=BLUE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(
        sweep_df["t_decline"],
        sweep_df["false_decline_rate_bps"],
        color=RED,
        linewidth=1.8,
        linestyle="-.",
        label="False Decline Rate (bps)",
    )
    ax2.set_ylabel("False Decline Rate (bps of Good Tx)", fontsize=10, color=RED)
    ax.set_title("A. Economic Value vs. Good-Customer Disruption", fontsize=11, fontweight="bold", color=NAVY, pad=10)

    # Panel B: Policy Strategy Comparison Bar Chart
    ax = axes[1]
    _style_ax(ax)
    policies = policy_df["policy"].tolist()
    savings = policy_df["incremental_savings_vs_approve_all_eur"].tolist()
    disruption = policy_df["good_spend_disruption_pct"].tolist()
    colors = [SLATE, AMBER, BLUE, TEAL, NAVY]
    bars = ax.bar(policies, savings, color=colors[: len(policies)], width=0.55)
    for bar, sav, dis in zip(bars, savings, disruption):
        h = bar.get_height()
        offset = 180 if h >= 0 else -450
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"€{sav:,.0f}\n(Disrupt: {dis:.3f}%)",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_ylim(min(0, min(savings) * 1.25), max(savings) * 1.25)
    ax.set_ylabel("OOT Incremental Economic Savings (€)", fontsize=10)
    ax.set_title("B. 3-Tier Engine Maximizes Profit & Protects Good Spend", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.tick_params(axis="x", labelsize=8.5, rotation=10)

    fig.suptitle(
        "CFR Economic Decision Logic — Minimizing Fraud Loss Without Disrupting Good Cardholders",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_economic_decision_engine.png", bbox_inches="tight")
    plt.close(fig)


def plot_shap_calibration_stability(
    imp_df: pd.DataFrame,
    y_test: np.ndarray,
    raw_prob: np.ndarray,
    cal_prob: np.ndarray,
    psi_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Figure 4: Exact TreeSHAP drivers, Isotonic Calibration curve, and Train->OOT PSI audit."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # Panel A: Top 12 TreeSHAP Drivers
    ax = axes[0]
    _style_ax(ax)
    top12 = imp_df.head(12).iloc[::-1]
    ax.barh(top12["feature"], top12["mean_abs_shap"], color=BLUE, height=0.65)
    ax.set_xlabel("Mean |TreeSHAP Value| (Log-Odds Impact)", fontsize=10)
    ax.set_title("A. Top 12 Fraud Drivers (Exact TreeSHAP)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.tick_params(axis="y", labelsize=8.5)

    # Panel B: Reliability / Calibration Curve
    ax = axes[1]
    _style_ax(ax)
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, raw_prob, n_bins=10, strategy="uniform")
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, cal_prob, n_bins=10, strategy="uniform")
    ax.plot([0, 1], [0, 1], linestyle=":", color=SLATE, label="Perfect Calibration")
    ax.plot(prob_pred_raw, prob_true_raw, marker="s", color=AMBER, linewidth=1.8, label="XGBoost Raw (Weighted)")
    ax.plot(prob_pred_cal, prob_true_cal, marker="o", color=TEAL, linewidth=2.2, label="Platt Calibrated")
    ax.set_xlabel("Mean Predicted Fraud Probability", fontsize=10)
    ax.set_ylabel("Observed Fraud Fraction", fontsize=10)
    ax.set_title("B. Posterior Probability Calibration", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel C: Population Stability Index (PSI) Train vs OOT Test
    ax = axes[2]
    _style_ax(ax)
    psi_plot = psi_df.sort_values("psi", ascending=True)
    bar_cols = [TEAL if p < 0.10 else (AMBER if p < 0.25 else RED) for p in psi_plot["psi"]]
    ax.barh(psi_plot["item"], psi_plot["psi"], color=bar_cols, height=0.6)
    ax.axvline(0.10, color=AMBER, linestyle="--", linewidth=1.2, label="Watch Threshold (0.10)")
    ax.axvline(0.25, color=RED, linestyle="--", linewidth=1.2, label="Drift Alert (0.25)")
    ax.set_xlabel("Population Stability Index (PSI)", fontsize=10)
    ax.set_title("C. Out-of-Time Stability Audit (PSI)", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.tick_params(axis="y", labelsize=8.5)

    fig.suptitle(
        "Model Governance, Explainability & Production Validation (TreeSHAP, Calibration & PSI)",
        fontsize=13,
        fontweight="bold",
        color=NAVY,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "04_shap_calibration_stability.png", bbox_inches="tight")
    plt.close(fig)
