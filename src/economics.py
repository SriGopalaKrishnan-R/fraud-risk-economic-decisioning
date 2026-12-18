"""CFR transaction-level economic payoff engine and 3-tier decision policy optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd


# Economic payoff parameters (EUR per transaction, calibrated to card network unit economics)
INTERCHANGE_MARGIN_RATE = 0.020   # 2.0% net interchange + merchant fee on approved legitimate spend
FALSE_DECLINE_FRICTION_EUR = 25.0 # Customer disruption / top-of-wallet attrition cost per false decline
STEPUP_PASS_RATE = 0.85           # 85% of legit cardholders complete 2FA/OTP smoothly
STEPUP_FRICTION_EUR = 18.0        # Friction cost when a legit cardholder abandons after step-up challenge
STEPUP_FRAUD_CATCH_RATE = 0.90    # Step-up 2FA blocks 90% of fraudulent attempts
STEPUP_OPS_COST_EUR = 1.50        # SMS / OTP / automated challenge cost
DECLINE_OPS_COST_EUR = 3.00       # Alert logging / automated decline ops cost


def evaluate_three_tier_policy(
    y_true: np.ndarray,
    amounts: np.ndarray,
    probs: np.ndarray,
    t_stepup: float,
    t_decline: float,
) -> dict:
    """Evaluate Net Economic Value and customer disruption under a 3-tier policy.

    Actions:
      - probs < t_stepup              -> Approve
      - t_stepup <= probs < t_decline -> Step-Up Challenge (2FA/OTP)
      - probs >= t_decline            -> Hard Decline
    """
    approve = probs < t_stepup
    stepup = (probs >= t_stepup) & (probs < t_decline)
    decline = probs >= t_decline

    is_fraud = y_true == 1
    is_legit = ~is_fraud

    # Legit transaction economics
    legit_approve_val = np.sum(INTERCHANGE_MARGIN_RATE * amounts[is_legit & approve])
    legit_stepup_val = np.sum(
        STEPUP_PASS_RATE * INTERCHANGE_MARGIN_RATE * amounts[is_legit & stepup]
        - (1.0 - STEPUP_PASS_RATE) * STEPUP_FRICTION_EUR
        - STEPUP_OPS_COST_EUR
    )
    legit_decline_val = np.sum(
        -INTERCHANGE_MARGIN_RATE * amounts[is_legit & decline] - FALSE_DECLINE_FRICTION_EUR
    )

    # Fraud transaction economics (approve = 100% loss; stepup = 10% slips; decline = saved minus ops cost)
    fraud_approve_val = np.sum(-amounts[is_fraud & approve])
    fraud_stepup_val = np.sum(
        -(1.0 - STEPUP_FRAUD_CATCH_RATE) * amounts[is_fraud & stepup] - STEPUP_OPS_COST_EUR
    )
    fraud_decline_val = np.sum(-DECLINE_OPS_COST_EUR * np.ones(np.sum(is_fraud & decline)))

    net_value = float(
        legit_approve_val
        + legit_stepup_val
        + legit_decline_val
        + fraud_approve_val
        + fraud_stepup_val
        + fraud_decline_val
    )

    # Baseline "Approve All" net value for savings comparison
    baseline_net = float(
        np.sum(INTERCHANGE_MARGIN_RATE * amounts[is_legit]) - np.sum(amounts[is_fraud])
    )
    fraud_loss_incurred = float(
        np.sum(amounts[is_fraud & approve])
        + (1.0 - STEPUP_FRAUD_CATCH_RATE) * np.sum(amounts[is_fraud & stepup])
    )
    total_fraud_exposure = float(np.sum(amounts[is_fraud]))
    fraud_dollars_saved = total_fraud_exposure - fraud_loss_incurred

    n_legit = max(int(np.sum(is_legit)), 1)
    n_fraud = max(int(np.sum(is_fraud)), 1)
    false_declines = int(np.sum(is_legit & decline))
    legit_challenged = int(np.sum(is_legit & stepup))
    frauds_intervened = int(np.sum(is_fraud & (stepup | decline)))

    return {
        "t_stepup": float(t_stepup),
        "t_decline": float(t_decline),
        "net_economic_value_eur": net_value,
        "incremental_savings_vs_approve_all_eur": net_value - baseline_net,
        "fraud_dollars_saved_eur": fraud_dollars_saved,
        "fraud_dollar_capture_pct": 100.0 * fraud_dollars_saved / max(total_fraud_exposure, 1e-9),
        "fraud_tx_capture_pct": 100.0 * frauds_intervened / n_fraud,
        "false_decline_count": false_declines,
        "false_decline_rate_bps": 10000.0 * false_declines / n_legit,
        "good_spend_disruption_pct": 100.0 * (false_declines + (1.0 - STEPUP_PASS_RATE) * legit_challenged) / n_legit,
        "stepup_rate_pct": 100.0 * float(np.mean(stepup)),
        "decline_rate_pct": 100.0 * float(np.mean(decline)),
    }


def evaluate_bayesian_ev_policy(
    y_true: np.ndarray,
    amounts: np.ndarray,
    probs: np.ndarray,
) -> dict:
    """Bayesian Expected-Value 3-tier decisioning: choose action maximizing E[Net Value | p_i, Amount_i]."""
    # Expected net value for each action per transaction given calibrated posterior p = P(Fraud | x)
    ev_approve = (1.0 - probs) * (INTERCHANGE_MARGIN_RATE * amounts) - probs * amounts
    ev_stepup = (
        (1.0 - probs) * (
            STEPUP_PASS_RATE * INTERCHANGE_MARGIN_RATE * amounts
            - (1.0 - STEPUP_PASS_RATE) * STEPUP_FRICTION_EUR
            - STEPUP_OPS_COST_EUR
        )
        + probs * (-(1.0 - STEPUP_FRAUD_CATCH_RATE) * amounts - STEPUP_OPS_COST_EUR)
    )
    ev_decline = (
        (1.0 - probs) * (-INTERCHANGE_MARGIN_RATE * amounts - FALSE_DECLINE_FRICTION_EUR)
        + probs * (-DECLINE_OPS_COST_EUR)
    )

    ev_stack = np.vstack([ev_approve, ev_stepup, ev_decline])  # shape (3, N)
    action = np.argmax(ev_stack, axis=0)  # 0=Approve, 1=StepUp, 2=Decline
    approve = action == 0
    stepup = action == 1
    decline = action == 2

    is_fraud = y_true == 1
    is_legit = ~is_fraud

    legit_approve_val = np.sum(INTERCHANGE_MARGIN_RATE * amounts[is_legit & approve])
    legit_stepup_val = np.sum(
        STEPUP_PASS_RATE * INTERCHANGE_MARGIN_RATE * amounts[is_legit & stepup]
        - (1.0 - STEPUP_PASS_RATE) * STEPUP_FRICTION_EUR
        - STEPUP_OPS_COST_EUR
    )
    legit_decline_val = np.sum(
        -INTERCHANGE_MARGIN_RATE * amounts[is_legit & decline] - FALSE_DECLINE_FRICTION_EUR
    )
    fraud_approve_val = np.sum(-amounts[is_fraud & approve])
    fraud_stepup_val = np.sum(
        -(1.0 - STEPUP_FRAUD_CATCH_RATE) * amounts[is_fraud & stepup] - STEPUP_OPS_COST_EUR
    )
    fraud_decline_val = np.sum(-DECLINE_OPS_COST_EUR * np.ones(np.sum(is_fraud & decline)))

    net_value = float(
        legit_approve_val + legit_stepup_val + legit_decline_val
        + fraud_approve_val + fraud_stepup_val + fraud_decline_val
    )
    baseline_net = float(np.sum(INTERCHANGE_MARGIN_RATE * amounts[is_legit]) - np.sum(amounts[is_fraud]))
    fraud_loss_incurred = float(
        np.sum(amounts[is_fraud & approve])
        + (1.0 - STEPUP_FRAUD_CATCH_RATE) * np.sum(amounts[is_fraud & stepup])
    )
    total_fraud_exposure = float(np.sum(amounts[is_fraud]))
    fraud_dollars_saved = total_fraud_exposure - fraud_loss_incurred

    n_legit = max(int(np.sum(is_legit)), 1)
    n_fraud = max(int(np.sum(is_fraud)), 1)
    false_declines = int(np.sum(is_legit & decline))
    legit_challenged = int(np.sum(is_legit & stepup))
    frauds_intervened = int(np.sum(is_fraud & (stepup | decline)))

    return {
        "t_stepup": np.nan,
        "t_decline": np.nan,
        "net_economic_value_eur": net_value,
        "incremental_savings_vs_approve_all_eur": net_value - baseline_net,
        "fraud_dollars_saved_eur": fraud_dollars_saved,
        "fraud_dollar_capture_pct": 100.0 * fraud_dollars_saved / max(total_fraud_exposure, 1e-9),
        "fraud_tx_capture_pct": 100.0 * frauds_intervened / n_fraud,
        "false_decline_count": false_declines,
        "false_decline_rate_bps": 10000.0 * false_declines / n_legit,
        "good_spend_disruption_pct": 100.0 * (false_declines + (1.0 - STEPUP_PASS_RATE) * legit_challenged) / n_legit,
        "stepup_rate_pct": 100.0 * float(np.mean(stepup)),
        "decline_rate_pct": 100.0 * float(np.mean(decline)),
    }


def sweep_binary_thresholds(
    y_true: np.ndarray,
    amounts: np.ndarray,
    probs: np.ndarray,
) -> pd.DataFrame:
    """Sweep binary decline thresholds (no step-up band, i.e., t_stepup == t_decline)."""
    thresholds = np.unique(np.concatenate([
        np.linspace(0.005, 0.20, 40),
        np.linspace(0.20, 0.98, 40),
    ]))
    rows = [evaluate_three_tier_policy(y_true, amounts, probs, t, t) for t in thresholds]
    return pd.DataFrame(rows)


def optimize_three_tier_thresholds(
    y_val: np.ndarray,
    amt_val: np.ndarray,
    prob_val: np.ndarray,
    max_disruption_pct: float = 0.25,
) -> tuple[float, float]:
    """Find optimal (t_stepup, t_decline) on validation set maximizing net value under customer-experience cap."""
    grid_step = np.linspace(0.02, 0.50, 35)
    grid_decl = np.linspace(0.10, 0.95, 35)
    best_val = -np.inf
    best_pair = (0.15, 0.65)
    for ts in grid_step:
        for td in grid_decl:
            if td <= ts + 0.03:
                continue
            res = evaluate_three_tier_policy(y_val, amt_val, prob_val, ts, td)
            if res["good_spend_disruption_pct"] <= max_disruption_pct:
                if res["net_economic_value_eur"] > best_val:
                    best_val = res["net_economic_value_eur"]
                    best_pair = (float(ts), float(td))
    return best_pair
