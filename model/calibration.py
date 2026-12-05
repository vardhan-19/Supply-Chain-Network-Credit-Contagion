"""
model/calibration.py
====================
Post-hoc probability calibration and King-Zeng prior-odds adjustment.

Implements:
  1. Platt / Temperature logit scaling with positivity constraint a = 1/T > 0:
       p_distress(x) = sigmoid(a * margin + b), where margin = logit_1 - logit_0
     minimizing L2-regularized binary cross-entropy strictly on validation/OOF
     margins.
  2. King & Zeng (2001) closed-form log-odds prior-shift correction mapping
     sample distress probability P_distress (anchored at tau_empirical) to an
     annualized Through-The-Cycle 1Y Probability of Default (PD_ttc at tau_ttc=0.02):
       logit(PD_ttc) = logit(P_distress) + logit(tau_ttc) - logit(tau_empirical)
  3. Proper scoring rules & calibration metrics: Brier Score, PR-AUC, ROC-AUC,
     F1, and uniform-bin Expected Calibration Error (ECE).
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def fit_platt_temperature(
    margins: np.ndarray,
    labels: np.ndarray,
    l2_reg: float = 0.05,
    min_temp: float = 1.0,
) -> tuple[float, float]:
    """
    Fit constrained Platt / Temperature parameters (T >= min_temp, B) minimizing
    regularized negative log-likelihood over logit margins:
        p = expit(margin / T + B)
    Returns (T, B). Enforcing T >= min_temp prevents small-sample in-sample
    over-sharpening into degenerate {0, 1} point masses.
    """
    m = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    max_a = 1.0 / max(float(min_temp), 1e-6)

    def loss_fn(params):
        log_a, b = params
        a = min(float(np.exp(np.clip(log_a, -5.0, 5.0))), max_a)
        z = np.clip(a * m + b, -30.0, 30.0)
        p = expit(z)
        eps = 1e-12
        nll = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
        reg = 0.5 * l2_reg * ((a - min(0.5, max_a)) ** 2 + (b + 1.0) ** 2)
        return float(nll + reg)

    res = minimize(loss_fn, x0=np.array([np.log(min(0.5, max_a)), -0.7]), method="BFGS")
    log_a_opt, b_opt = res.x
    a_opt = min(float(np.exp(np.clip(log_a_opt, -5.0, 5.0))), max_a)
    T_opt = 1.0 / max(a_opt, 1e-6)
    return float(T_opt), float(b_opt)


def predict_platt_temperature(margins: np.ndarray, T: float, B: float) -> np.ndarray:
    """Apply calibrated (T, B) scaling to raw class logit margins."""
    m = np.asarray(margins, dtype=np.float64)
    a = 1.0 / max(float(T), 1e-6)
    return expit(np.clip(a * m + float(B), -30.0, 30.0))


def king_zeng_prior_shift(
    p_distress: np.ndarray,
    tau_empirical: float,
    tau_ttc: float = 0.02,
) -> np.ndarray:
    """
    King & Zeng (2001) prior correction translating empirical proxy-distress
    probabilities P_distress (mean ~ tau_empirical) onto a Through-The-Cycle
    annualized default prior tau_ttc = 0.02 while preserving exact rank order.
    """
    eps = 1e-9
    p_clip = np.clip(np.asarray(p_distress, dtype=np.float64), eps, 1.0 - eps)
    shift = float(logit(np.clip(tau_ttc, eps, 1.0 - eps)) - logit(np.clip(tau_empirical, eps, 1.0 - eps)))
    return expit(logit(p_clip) + shift)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute quantile/uniform-width Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_t[mask].mean())
            conf = float(y_p[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    tau_empirical: float | None = None,
) -> dict:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, Brier, NLL, and ECE."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_p >= threshold).astype(int)
    tau_emp = float(y_t.mean()) if tau_empirical is None else float(tau_empirical)
    return {
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 6),
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 6),
        "f1": round(float(f1_score(y_t, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 6),
        "brier": round(float(brier_score_loss(y_t, y_p)), 6),
        "nll": round(float(log_loss(y_t, y_p)), 6),
        "ece": round(float(expected_calibration_error(y_t, y_p, n_bins=10)), 6),
        "mean_pred_prob": round(float(y_p.mean()), 6),
        "mean_abs_cal_gap": round(float(abs(y_p.mean() - tau_emp)), 6),
    }
