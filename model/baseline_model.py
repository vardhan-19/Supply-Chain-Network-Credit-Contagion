"""
model/baseline_model.py
=======================
5-fold StratifiedGroupKFold Logistic Regression baseline evaluated over shared
corporate-ownership CV splits in model/evaluation/cv_splits.json, fitting
StandardScaler strictly per training fold with out-of-fold Platt calibration.
Writes model/evaluation/baseline_metrics.json.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gnn_dataset import CONTINUOUS_FEATURE_COLS, extract_raw_feature_matrix
from model.cv_splits import load_cv_splits
from model.calibration import (
    fit_platt_temperature,
    predict_platt_temperature,
    king_zeng_prior_shift,
    compute_classification_metrics,
)


def evaluate_logreg_cv(nodes_csv: Path | None = None, splits: dict | None = None) -> dict:
    nodes_csv = nodes_csv or (PROJECT_ROOT / "data" / "processed" / "node_features_X.csv")
    df = pd.read_csv(nodes_csv)
    splits = splits or load_cv_splits()

    x_raw = extract_raw_feature_matrix(df)
    y = df["default_label"].to_numpy(dtype=int)
    n_cont = len(CONTINUOUS_FEATURE_COLS)
    n_nodes = len(df)
    tau_emp = float(y.mean())

    oof_uncal = np.zeros(n_nodes, dtype=np.float64)
    oof_margin = np.zeros(n_nodes, dtype=np.float64)
    fold_ids = np.zeros(n_nodes, dtype=int)

    for fold in splits["folds"]:
        tr_idx = np.asarray(fold["train_pool_idx"], dtype=int)
        te_idx = np.asarray(fold["test_idx"], dtype=int)

        scaler = StandardScaler()
        x_tr = x_raw[tr_idx].copy()
        x_te = x_raw[te_idx].copy()
        x_tr[:, :n_cont] = scaler.fit_transform(x_tr[:, :n_cont])
        x_te[:, :n_cont] = scaler.transform(x_te[:, :n_cont])

        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=42)
        clf.fit(x_tr, y[tr_idx])

        probs = clf.predict_proba(x_te)[:, 1]
        margins = clf.decision_function(x_te)
        oof_uncal[te_idx] = probs
        oof_margin[te_idx] = margins
        fold_ids[te_idx] = fold["fold"]

    # Leave-one-fold-out Platt calibration (strictly out-of-sample)
    oof_cal = np.zeros(n_nodes, dtype=np.float64)
    for k in range(len(splits["folds"])):
        val_cal_mask = fold_ids != k
        te_mask = fold_ids == k
        T_k, B_k = fit_platt_temperature(oof_margin[val_cal_mask], y[val_cal_mask])
        oof_cal[te_mask] = predict_platt_temperature(oof_margin[te_mask], T_k, B_k)

    oof_ttc = king_zeng_prior_shift(oof_cal, tau_empirical=tau_emp, tau_ttc=0.02)
    uncal_metrics = compute_classification_metrics(y, oof_uncal, threshold=0.5, tau_empirical=tau_emp)
    cal_metrics = compute_classification_metrics(y, oof_cal, threshold=0.5, tau_empirical=tau_emp)
    cal_tau_metrics = compute_classification_metrics(y, oof_cal, threshold=tau_emp, tau_empirical=tau_emp)

    return {
        "model": "LogisticRegression",
        "cv_scheme": "5-fold StratifiedGroupKFold",
        "n_nodes": n_nodes,
        "n_pos": int(y.sum()),
        "tau_empirical": round(tau_emp, 6),
        "tau_ttc": 0.02,
        # Top-level canonical OOF calibrated metrics + backward-friendly keys
        "ROC-AUC": cal_metrics["roc_auc"],
        "AUC-ROC": cal_metrics["roc_auc"],
        "PR-AUC": cal_metrics["pr_auc"],
        "F1-Score": cal_metrics["f1"],
        "F1-at-tau": cal_tau_metrics["f1"],
        "Precision": cal_metrics["precision"],
        "Recall": cal_metrics["recall"],
        "Brier": cal_metrics["brier"],
        "ECE": cal_metrics["ece"],
        "mean_p_distress": cal_metrics["mean_pred_prob"],
        "mean_pd_ttc": round(float(oof_ttc.mean()), 6),
        "uncalibrated_oof": uncal_metrics,
        "calibrated_oof": cal_metrics,
    }


def main() -> int:
    metrics = evaluate_logreg_cv()
    out_dir = PROJECT_ROOT / "model" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "baseline_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Baseline LogisticRegression 5-fold OOF evaluation complete:")
    print(f"  ROC-AUC={metrics['ROC-AUC']:.4f}, PR-AUC={metrics['PR-AUC']:.4f}, "
          f"F1={metrics['F1-Score']:.4f} (at tau={metrics['F1-at-tau']:.4f}), "
          f"Brier={metrics['Brier']:.4f}, ECE={metrics['ECE']:.4f}, "
          f"mean(P_distress)={metrics['mean_p_distress']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
