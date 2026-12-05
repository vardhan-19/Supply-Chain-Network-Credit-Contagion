"""
model/train_gnn.py
==================
5-fold StratifiedGroupKFold training and benchmark evaluation across candidate
architectures (LogisticRegression, FeatureOnlyMLP, SupplyChainGNN, SupplyChainRGCN),
with validation Platt/Temperature calibration and King-Zeng TTC prior shift.

Pipeline:
  - Evaluates all models on shared ownership-clustered splits (model/evaluation/cv_splits.json).
  - Fits StandardScaler and inverse-frequency class weights strictly on fold training indices.
  - Early-stops on held-out fold validation splits without touching test folds.
  - Fits out-of-fold Platt scaling (T > 0, B) and logs ECE/Brier/AUC benchmarks.
  - Saves production checkpoint to model/weights/best_gnn.pt plus metadata and metrics JSON.
"""

import copy
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gnn_dataset import (
    CONTINUOUS_FEATURE_COLS,
    EDGE_TYPE_ORDER,
    FEATURE_COLS,
    build_dataset,
    fit_fold_scaler,
)
from model.gnn_model import build_model_by_name
from model.cv_splits import load_cv_splits, generate_and_save_splits
from model.baseline_model import evaluate_logreg_cv
from model.calibration import (
    fit_platt_temperature,
    predict_platt_temperature,
    king_zeng_prior_shift,
    compute_classification_metrics,
)


def train_single_split(
    arch: str,
    x_tensor: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_type: torch.Tensor,
    y_tensor: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
    seed: int = 42,
    max_epochs: int = 180,
    patience: int = 35,
    lr: float = 0.003,
    weight_decay: float = 1e-2,
) -> tuple[dict, int, float]:
    """Train one neural model strictly on train_idx with early stopping on val_idx."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_tr_np = y_tensor[train_idx].cpu().numpy()
    classes = np.unique(y_tr_np)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr_np)
    cw_vec = torch.ones(2, dtype=torch.float32)
    for cls_val, w_val in zip(classes, cw):
        cw_vec[int(cls_val)] = float(w_val)

    model = build_model_by_name(
        arch,
        num_features=x_tensor.shape[1],
        num_relations=len(EDGE_TYPE_ORDER),
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.NLLLoss(weight=cw_vec)

    tr_mask = torch.zeros(len(y_tensor), dtype=torch.bool)
    tr_mask[train_idx] = True

    best_val_loss = float("inf")
    best_epoch = max_epochs
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    val_mask = None
    if val_idx is not None and len(val_idx) > 0:
        val_mask = torch.zeros(len(y_tensor), dtype=torch.bool)
        val_mask[val_idx] = True

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        log_probs = model(x_tensor, edge_index, edge_attr, edge_type)
        loss = criterion(log_probs[tr_mask], y_tensor[tr_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        if val_mask is not None:
            model.eval()
            with torch.no_grad():
                v_log = model(x_tensor, edge_index, edge_attr, edge_type)
                v_loss = float(criterion(v_log[val_mask], y_tensor[val_mask]).item())
            if epoch >= 20:
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                if no_improve >= patience:
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = float(loss.item())

    return best_state, best_epoch, best_val_loss


def evaluate_neural_cv(arch: str, data, splits: dict) -> dict:
    """Run leakage-free 5-fold StratifiedGroupKFold CV for a neural architecture."""
    n_nodes = data.num_nodes
    y_np = data.y.cpu().numpy()
    tau_emp = float(y_np.mean())

    oof_uncal = np.zeros(n_nodes, dtype=np.float64)
    oof_margin = np.zeros(n_nodes, dtype=np.float64)
    fold_ids = np.zeros(n_nodes, dtype=int)
    best_epochs = []

    for fold in splits["folds"]:
        fid = fold["fold"]
        tr_idx = np.asarray(fold["train_idx"], dtype=int)
        val_idx = np.asarray(fold["val_idx"], dtype=int)
        te_idx = np.asarray(fold["test_idx"], dtype=int)

        # Leak-free fold scaler fit strictly on train_idx
        _, x_fold_scaled = fit_fold_scaler(data.x_unscaled, tr_idx)
        x_fold_tensor = torch.tensor(x_fold_scaled, dtype=torch.float32)

        best_state, best_ep, _ = train_single_split(
            arch=arch,
            x_tensor=x_fold_tensor,
            edge_index=data.edge_index,
            edge_attr=data.edge_attr,
            edge_type=data.edge_type,
            y_tensor=data.y,
            train_idx=tr_idx,
            val_idx=val_idx,
            seed=42 + fid,
        )
        best_epochs.append(best_ep)

        model = build_model_by_name(arch, num_features=data.x.shape[1], num_relations=len(EDGE_TYPE_ORDER))
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits = model.forward_logits(x_fold_tensor, data.edge_index, data.edge_attr, data.edge_type)
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            margins = (logits[:, 1] - logits[:, 0]).cpu().numpy()

        oof_uncal[te_idx] = probs[te_idx]
        oof_margin[te_idx] = margins[te_idx]
        fold_ids[te_idx] = fid

    # Leave-one-fold-out Platt / Temperature scaling (zero test leakage)
    oof_cal = np.zeros(n_nodes, dtype=np.float64)
    fold_cal_params = []
    for k in range(len(splits["folds"])):
        other_mask = fold_ids != k
        te_mask = fold_ids == k
        T_k, B_k = fit_platt_temperature(oof_margin[other_mask], y_np[other_mask])
        oof_cal[te_mask] = predict_platt_temperature(oof_margin[te_mask], T_k, B_k)
        fold_cal_params.append({"fold": k, "T": round(T_k, 6), "B": round(B_k, 6)})

    # Global OOF calibration parameters for diagnostics
    T_oof, B_oof = fit_platt_temperature(oof_margin, y_np)
    oof_ttc = king_zeng_prior_shift(oof_cal, tau_empirical=tau_emp, tau_ttc=0.02)

    uncal_metrics = compute_classification_metrics(y_np, oof_uncal, threshold=0.5, tau_empirical=tau_emp)
    cal_metrics = compute_classification_metrics(y_np, oof_cal, threshold=0.5, tau_empirical=tau_emp)
    cal_tau_metrics = compute_classification_metrics(y_np, oof_cal, threshold=tau_emp, tau_empirical=tau_emp)

    return {
        "model": arch,
        "cv_scheme": "5-fold StratifiedGroupKFold",
        "mean_best_epoch": round(float(np.mean(best_epochs)), 2),
        "ROC-AUC": cal_metrics["roc_auc"],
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
        "calibrator_oof_global": {"T": round(T_oof, 6), "B": round(B_oof, 6)},
        "fold_calibrators": fold_cal_params,
        "_oof_margins": oof_margin,
        "_oof_p_distress": oof_cal,
        "_oof_pd_ttc": oof_ttc,
    }


def train():
    nodes_csv = PROJECT_ROOT / "data" / "processed" / "node_features_X.csv"
    edges_csv = PROJECT_ROOT / "data" / "processed" / "edge_features_W.csv"
    weights_dir = PROJECT_ROOT / "model" / "weights"
    eval_dir = PROJECT_ROOT / "model" / "evaluation"
    weights_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Regenerate fresh CV splits matching current node_features_X.csv
    splits = generate_and_save_splits(nodes_csv=nodes_csv, edges_csv=edges_csv)
    data = build_dataset(str(nodes_csv), str(edges_csv))
    y_np = data.y.cpu().numpy()
    tau_emp = float(y_np.mean())

    # 1. Evaluate LogisticRegression on identical CV splits
    logreg_res = evaluate_logreg_cv(nodes_csv=nodes_csv, splits=splits)
    with open(eval_dir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(logreg_res, f, indent=2)

    # 2. Evaluate FeatureOnlyMLP, SupplyChainGNN (GCN), and SupplyChainRGCN (R-GCN)
    neural_results = {}
    for arch in ("FeatureOnlyMLP", "SupplyChainGNN", "SupplyChainRGCN"):
        neural_results[arch] = evaluate_neural_cv(arch, data, splits)

    print("\n=== 5-FOLD STRATIFIED GROUP CV BENCHMARK RESULTS (OOF, ZERO LEAKAGE) ===")
    all_rows = [logreg_res] + [neural_results[a] for a in ("FeatureOnlyMLP", "SupplyChainGNN", "SupplyChainRGCN")]
    for res in all_rows:
        print(
            f"  {res['model']:18s} | ROC-AUC={res['ROC-AUC']:.4f} | PR-AUC={res['PR-AUC']:.4f} | "
            f"F1={res['F1-Score']:.4f} (at_tau={res['F1-at-tau']:.4f}) | "
            f"Brier={res['Brier']:.4f} | ECE={res['ECE']:.4f} | mean(P)={res['mean_p_distress']:.4f}"
        )

    # Select best graph neural architecture strictly on OOF ROC-AUC (tie-break lower calibrated Brier)
    graph_candidates = [neural_results["SupplyChainGNN"], neural_results["SupplyChainRGCN"]]
    best_graph_res = max(graph_candidates, key=lambda r: (r["ROC-AUC"], -r["Brier"]))
    best_arch = best_graph_res["model"]
    print(f"\nSelected best graph architecture by OOF ROC-AUC/Brier: {best_arch}")

    # Assert calibration gate on OOF calibrated distress probabilities
    cal_gap = abs(best_graph_res["mean_p_distress"] - tau_emp)
    if cal_gap >= 0.03:
        raise AssertionError(f"Calibration mean gap {cal_gap:.4f} >= 0.03")
    if best_graph_res["ECE"] >= 0.08:
        raise AssertionError(f"OOF ECE {best_graph_res['ECE']:.4f} too high (>= 0.08)")

    # 3. Fit clean production inference model on full dataset using regularized epoch budget
    # directly anchored to CV mean_best_epoch (preventing memorization saturation)
    all_idx = np.arange(data.num_nodes)
    full_scaler, x_full_scaled = fit_fold_scaler(data.x_unscaled, all_idx)
    x_full_tensor = torch.tensor(x_full_scaled, dtype=torch.float32)

    prod_epochs = max(15, int(round(best_graph_res["mean_best_epoch"])))
    best_state, _, _ = train_single_split(
        arch=best_arch,
        x_tensor=x_full_tensor,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        edge_type=data.edge_type,
        y_tensor=data.y,
        train_idx=all_idx,
        val_idx=None,
        seed=42,
        max_epochs=prod_epochs,
        patience=prod_epochs,
    )

    prod_model = build_model_by_name(best_arch, num_features=data.x.shape[1], num_relations=len(EDGE_TYPE_ORDER))
    prod_model.load_state_dict(best_state)
    prod_model.eval()
    with torch.no_grad():
        prod_logits = prod_model.forward_logits(x_full_tensor, data.edge_index, data.edge_attr, data.edge_type)
        prod_margins = (prod_logits[:, 1] - prod_logits[:, 0]).cpu().numpy()

    # Fit production Platt calibrator anchored at >= OOF temperature so probabilities stay smooth
    oof_T = float(best_graph_res["calibrator_oof_global"]["T"])
    T_prod, B_prod = fit_platt_temperature(prod_margins, y_np, l2_reg=0.05, min_temp=max(1.5, oof_T))
    prod_p_distress = predict_platt_temperature(prod_margins, T_prod, B_prod)
    prod_pd_ttc = king_zeng_prior_shift(prod_p_distress, tau_empirical=tau_emp, tau_ttc=0.02)

    # Save pure tensor checkpoint for cross-version PyTorch compatibility (2.4 <-> 2.12)
    best_weights_path = weights_dir / "best_gnn.pt"
    pure_state = {k: v.cpu().clone() for k, v in prod_model.state_dict().items()}
    torch.save(pure_state, best_weights_path)

    # Persist metadata sidecar & benchmark summary JSON (strip internal numpy arrays)
    public_summary = {}
    for res in all_rows:
        public_summary[res["model"]] = {k: v for k, v in res.items() if not k.startswith("_")}

    metadata = {
        "best_architecture": best_arch,
        "num_features": int(data.x.shape[1]),
        "continuous_feature_count": len(CONTINUOUS_FEATURE_COLS),
        "feature_cols": FEATURE_COLS,
        "edge_type_order": EDGE_TYPE_ORDER,
        "num_relations": len(EDGE_TYPE_ORDER),
        "scaler_mean": [round(float(v), 10) for v in full_scaler.mean_],
        "scaler_scale": [round(float(v), 10) for v in full_scaler.scale_],
        "calibrator_T": round(float(T_prod), 8),
        "calibrator_B": round(float(B_prod), 8),
        "tau_empirical": round(tau_emp, 6),
        "tau_ttc": 0.02,
        "production_epochs": prod_epochs,
        "in_sample_mean_p_distress": round(float(prod_p_distress.mean()), 6),
        "in_sample_mean_pd_ttc": round(float(prod_pd_ttc.mean()), 6),
        "oof_summary": {k: v for k, v in best_graph_res.items() if not k.startswith("_")},
    }
    meta_path = weights_dir / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    bench_path = eval_dir / "benchmark_metrics.json"
    with open(bench_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv_scheme": "5-fold StratifiedGroupKFold (corporate ownership clusters)",
                "n_nodes": int(data.num_nodes),
                "n_edges": int(data.num_edges),
                "n_pos": int(y_np.sum()),
                "tau_empirical": round(tau_emp, 6),
                "tau_ttc": 0.02,
                "selected_architecture": best_arch,
                "models": public_summary,
            },
            f,
            indent=2,
        )

    print(f"\nTraining complete. Saved weights -> {best_weights_path.name} and {meta_path.name}")


if __name__ == "__main__":
    train()
