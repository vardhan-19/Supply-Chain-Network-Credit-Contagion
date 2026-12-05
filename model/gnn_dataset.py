"""
model/gnn_dataset.py
====================
PyTorch Geometric Dataset Builder for Multi-Relational Supply Chain Credit Graphs.

Design invariants:
  1. Explicit 22-feature schema (14 continuous USD financial & centrality metrics
     plus 8 binary missingness indicators), strictly excluding Altman Z-scores
     and target labels from model inputs.
  2. Signed log1p transform `sign(v) * log1p(|v|)` on USD monetary scale features
     (`revenue`, `total_debt`, `market_cap`).
  3. Fold-level StandardScaler via `fit_fold_scaler(x_unscaled, train_idx)` fit
     exclusively on continuous columns of `train_idx`, leaving binary 0/1 flags unscaled.
  4. Typed edge indices (`data.edge_type`) paired with double-precision (`torch.float64`)
     physical exposure tensors (`raw_revenue`, `edge_credit_usd`, `edge_ownership_pct`).
"""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler

SCALE_MONETARY_COLS = ["revenue", "total_debt", "market_cap"]
RATIO_COLS = ["current_ratio", "debt_to_equity", "profit_margin", "revenue_growth", "roa"]
CENTRALITY_COLS = [
    "betweenness_centrality",
    "eigenvector_centrality",
    "pagerank",
    "upstream_pagerank",
    "upstream_eigenvector_centrality",
    "clustering_coefficient",
]
CONTINUOUS_FEATURE_COLS = SCALE_MONETARY_COLS + RATIO_COLS + CENTRALITY_COLS
IMPUTED_FLAG_COLS = [
    "revenue_imputed",
    "total_debt_imputed",
    "market_cap_imputed",
    "current_ratio_imputed",
    "debt_to_equity_imputed",
    "profit_margin_imputed",
    "revenue_growth_imputed",
    "roa_imputed",
]
FEATURE_COLS = CONTINUOUS_FEATURE_COLS + IMPUTED_FLAG_COLS

EDGE_TYPE_ORDER = [
    "tier1_supplier",
    "tier2_supplier_semiconductor",
    "tier2_supplier_battery",
    "raw_material_supplier",
    "trade_credit",
    "ownership",
]
EDGE_TYPE_TO_ID = {name: i for i, name in enumerate(EDGE_TYPE_ORDER)}


def signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Apply smooth signed log1p transform: sign(x) * log1p(|x|)."""
    return np.sign(arr) * np.log1p(np.abs(arr))


def extract_raw_feature_matrix(df_nodes: pd.DataFrame) -> np.ndarray:
    """Build deterministic [N, D] numpy feature matrix before StandardScaler."""
    parts = []
    for col in SCALE_MONETARY_COLS:
        vals = pd.to_numeric(df_nodes[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        parts.append(signed_log1p(vals))

    for col in RATIO_COLS + CENTRALITY_COLS:
        if col in df_nodes.columns:
            vals = pd.to_numeric(df_nodes[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            vals = np.zeros(len(df_nodes), dtype=np.float64)
        parts.append(vals)

    for col in IMPUTED_FLAG_COLS:
        if col in df_nodes.columns:
            raw_col = df_nodes[col]
            if raw_col.dtype == bool:
                vals = raw_col.astype(float).to_numpy(dtype=np.float64)
            else:
                vals = raw_col.astype(str).str.strip().str.lower().isin(["1", "true", "1.0"]).astype(np.float64).to_numpy()
        else:
            vals = np.zeros(len(df_nodes), dtype=np.float64)
        parts.append(vals)

    return np.column_stack(parts).astype(np.float64)


def fit_fold_scaler(x_raw: np.ndarray, train_idx: np.ndarray) -> tuple[StandardScaler, np.ndarray]:
    """
    Fit StandardScaler ONLY on continuous columns of `train_idx`, leaving binary
    0/1 missingness indicator columns untouched, and transform all N rows.
    """
    n_cont = len(CONTINUOUS_FEATURE_COLS)
    scaler = StandardScaler()
    scaler.fit(x_raw[train_idx, :n_cont])

    scaled = x_raw.copy()
    scaled[:, :n_cont] = scaler.transform(x_raw[:, :n_cont])
    return scaler, scaled


def apply_saved_scaler(x_raw: np.ndarray, mean: list[float], scale: list[float]) -> np.ndarray:
    """Apply pre-fitted continuous-feature mean/scale arrays safely at inference."""
    n_cont = len(CONTINUOUS_FEATURE_COLS)
    m = np.asarray(mean, dtype=np.float64)
    s = np.where(np.asarray(scale, dtype=np.float64) == 0.0, 1.0, np.asarray(scale, dtype=np.float64))
    out = x_raw.copy()
    out[:, :n_cont] = (x_raw[:, :n_cont] - m) / s
    return out


def _parse_payment_days(series: pd.Series) -> np.ndarray:
    days = np.zeros(len(series), dtype=np.float64)
    for i, v in enumerate(series):
        if pd.notna(v):
            m = re.search(r"net[-_ ](\d+)", str(v))
            if m:
                days[i] = float(m.group(1))
    return days


def build_dataset(nodes_csv: str, edges_csv: str) -> Data:
    """Load node & edge CSVs into a complete PyTorch Geometric Data object."""
    df_nodes = pd.read_csv(nodes_csv)
    df_edges = pd.read_csv(edges_csv)

    unique_entities = df_nodes["entity_id"].tolist()
    entity_to_idx = {entity_id: idx for idx, entity_id in enumerate(unique_entities)}

    x_unscaled = extract_raw_feature_matrix(df_nodes)
    num_nodes = x_unscaled.shape[0]

    # Default split for standalone inspection;
    # CV harness (train_gnn.py / baseline_model.py) uses shared 5-fold StratifiedGroupKFold.
    rng = np.random.RandomState(42)
    indices = rng.permutation(num_nodes)
    train_size = int(0.8 * num_nodes)
    train_idx = indices[:train_size]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[indices[train_size:]] = True

    _, x_scaled = fit_fold_scaler(x_unscaled, train_idx)
    x = torch.tensor(x_scaled, dtype=torch.float32)

    y = torch.tensor(df_nodes["default_label"].to_numpy(dtype=np.int64), dtype=torch.long)

    valid_edges = df_edges[
        df_edges["source_id"].isin(entity_to_idx) & df_edges["target_id"].isin(entity_to_idx)
    ].copy()

    src_idx = valid_edges["source_id"].map(entity_to_idx).to_numpy(dtype=np.int64)
    tgt_idx = valid_edges["target_id"].map(entity_to_idx).to_numpy(dtype=np.int64)
    edge_index = torch.tensor(np.array([src_idx, tgt_idx]), dtype=torch.long)

    w_col = "w_ij" if "w_ij" in valid_edges.columns else "confidence"
    edge_attr = torch.tensor(
        pd.to_numeric(valid_edges[w_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
        dtype=torch.float32,
    ).view(-1, 1)

    edge_type_ids = (
        valid_edges["relationship_type"].astype(str).map(EDGE_TYPE_TO_ID).fillna(0).to_numpy(dtype=np.int64)
    )
    edge_type = torch.tensor(edge_type_ids, dtype=torch.long)

    edge_credit_usd = torch.tensor(
        pd.to_numeric(valid_edges.get("credit_amount_usd", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        dtype=torch.float64,
    )
    edge_ownership_pct = torch.tensor(
        pd.to_numeric(valid_edges.get("ownership_pct", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        dtype=torch.float64,
    )
    edge_payment_days = torch.tensor(
        _parse_payment_days(valid_edges["payment_terms"]) if "payment_terms" in valid_edges.columns else np.zeros(len(valid_edges)),
        dtype=torch.float64,
    )

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.edge_type = edge_type
    data.edge_type_names = valid_edges["relationship_type"].astype(str).tolist()
    data.edge_credit_usd = edge_credit_usd
    data.edge_ownership_pct = edge_ownership_pct
    data.edge_payment_days = edge_payment_days

    data.train_mask = train_mask
    data.test_mask = test_mask
    data.x_unscaled = x_unscaled
    data.feature_names = FEATURE_COLS
    data.continuous_feature_count = len(CONTINUOUS_FEATURE_COLS)

    # Double-precision unscaled financial vectors for EAD / contagion physics
    for field_name, attr_name in [
        ("revenue", "raw_revenue"),
        ("total_debt", "raw_total_debt"),
        ("market_cap", "raw_market_cap"),
        ("altman_z_score", "altman_z_score"),
    ]:
        if field_name in df_nodes.columns:
            vals = pd.to_numeric(df_nodes[field_name], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            setattr(data, attr_name, torch.tensor(vals, dtype=torch.float64))

    data.company_names = df_nodes["company_name"].astype(str).tolist()
    data.entity_to_idx = entity_to_idx
    data.idx_to_entity = {idx: entity_id for entity_id, idx in entity_to_idx.items()}
    return data


if __name__ == "__main__":
    import sys
    base_dir = Path(__file__).resolve().parents[1]
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))
    nodes_csv = str(base_dir / "data" / "processed" / "node_features_X.csv")
    edges_csv = str(base_dir / "data" / "processed" / "edge_features_W.csv")

    data = build_dataset(nodes_csv, edges_csv)
    assert not torch.isnan(data.x).any() and not torch.isinf(data.x).any()
    assert data.raw_revenue.dtype == torch.float64
    assert data.edge_credit_usd.dtype == torch.float64
    assert data.edge_ownership_pct.dtype == torch.float64
    print(f"Dataset ready: x={tuple(data.x.shape)}, edge_index={tuple(data.edge_index.shape)}, edge_type={tuple(data.edge_type.shape)}, raw_revenue={data.raw_revenue.dtype}")
