"""
model/cv_splits.py
==================
Generates and saves shared 5-fold StratifiedGroupKFold splits clustered by
controlling corporate ownership groups (excluding 50/50 bilateral JVs) so
LogisticRegression, FeatureOnlyMLP, SupplyChainGNN, and SupplyChainRGCN all
evaluate on identical out-of-fold test partitions without parent/affiliate
leakage. Each fold also stores a stratified inner `val_idx` (~20% of train_pool)
for early stopping and hyperparameter selection.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = PROJECT_ROOT / "model" / "evaluation" / "cv_splits.json"


def compute_corporate_groups(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, min_pct: float = 20.0) -> np.ndarray:
    """Cluster obligors connected by controlling ownership stakes (>= min_pct%, excluding 50/50 JVs)."""
    G_own = nx.Graph()
    G_own.add_nodes_from(nodes_df["entity_id"].tolist())
    for _, r in edges_df.iterrows():
        if str(r.get("relationship_type")) == "ownership":
            pct = r.get("ownership_pct")
            note = str(r.get("notes", ""))
            if pd.notna(pct) and float(pct) >= min_pct and ("JV" not in note and "Smart" not in note):
                G_own.add_edge(r["source_id"], r["target_id"])
    gmap = {node: gid for gid, comp in enumerate(nx.connected_components(G_own)) for node in comp}
    return nodes_df["entity_id"].map(gmap).to_numpy(dtype=int)


def generate_and_save_splits(
    nodes_csv: Path | None = None,
    edges_csv: Path | None = None,
    out_path: Path | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    nodes_csv = nodes_csv or (PROJECT_ROOT / "data" / "processed" / "node_features_X.csv")
    edges_csv = edges_csv or (PROJECT_ROOT / "data" / "processed" / "edge_features_W.csv")
    out_path = out_path or SPLITS_PATH

    nodes_df = pd.read_csv(nodes_csv)
    edges_df = pd.read_csv(edges_csv)
    y = nodes_df["default_label"].to_numpy(dtype=int)
    groups = compute_corporate_groups(nodes_df, edges_df)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    folds = []
    all_test_indices = []
    for fold_id, (train_pool_idx, test_idx) in enumerate(sgkf.split(np.zeros(len(nodes_df)), y, groups)):
        # Inner stratified split inside train_pool_idx (~20% val_idx) for early stopping
        y_pool = y[train_pool_idx]
        inner_tr, inner_val = next(inner_skf.split(np.zeros(len(train_pool_idx)), y_pool))
        train_idx = train_pool_idx[inner_tr]
        val_idx = train_pool_idx[inner_val]

        folds.append({
            "fold": fold_id,
            "train_pool_idx": train_pool_idx.tolist(),
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "pos_train": int(y[train_idx].sum()),
            "pos_val": int(y[val_idx].sum()),
            "pos_test": int(y[test_idx].sum()),
        })
        all_test_indices.extend(test_idx.tolist())

    # Verify disjoint & exhaustive test coverage
    assert len(all_test_indices) == len(nodes_df) and len(set(all_test_indices)) == len(nodes_df)

    payload = {
        "n_nodes": int(len(nodes_df)),
        "n_pos": int(y.sum()),
        "n_splits": n_splits,
        "random_state": random_state,
        "group_ids": groups.tolist(),
        "folds": folds,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_cv_splits(path: Path | None = None) -> dict:
    p = path or SPLITS_PATH
    if not p.exists():
        return generate_and_save_splits(out_path=p)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    p = generate_and_save_splits()
    print(f"Generated {p['n_splits']}-fold StratifiedGroupKFold splits covering N={p['n_nodes']} nodes (N_pos={p['n_pos']}).")
    for f in p["folds"]:
        print(f"  Fold {f['fold']}: train={f['n_train']} (pos={f['pos_train']}), val={f['n_val']} (pos={f['pos_val']}), test={f['n_test']} (pos={f['pos_test']})")
