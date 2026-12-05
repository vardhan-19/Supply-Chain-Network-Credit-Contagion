import pandas as pd
import networkx as nx
from pathlib import Path


def _coalesce_weight(row: pd.Series, has_w: bool) -> float:
    if has_w and pd.notna(row.get("w_ij")):
        return float(row["w_ij"])
    if pd.notna(row.get("confidence")):
        return float(row["confidence"])
    return 1.0


def build_graph(csv_path):
    """
    Construct a simple weighted DiGraph (E_coalesced) from resolved supply-chain
    edges, deterministically aggregating parallel (source_id, target_id) links
    with `weight = max(w_ij)` so parallel typed edges never randomly overwrite
    transmission strengths.
    """
    df = pd.read_csv(csv_path)
    has_w = "w_ij" in df.columns
    G = nx.DiGraph()

    for _, row in df.iterrows():
        source_id = row["source_id"]
        target_id = row["target_id"]
        w = _coalesce_weight(row, has_w)
        rtype = str(row["relationship_type"])

        if G.has_edge(source_id, target_id):
            existing = G[source_id][target_id]
            existing["weight"] = max(float(existing.get("weight", 0.0)), w)
            existing["w_ij"] = existing["weight"]
            existing["confidence"] = max(
                float(existing.get("confidence", 0.0)),
                float(row["confidence"]) if pd.notna(row.get("confidence")) else 1.0,
            )
            types = existing.setdefault("relationship_types", [existing["relationship_type"]])
            if rtype not in types:
                types.append(rtype)
            for col in ["credit_amount_usd", "ownership_pct", "equity_value_usd"]:
                if col in df.columns and pd.notna(row.get(col)):
                    prev = float(existing.get(col, 0.0))
                    existing[col] = max(prev, float(row[col]))
        else:
            edge_attrs = {
                "relationship_type": rtype,
                "relationship_types": [rtype],
                "confidence": float(row["confidence"]) if pd.notna(row.get("confidence")) else 1.0,
                "weight": w,
                "w_ij": w,
            }
            for col in ["payment_terms", "credit_amount_usd", "ownership_pct", "equity_value_usd"]:
                if col in df.columns and pd.notna(row.get(col)):
                    edge_attrs[col] = row[col]
            G.add_edge(source_id, target_id, **edge_attrs)

    return G


def build_multigraph(csv_path):
    """Construct a MultiDiGraph preserving all E_typed parallel typed edges."""
    df = pd.read_csv(csv_path)
    has_w = "w_ij" in df.columns
    MG = nx.MultiDiGraph()

    for _, row in df.iterrows():
        w = _coalesce_weight(row, has_w)
        attrs = {
            "relationship_type": str(row["relationship_type"]),
            "confidence": float(row["confidence"]) if pd.notna(row.get("confidence")) else 1.0,
            "weight": w,
            "w_ij": w,
        }
        for col in ["payment_terms", "credit_amount_usd", "ownership_pct", "equity_value_usd"]:
            if col in df.columns and pd.notna(row.get(col)):
                attrs[col] = row[col]
        MG.add_edge(row["source_id"], row["target_id"], **attrs)

    return MG


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[1]
    csv_path = base_dir / "data" / "processed" / "edge_features_W.csv"
    if not csv_path.exists():
        csv_path = base_dir / "data" / "processed" / "supply_chain_resolved.csv"

    if not csv_path.exists():
        print(f"Error: Could not find {csv_path}")
    else:
        G = build_graph(str(csv_path))
        MG = build_multigraph(str(csv_path))
        print(f"Graph built successfully from {csv_path.name}.")
        print(f"Number of nodes: {G.number_of_nodes()}")
        print(f"Number of coalesced edges: {G.number_of_edges()}")
        print(f"Number of typed multigraph edges: {MG.number_of_edges()}")
