import json
import math
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model.gnn_dataset import EDGE_TYPE_ORDER, build_dataset
from model.gnn_model import build_model_by_name
from simulation.stress_test import compute_baseline_pds, run_stress_test


class SimulateRequest(BaseModel):
    target_company_id: str
    shock_type: str = "node_removal"
    source_company_id: Optional[str] = None


_STATE_LOCK = threading.RLock()
GLOBAL_STATE = {
    "model": None,
    "data": None,
    "nodes_df": None,
    "edges_df": None,
    "anchor_map": None,
    "metadata": None,
    "predictions_cache": None,
}


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or pd.isna(val):
        return False
    return str(val).strip().lower() in ("true", "1", "yes")


def _safe_float(val) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return None


def _clean_str(val, default=None) -> Optional[str]:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


def load_globals():
    with _STATE_LOCK:
        if GLOBAL_STATE["model"] is not None:
            return

        nodes_path = BASE_DIR / "data" / "processed" / "node_features_X.csv"
        edges_path = BASE_DIR / "data" / "processed" / "edge_features_W.csv"
        anchor_path = BASE_DIR / "data" / "raw" / "anchor_companies.csv"
        weights_path = BASE_DIR / "model" / "weights" / "best_gnn.pt"
        meta_path = BASE_DIR / "model" / "weights" / "model_metadata.json"

        if not (weights_path.exists() and nodes_path.exists() and edges_path.exists()):
            raise FileNotFoundError("Missing processed network data or trained model weights.")

        GLOBAL_STATE["nodes_df"] = pd.read_csv(nodes_path)
        GLOBAL_STATE["edges_df"] = pd.read_csv(edges_path)

        anchor_map = {}
        if anchor_path.exists():
            anc_df = pd.read_csv(anchor_path)
            for _, r in anc_df.iterrows():
                anchor_map[str(r["entity_id"])] = {
                    "sector": _clean_str(r.get("sector"), "Automotive"),
                    "tier": _clean_str(r.get("tier"), "Tier2"),
                    "country": _clean_str(r.get("country"), "Global"),
                    "is_public": _parse_bool(r.get("is_public")),
                }
        GLOBAL_STATE["anchor_map"] = anchor_map

        data = build_dataset(str(nodes_path), str(edges_path))
        GLOBAL_STATE["data"] = data

        metadata = None
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        GLOBAL_STATE["metadata"] = metadata

        arch = metadata["best_architecture"] if metadata else "SupplyChainGNN"
        num_relations = int(metadata.get("num_relations", len(EDGE_TYPE_ORDER))) if metadata else len(EDGE_TYPE_ORDER)
        model = build_model_by_name(arch, num_features=int(data.x.shape[1]), num_relations=num_relations)
        model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True))
        model.eval()
        GLOBAL_STATE["model"] = model
        GLOBAL_STATE["predictions_cache"] = None


def _compute_predictions_list() -> list[dict]:
    with _STATE_LOCK:
        load_globals()
        if GLOBAL_STATE["predictions_cache"] is not None:
            return GLOBAL_STATE["predictions_cache"]

        data = GLOBAL_STATE["data"]
        model = GLOBAL_STATE["model"]
        nodes_df = GLOBAL_STATE["nodes_df"]
        metadata = GLOBAL_STATE["metadata"]

        pd_ttc, cal_info = compute_baseline_pds(model, data, use_ttc=True, metadata=metadata)
        p_distress_arr = cal_info.get("p_distress", pd_ttc)

        results = []
        for _, row in nodes_df.iterrows():
            entity_id = str(row["entity_id"])
            tensor_idx = data.entity_to_idx.get(entity_id)
            if tensor_idx is None:
                continue

            pd_val = float(pd_ttc[tensor_idx])
            p_dis_val = float(p_distress_arr[tensor_idx])

            # Basel TTC 1Y PD risk tiers (High >= 5% speculative, Medium >= 1.5% watch, Low < 1.5% IG)
            if pd_val >= 0.05:
                risk_tier = "High"
            elif pd_val >= 0.015:
                risk_tier = "Medium"
            else:
                risk_tier = "Low"

            results.append({
                "company_id": entity_id,
                "company_name": _clean_str(row.get("company_name"), "Unknown"),
                "pd": pd_val,
                "p_distress": p_dis_val,
                "pd_scale": cal_info.get("pd_scale", "ttc_1y_pd"),
                "risk_tier": risk_tier,
            })

        GLOBAL_STATE["predictions_cache"] = results
        return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_globals()
    except Exception as e:
        print(f"Warning: Could not load model/data at startup: {e}")
    yield


app = FastAPI(
    title="Supply Chain Network Credit Contagion API",
    description="REST API for credit contagion stress testing and calibrated GNN/DebtRank risk analytics.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health_check():
    """Lightweight liveness probe."""
    return {"status": "ok"}


@app.get("/")
def read_root():
    return {
        "status": "running",
        "message": "Supply Chain Contagion API",
        "version": "2.0.0",
    }


@app.get("/graph")
def get_graph():
    try:
        predictions = _compute_predictions_list()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load graph: {e}")

    nodes_df = GLOBAL_STATE["nodes_df"]
    edges_df = GLOBAL_STATE["edges_df"]
    anchor_map = GLOBAL_STATE["anchor_map"] or {}
    pred_dict = {p["company_id"]: p for p in predictions}

    nodes = []
    for _, row in nodes_df.iterrows():
        entity_id = str(row["entity_id"])
        pred = pred_dict.get(entity_id, {})
        anc = anchor_map.get(entity_id, {})

        pd_clean = _safe_float(pred.get("pd", 0.0))
        if pd_clean is None:
            pd_clean = 0.0
        p_dis_clean = _safe_float(pred.get("p_distress", pd_clean))
        if p_dis_clean is None:
            p_dis_clean = pd_clean

        dl_val = row.get("default_label", 0)
        d_label = int(dl_val) if pd.notna(dl_val) else 0

        nodes.append({
            "id": entity_id,
            "name": _clean_str(row.get("company_name"), "Unknown"),
            "ticker": _clean_str(row.get("ticker")),
            "sector": anc.get("sector", "Automotive"),
            "tier": anc.get("tier", "Tier2"),
            "country": anc.get("country", "Global"),
            "is_public": anc.get("is_public", False),
            "is_subsidiary": _parse_bool(row.get("is_subsidiary")),
            "data_confidence": _clean_str(row.get("data_confidence")),
            "revenue": _safe_float(row.get("revenue")),
            "total_debt": _safe_float(row.get("total_debt")),
            "market_cap": _safe_float(row.get("market_cap")),
            "current_ratio": _safe_float(row.get("current_ratio")),
            "debt_to_equity": _safe_float(row.get("debt_to_equity")),
            "profit_margin": _safe_float(row.get("profit_margin")),
            "revenue_growth": _safe_float(row.get("revenue_growth")),
            "interest_coverage": _safe_float(row.get("interest_coverage")),
            "roa": _safe_float(row.get("roa")),
            "altman_z_score": _safe_float(row.get("altman_z_score")),
            "label_source": _clean_str(row.get("label_source")),
            "betweenness": _safe_float(row.get("betweenness_centrality")),
            "pagerank": _safe_float(row.get("pagerank")),
            "upstream_pagerank": _safe_float(row.get("upstream_pagerank")),
            "in_degree": _safe_float(row.get("in_degree")),
            "out_degree": _safe_float(row.get("out_degree")),
            "eigenvector_centrality": _safe_float(row.get("eigenvector_centrality")),
            "upstream_eigenvector_centrality": _safe_float(row.get("upstream_eigenvector_centrality")),
            "clustering_coefficient": _safe_float(row.get("clustering_coefficient")),
            "default_label": d_label,
            "pd": pd_clean,
            "p_distress": p_dis_clean,
            "risk_tier": _clean_str(pred.get("risk_tier"), "Low"),
        })

    id_to_name = {
        str(k): _clean_str(v, "Unknown")
        for k, v in zip(nodes_df["entity_id"], nodes_df["company_name"])
    }

    edges = []
    for _, row in edges_df.iterrows():
        source_id = str(row["source_id"])
        target_id = str(row["target_id"])
        w_float = _safe_float(row.get("w_ij", 1.0))
        if w_float is None:
            w_float = 1.0
        rel_str = _clean_str(row.get("relationship_type"), "unknown")

        edges.append({
            "source": source_id,
            "target": target_id,
            "weight": w_float,
            "relationship_type": rel_str,
            "confidence": _safe_float(row.get("confidence")),
            "year": int(row["year"]) if pd.notna(row.get("year")) else None,
            "payment_terms": _clean_str(row.get("payment_terms")),
            "credit_amount_usd": _safe_float(row.get("credit_amount_usd")),
            "ownership_pct": _safe_float(row.get("ownership_pct")),
            "source_name": id_to_name.get(source_id, "Unknown"),
            "target_name": id_to_name.get(target_id, "Unknown"),
        })

    return {"nodes": nodes, "links": edges}


@app.post("/predict")
def predict_default():
    try:
        return _compute_predictions_list()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/simulate")
def simulate_shock(request: SimulateRequest):
    try:
        load_globals()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Initialization failed: {e}")

    if request.shock_type not in ("node_removal", "edge_removal"):
        raise HTTPException(status_code=422, detail=f"Unsupported shock_type: {request.shock_type}")

    if request.shock_type == "edge_removal" and not request.source_company_id:
        raise HTTPException(
            status_code=400,
            detail="source_company_id is required for edge_removal shock type.",
        )

    data = GLOBAL_STATE["data"]
    model = GLOBAL_STATE["model"]

    try:
        return run_stress_test(
            model,
            data,
            request.target_company_id,
            shock_type=request.shock_type,
            source_uuid=request.source_company_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except IndexError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {e}")
