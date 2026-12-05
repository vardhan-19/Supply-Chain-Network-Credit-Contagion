import json
from pathlib import Path
import numpy as np
import pytest
import torch

from simulation.risk_metrics import (
    BASEL_LGD_CORPORATE,
    DSO_DAYS,
    calculate_ead,
    calculate_expected_loss,
    calculate_systemic_risk,
)
from simulation.shock import apply_node_shock, apply_edge_shock
from simulation.stress_test import run_stress_test
from model.gnn_dataset import build_dataset
from model.gnn_model import build_model_by_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NODES_CSV = PROJECT_ROOT / "data" / "processed" / "node_features_X.csv"
EDGES_CSV = PROJECT_ROOT / "data" / "processed" / "edge_features_W.csv"
WEIGHTS_PATH = PROJECT_ROOT / "model" / "weights" / "best_gnn.pt"
META_PATH = PROJECT_ROOT / "model" / "weights" / "model_metadata.json"


def _load_trained_artifacts():
    data = build_dataset(str(NODES_CSV), str(EDGES_CSV))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    model = build_model_by_name(
        meta["best_architecture"],
        num_features=int(data.x.shape[1]),
        num_relations=int(meta["num_relations"]),
    )
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, data


def test_calculate_ead():
    revenue = 1_000_000_000.0
    expected = revenue * (DSO_DAYS / 365.0)
    assert calculate_ead(revenue) == pytest.approx(expected, rel=1e-12)
    assert calculate_ead(0.0) == 0.0
    assert calculate_ead(-500.0) == 0.0


def test_calculate_expected_loss():
    pd_val = 0.10
    ead = 200.0
    assert BASEL_LGD_CORPORATE == pytest.approx(0.40)
    assert calculate_expected_loss(pd_val, ead) == pytest.approx(8.0)
    assert calculate_expected_loss(pd_val, ead, lgd=0.45) == pytest.approx(9.0)


def test_calculate_systemic_risk():
    baseline_pds = [0.10, 0.20, 0.05]
    shocked_pds = [0.10, 0.25, 0.05]
    revenues = [100.0, 200.0, 50.0]
    idx_to_entity = {0: "comp_0", 1: "comp_1", 2: "comp_2"}

    total_loss, affected = calculate_systemic_risk(
        baseline_pds, shocked_pds, revenues, idx_to_entity, target_idx=0
    )
    expected_el_1 = 0.05 * 0.40 * (200.0 * (55.0 / 365.0))
    assert len(affected) == 1
    assert affected[0]["company_id"] == "comp_1"
    assert affected[0]["delta_pd"] == pytest.approx(0.05)
    assert total_loss == pytest.approx(expected_el_1, rel=1e-12)


def test_shock_bounds_and_validation():
    data = build_dataset(str(NODES_CSV), str(EDGES_CSV))

    with pytest.raises(IndexError):
        apply_node_shock(data, -1)
    with pytest.raises(IndexError):
        apply_node_shock(data, data.num_nodes)
    with pytest.raises(IndexError):
        apply_edge_shock(data, -1, 0)
    with pytest.raises(ValueError):
        apply_edge_shock(data, 0, 0)

    target_idx = 0
    original_edge_count = data.edge_index.shape[1]
    shocked_n = apply_node_shock(data, target_idx)
    assert shocked_n.edge_index.shape[1] < original_edge_count
    assert torch.all(shocked_n.x[target_idx] == 0.0)

    src = int(data.edge_index[0, 0])
    tgt = int(data.edge_index[1, 0])
    shocked_e = apply_edge_shock(data, src, tgt)
    assert shocked_e.edge_index.shape[1] < original_edge_count


def test_run_stress_test_monotonic_and_upstream():
    model, data = _load_trained_artifacts()

    # Check node removal monotonicity & upstream Polestar loss > 0
    polestar_idx = data.company_names.index("Polestar")
    polestar_uuid = data.idx_to_entity[polestar_idx]
    res_polestar = run_stress_test(model, data, polestar_uuid, shock_type="node_removal")
    assert res_polestar["total_systemic_loss_increase"] > 0.0
    assert all(a["delta_pd"] >= 0.0 for a in res_polestar["affected_nodes"])

    # Check bilateral edge removal on a real present directed edge
    src_idx = int(data.edge_index[0, 0])
    tgt_idx = int(data.edge_index[1, 0])
    src_uuid = data.idx_to_entity[src_idx]
    tgt_uuid = data.idx_to_entity[tgt_idx]
    res_edge = run_stress_test(model, data, tgt_uuid, shock_type="edge_removal", source_uuid=src_uuid)
    assert res_edge["shock_type"] == "edge_removal"
    assert res_edge["total_systemic_loss_increase"] >= 0.0
    assert all(a["delta_pd"] >= 0.0 for a in res_edge["affected_nodes"])
