from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NODES_CSV = PROJECT_ROOT / "data" / "processed" / "node_features_X.csv"
EDGES_CSV = PROJECT_ROOT / "data" / "processed" / "edge_features_W.csv"


def _expected_counts() -> tuple[int, int]:
    nodes_n = len(pd.read_csv(NODES_CSV))
    edges_n = len(pd.read_csv(EDGES_CSV))
    assert nodes_n == 116
    assert edges_n == 1067
    return nodes_n, edges_n


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "running"


def test_get_graph_topology(client):
    expected_nodes, expected_edges = _expected_counts()
    response = client.get("/graph")
    assert response.status_code == 200
    data = response.json()
    assert "nodes" in data and "links" in data
    assert len(data["nodes"]) == expected_nodes
    assert len(data["links"]) == expected_edges

    first_node = data["nodes"][0]
    for key in ("id", "name", "pd", "p_distress", "risk_tier", "upstream_pagerank", "sector", "tier", "country"):
        assert key in first_node

    subs = [n["name"] for n in data["nodes"] if n["is_subsidiary"]]
    assert subs == ["SK On"]


def test_predict_endpoint(client):
    expected_nodes, _ = _expected_counts()
    response = client.post("/predict")
    assert response.status_code == 200
    predictions = response.json()
    assert isinstance(predictions, list)
    assert len(predictions) == expected_nodes

    pds = [p["pd"] for p in predictions]
    for item in predictions:
        assert "company_id" in item
        assert "company_name" in item
        assert 0.0 <= item["pd"] <= 1.0
        assert 0.0 <= item["p_distress"] <= 1.0
        assert item["risk_tier"] in ("Low", "Medium", "High")
    assert len(set(round(v, 5) for v in pds)) > 20


def test_simulate_node_removal_monotonic(client):
    nodes = client.get("/graph").json()["nodes"]
    target_id = nodes[0]["id"]

    response = client.post(
        "/simulate",
        json={"target_company_id": target_id, "shock_type": "node_removal"},
    )
    assert response.status_code == 200
    result = response.json()

    assert result["shocked_company"] == target_id
    assert result["shock_type"] == "node_removal"
    assert result["lgd_benchmark"] == pytest.approx(0.40)
    assert result["dso_days"] == pytest.approx(55.0)
    assert result["total_systemic_loss_increase"] >= 0.0
    for aff in result["affected_nodes"]:
        assert aff["delta_pd"] >= 0.0
        assert aff["after_pd"] >= aff["before_pd"]
        assert aff["el_increase"] >= 0.0


def test_simulate_edge_removal(client):
    links = client.get("/graph").json()["links"]
    first_link = links[0]
    source_id = first_link["source"]
    target_id = first_link["target"]

    response = client.post(
        "/simulate",
        json={
            "target_company_id": target_id,
            "source_company_id": source_id,
            "shock_type": "edge_removal",
        },
    )
    assert response.status_code == 200
    result = response.json()

    assert result["shocked_company"] == target_id
    assert result["source_company"] == source_id
    assert result["shock_type"] == "edge_removal"
    assert result["total_systemic_loss_increase"] >= 0.0
    for aff in result["affected_nodes"]:
        assert aff["delta_pd"] >= 0.0


def test_simulate_http_error_statuses(client):
    nodes = client.get("/graph").json()["nodes"]
    target_id = nodes[0]["id"]

    # Missing source_company_id on edge_removal -> HTTP 400
    r_missing = client.post("/simulate", json={"target_company_id": target_id, "shock_type": "edge_removal"})
    assert r_missing.status_code == 400

    # Non-existent company UUID -> HTTP 404
    r_not_found = client.post("/simulate", json={"target_company_id": "nonexistent-uuid", "shock_type": "node_removal"})
    assert r_not_found.status_code == 404

    # Non-existent bilateral edge -> HTTP 404
    r_bad_edge = client.post(
        "/simulate",
        json={"target_company_id": target_id, "source_company_id": target_id, "shock_type": "edge_removal"},
    )
    assert r_bad_edge.status_code == 404

    # Unsupported shock type -> HTTP 422
    r_bad_shock = client.post("/simulate", json={"target_company_id": target_id, "shock_type": "invalid_mode"})
    assert r_bad_shock.status_code == 422

    # Empty JSON payload -> HTTP 422
    r_empty = client.post("/simulate", json={})
    assert r_empty.status_code == 422
