from pathlib import Path
import networkx as nx
import pandas as pd
from graph.build_graph import build_graph, build_multigraph
from graph.network_metrics import compute_topological_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NODES_CSV = PROJECT_ROOT / "data" / "processed" / "node_features_X.csv"
EDGES_CSV = PROJECT_ROOT / "data" / "processed" / "edge_features_W.csv"


def test_build_graph_and_connectivity():
    G = build_graph(str(EDGES_CSV))
    MG = build_multigraph(str(EDGES_CSV))
    assert isinstance(G, nx.DiGraph)
    assert isinstance(MG, nx.MultiDiGraph)

    nodes_df = pd.read_csv(NODES_CSV)
    edges_df = pd.read_csv(EDGES_CSV)
    assert G.number_of_nodes() == len(nodes_df) == 116
    assert G.number_of_edges() == 845
    assert MG.number_of_edges() == len(edges_df) == 1067
    assert nx.number_weakly_connected_components(G) == 1
    assert nx.number_of_isolates(G) == 0


def test_topological_metrics_computation():
    G = nx.DiGraph()
    G.add_edge("comp_A", "comp_B", relationship_type="tier1_supplier", confidence=1.0, weight=0.9)
    G.add_edge("comp_B", "comp_C", relationship_type="tier1_supplier", confidence=1.0, weight=0.8)
    G.add_edge("comp_C", "comp_A", relationship_type="trade_credit", confidence=1.0, weight=0.7)

    metrics_df = compute_topological_metrics(G)
    assert isinstance(metrics_df, pd.DataFrame)
    assert len(metrics_df) == 3
    for col in (
        "entity_id",
        "in_degree",
        "out_degree",
        "betweenness_centrality",
        "eigenvector_centrality",
        "pagerank",
        "upstream_pagerank",
        "upstream_eigenvector_centrality",
        "clustering_coefficient",
    ):
        assert col in metrics_df.columns


def test_tsmc_upstream_bottleneck_centrality():
    nodes_df = pd.read_csv(NODES_CSV)
    tsmc_rank = nodes_df.sort_values("upstream_pagerank", ascending=False)["company_name"].tolist()
    assert "TSMC" in tsmc_rank[:5], f"Expected TSMC in top 5 upstream bottlenecks, got {tsmc_rank[:5]}"
