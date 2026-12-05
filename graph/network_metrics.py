import networkx as nx
import pandas as pd


def _safe_eigenvector(graph, weight_attr="weight"):
    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_edges() == 0:
        return {n: 0.0 for n in graph.nodes()}
    try:
        return nx.eigenvector_centrality(graph, max_iter=2000, weight=weight_attr)
    except (nx.PowerIterationFailedConvergence, nx.NetworkXError):
        try:
            return nx.eigenvector_centrality_numpy(graph, weight=weight_attr)
        except Exception:
            return {n: 0.0 for n in graph.nodes()}


def compute_topological_metrics(G):
    """
    Compute downstream and upstream-aware topological centralities weighted by
    normalized contagion transmission capacity (w_ij):
      - in_degree, out_degree, betweenness_centrality
      - eigenvector_centrality, pagerank (weighted by `weight`)
      - upstream_eigenvector_centrality, upstream_pagerank on G.reverse(copy=True)
      - clustering_coefficient
    Returns a pandas DataFrame keyed by entity_id.
    """
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())

    betweenness = nx.betweenness_centrality(G)
    weight_attr = "weight" if any("weight" in d for _, _, d in G.edges(data=True)) else None

    eigenvector = _safe_eigenvector(G, weight_attr=weight_attr)
    pagerank = nx.pagerank(G, weight=weight_attr) if G.number_of_nodes() > 0 else {}

    G_rev = G.reverse(copy=True)
    upstream_eigenvector = _safe_eigenvector(G_rev, weight_attr=weight_attr)
    upstream_pagerank = nx.pagerank(G_rev, weight=weight_attr) if G_rev.number_of_nodes() > 0 else {}

    G_undirected = G.to_undirected()
    clustering = nx.clustering(G_undirected)

    metrics = []
    for node in G.nodes():
        metrics.append({
            "entity_id": node,
            "in_degree": int(in_degree.get(node, 0)),
            "out_degree": int(out_degree.get(node, 0)),
            "betweenness_centrality": float(betweenness.get(node, 0.0)),
            "eigenvector_centrality": float(eigenvector.get(node, 0.0)),
            "pagerank": float(pagerank.get(node, 0.0)),
            "upstream_pagerank": float(upstream_pagerank.get(node, 0.0)),
            "upstream_eigenvector_centrality": float(upstream_eigenvector.get(node, 0.0)),
            "clustering_coefficient": float(clustering.get(node, 0.0)),
        })

    return pd.DataFrame(metrics)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    base_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(base_dir))
    from graph.build_graph import build_graph

    csv_path = base_dir / "data" / "processed" / "edge_features_W.csv"
    if not csv_path.exists():
        csv_path = base_dir / "data" / "processed" / "supply_chain_resolved.csv"
    G = build_graph(str(csv_path))
    df = compute_topological_metrics(G)
    print(df.head())
