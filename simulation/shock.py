"""
simulation/shock.py
===================
Bounds-checked structural node removal (SCR-NR) and edge severance (SCR-ER)
graph perturbation operators.

Guarantees:
  - Validates node bounds (`IndexError` on < 0 or >= num_nodes).
  - Validates bilateral edge presence (`ValueError` when removing a non-existent edge).
  - Slices all attached edge tensors (`edge_attr`, `edge_type`, `edge_credit_usd`,
    `edge_ownership_pct`, `edge_payment_days`) consistently.
"""

import copy
import torch
from torch_geometric.data import Data


def _slice_edge_attributes(shocked_data: Data, mask: torch.Tensor) -> None:
    """Slice all edge-aligned attributes consistently using boolean `mask`."""
    edge_index = shocked_data.edge_index
    num_edges = edge_index.shape[1]
    shocked_data.edge_index = edge_index[:, mask]

    for attr_name in (
        "edge_attr",
        "edge_type",
        "edge_credit_usd",
        "edge_ownership_pct",
        "edge_payment_days",
    ):
        val = getattr(shocked_data, attr_name, None)
        if val is not None and isinstance(val, torch.Tensor) and val.shape[0] == num_edges:
            setattr(shocked_data, attr_name, val[mask])

    if hasattr(shocked_data, "edge_type_names") and isinstance(shocked_data.edge_type_names, list):
        if len(shocked_data.edge_type_names) == num_edges:
            mask_list = mask.tolist()
            shocked_data.edge_type_names = [
                name for name, keep in zip(shocked_data.edge_type_names, mask_list) if keep
            ]


def apply_node_shock(data: Data, target_node_idx: int) -> Data:
    """
    Simulate firm insolvency via node removal (SCR-NR).
    Removes all incident edges and zeroes features for `target_node_idx`.
    Raises IndexError if target_node_idx is out of bounds.
    """
    num_nodes = int(data.num_nodes)
    if target_node_idx < 0 or target_node_idx >= num_nodes:
        raise IndexError(
            f"target_node_idx={target_node_idx} out of bounds for graph with num_nodes={num_nodes}"
        )

    shocked_data = copy.deepcopy(data)
    edge_index = shocked_data.edge_index
    mask = (edge_index[0] != target_node_idx) & (edge_index[1] != target_node_idx)
    _slice_edge_attributes(shocked_data, mask)

    if shocked_data.x is not None:
        shocked_data.x[target_node_idx] = 0.0

    return shocked_data


def apply_edge_shock(
    data: Data,
    source_idx: int,
    target_idx: int,
    relationship_type: str | None = None,
) -> Data:
    """
    Simulate a bilateral supply or credit line severance (SCR-ER).
    Raises IndexError if source/target index is out of bounds.
    Raises ValueError if the requested directed edge does not exist.
    """
    num_nodes = int(data.num_nodes)
    if source_idx < 0 or source_idx >= num_nodes:
        raise IndexError(f"source_idx={source_idx} out of bounds for num_nodes={num_nodes}")
    if target_idx < 0 or target_idx >= num_nodes:
        raise IndexError(f"target_idx={target_idx} out of bounds for num_nodes={num_nodes}")

    shocked_data = copy.deepcopy(data)
    edge_index = shocked_data.edge_index
    match_pair = (edge_index[0] == source_idx) & (edge_index[1] == target_idx)

    if relationship_type is not None and hasattr(shocked_data, "edge_type_names"):
        type_mask = torch.tensor(
            [str(n) == relationship_type for n in shocked_data.edge_type_names],
            dtype=torch.bool,
            device=edge_index.device,
        )
        match_pair = match_pair & type_mask

    if not bool(match_pair.any().item()):
        rel_msg = f" with relationship_type='{relationship_type}'" if relationship_type else ""
        raise ValueError(
            f"Directed edge ({source_idx} -> {target_idx}){rel_msg} does not exist in graph."
        )

    keep_mask = ~match_pair
    _slice_edge_attributes(shocked_data, keep_mask)
    return shocked_data
