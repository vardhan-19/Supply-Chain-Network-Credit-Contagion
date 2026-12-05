"""
model/gnn_model.py
==================
Graph neural network and tabular baseline architectures for supply chain default prediction.

All models expose a uniform interface:
    forward(x, edge_index=None, edge_attr=None, edge_type=None) -> log_probs [N, 2]
    forward_logits(x, edge_index=None, edge_attr=None, edge_type=None) -> logits [N, 2]

Architectures:
  - FeatureOnlyMLP : Node-feature-only MLP baseline ignoring graph topology.
  - SupplyChainGNN : Two-layer edge-weighted GCN (GCNConv with residual skip).
  - SupplyChainRGCN: Two-layer Relational GCN (RGCNConv with basis decomposition
                     over 6 relationship types + residual skip).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, RGCNConv


class FeatureOnlyMLP(nn.Module):
    """Node-feature-only MLP ablation model ignoring graph topology."""

    def __init__(self, num_features: int, hidden_dim: int = 64, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward_logits(self, x, edge_index=None, edge_attr=None, edge_type=None):
        return self.net(x)

    def forward(self, x, edge_index=None, edge_attr=None, edge_type=None):
        return F.log_softmax(self.forward_logits(x, edge_index, edge_attr, edge_type), dim=-1)


class SupplyChainGNN(nn.Module):
    """
    Two-layer edge-weighted Graph Convolutional Network (GCN) with normalized
    transmission weights w_ij and residual linear skip connection.
    """

    def __init__(self, num_features: int, hidden_dim: int = 64, dropout: float = 0.4):
        super().__init__()
        self.lin_in = nn.Linear(num_features, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = GCNConv(hidden_dim, 32)
        self.skip = nn.Linear(hidden_dim, 32)
        self.lin_out = nn.Linear(32, 2)

    def forward_logits(self, x, edge_index, edge_attr=None, edge_type=None):
        edge_weight = edge_attr.view(-1) if edge_attr is not None else None
        h0 = F.relu(self.norm1(self.lin_in(x)))
        h1 = F.relu(self.conv1(h0, edge_index, edge_weight=edge_weight))
        h1 = self.dropout(h1)
        h2 = F.relu(self.conv2(h1, edge_index, edge_weight=edge_weight) + self.skip(h0))
        return self.lin_out(h2)

    def forward(self, x, edge_index, edge_attr=None, edge_type=None):
        return F.log_softmax(self.forward_logits(x, edge_index, edge_attr, edge_type), dim=-1)


class SupplyChainRGCN(nn.Module):
    """
    Relational Graph Convolutional Network (Schlichtkrull et al., 2018) with
    basis decomposition across typed financial & physical supply edges.
    """

    def __init__(
        self,
        num_features: int,
        num_relations: int = 6,
        hidden_dim: int = 64,
        num_bases: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.num_relations = num_relations
        self.lin_in = nn.Linear(num_features, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv1 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations, num_bases=num_bases)
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = RGCNConv(hidden_dim, 32, num_relations=num_relations, num_bases=num_bases)
        self.skip = nn.Linear(hidden_dim, 32)
        self.lin_out = nn.Linear(32, 2)

    def forward_logits(self, x, edge_index, edge_attr=None, edge_type=None):
        if edge_type is None:
            edge_type = torch.zeros(edge_index.shape[1], dtype=torch.long, device=edge_index.device)
        h0 = F.relu(self.norm1(self.lin_in(x)))
        h1 = F.relu(self.conv1(h0, edge_index, edge_type))
        h1 = self.dropout(h1)
        h2 = F.relu(self.conv2(h1, edge_index, edge_type) + self.skip(h0))
        return self.lin_out(h2)

    def forward(self, x, edge_index, edge_attr=None, edge_type=None):
        return F.log_softmax(self.forward_logits(x, edge_index, edge_attr, edge_type), dim=-1)


def build_model_by_name(arch: str, num_features: int, num_relations: int = 6) -> nn.Module:
    """Factory instantiating FeatureOnlyMLP, SupplyChainGNN, or SupplyChainRGCN."""
    if arch == "FeatureOnlyMLP":
        return FeatureOnlyMLP(num_features=num_features)
    if arch == "SupplyChainGNN":
        return SupplyChainGNN(num_features=num_features)
    if arch == "SupplyChainRGCN":
        return SupplyChainRGCN(num_features=num_features, num_relations=num_relations)
    raise ValueError(f"Unknown model architecture: {arch}")


if __name__ == "__main__":
    for arch in ("FeatureOnlyMLP", "SupplyChainGNN", "SupplyChainRGCN"):
        m = build_model_by_name(arch, num_features=22)
        print(f"Instantiated {arch}: {sum(p.numel() for p in m.parameters())} params")
