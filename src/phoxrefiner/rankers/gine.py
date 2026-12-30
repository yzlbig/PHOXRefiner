"""Molecular message passing and fusion with descriptors."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GINELayer(nn.Module):
    def __init__(self, hidden_dim: int, bond_feat_dim: int, dropout: float = 0.1):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_mlp = nn.Sequential(
            nn.Linear(bond_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(self.node_mlp((1.0 + self.eps) * x) + x)
        src = edge_index[0]
        dst = edge_index[1]
        edge_msg = self.edge_mlp(edge_attr)
        msg = F.relu(x[src] + edge_msg)
        agg = x.new_zeros(x.shape)
        agg.index_add_(0, dst, msg)
        out = self.node_mlp((1.0 + self.eps) * x + agg)
        return self.norm(out + x)


class GINELigandEncoder(nn.Module):
    def __init__(
        self,
        atom_feat_dim: int,
        bond_feat_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        dropout: float = 0.1,
        output_dim: int = 256,
        use_2d_descriptors: bool = False,
        descriptor_dim: int = 2058,
        descriptor_hidden_dim: int = 256,
    ):
        super().__init__()
        self.use_2d_descriptors = bool(use_2d_descriptors)
        self.input_proj = nn.Sequential(
            nn.Linear(atom_feat_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList(
            [GINELayer(hidden_dim, bond_feat_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )
        if self.use_2d_descriptors:
            self.desc_mlp = nn.Sequential(
                nn.Linear(descriptor_dim, descriptor_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(descriptor_hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(descriptor_hidden_dim, output_dim),
                nn.LayerNorm(output_dim),
            )
            self.fusion = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.GELU(),
                nn.LayerNorm(output_dim),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim),
            )
        else:
            self.desc_mlp = None
            self.fusion = None

    def forward(self, graph_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.input_proj(graph_batch["node_features"])
        edge_index = graph_batch["edge_index"]
        edge_attr = graph_batch["edge_features"]
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)

        batch_index = graph_batch["batch_index"]
        n_graphs = int(batch_index.max().item()) + 1 if batch_index.numel() else 0
        pooled = x.new_zeros((n_graphs, x.size(-1)))
        pooled.index_add_(0, batch_index, x)
        counts = (
            torch.bincount(batch_index, minlength=n_graphs).to(x.dtype).clamp_min(1.0).unsqueeze(-1)
        )
        pooled = pooled / counts
        h_gine = self.proj(pooled)
        if self.use_2d_descriptors:
            desc = graph_batch["descriptor_features"].to(dtype=h_gine.dtype, device=h_gine.device)
            h_desc = self.desc_mlp(desc)
            h_gine = self.fusion(torch.cat([h_gine, h_desc], dim=-1))
        return F.normalize(h_gine, p=2, dim=-1)
