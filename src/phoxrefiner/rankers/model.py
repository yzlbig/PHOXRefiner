"""Reference-aware dual encoder and scaled diagonal bilinear matching."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .gine import GINELigandEncoder
from .graph import ATOM_FEAT_DIM, BOND_FEAT_DIM, RDKit2D_DESCRIPTOR_DIM
from .rxnfp import ConditionAwareRXNFPEncoder


class PointAuxHead(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.high_head = nn.Linear(hidden_dim // 2, 1)
        self.ee_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, h_ligand: torch.Tensor, h_context: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = torch.cat(
            [h_ligand, h_context, h_ligand * h_context, torch.abs(h_ligand - h_context)], dim=-1
        )
        z = self.net(feat)
        return {"high_ee_logit": self.high_head(z), "ee_pred": self.ee_head(z)}


class GINERXNFPConditionDualEncoderScorer(nn.Module):
    def __init__(
        self,
        context_encoder: ConditionAwareRXNFPEncoder,
        gine_hidden_dim: int = 256,
        gine_layers: int = 4,
        gine_dropout: float = 0.1,
        output_dim: int = 256,
        use_ligand_2d_descriptors: bool = True,
        morgan_bits: int = 2048,
        descriptor_hidden_dim: int = 256,
        use_logit_scale: bool = True,
        initial_logit_scale: float = 10.0,
        max_logit_scale: float = 20.0,
        use_structured_context_branch: bool = False,
        matching_type: str = "diagonal_bilinear",
    ):
        super().__init__()
        self.use_logit_scale = bool(use_logit_scale)
        self.max_logit_scale = float(max_logit_scale)
        self.use_structured_context_branch = bool(use_structured_context_branch)
        self.matching_type = str(matching_type)
        init_scale = max(float(initial_logit_scale), 1e-6)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        self.ligand_encoder = GINELigandEncoder(
            atom_feat_dim=ATOM_FEAT_DIM,
            bond_feat_dim=BOND_FEAT_DIM,
            hidden_dim=gine_hidden_dim,
            num_layers=gine_layers,
            dropout=gine_dropout,
            output_dim=output_dim,
            use_2d_descriptors=bool(use_ligand_2d_descriptors),
            descriptor_dim=int(morgan_bits) + RDKit2D_DESCRIPTOR_DIM,
            descriptor_hidden_dim=int(descriptor_hidden_dim),
        )
        self.context_encoder = context_encoder
        if self.use_structured_context_branch:
            raise ValueError("This release supports the text-only reaction encoder.")
        self.match_weight = nn.Parameter(torch.ones(output_dim))
        # Keep the archived point head for checkpoint compatibility and dropout order.
        # It contributes no term to D, E, or F.
        self.point_head = PointAuxHead(output_dim, hidden_dim=gine_hidden_dim, dropout=gine_dropout)

    def encode_ligand_graph(self, graph_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.ligand_encoder(graph_batch)

    def encode_context_text(
        self, context_texts: list[str], structured_context: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        return self.context_encoder(context_texts)

    def score_from_embeddings(
        self, h_ligand: torch.Tensor, h_context: torch.Tensor
    ) -> torch.Tensor:
        if self.matching_type == "diagonal_bilinear":
            return (
                self.match_weight.to(dtype=h_ligand.dtype, device=h_ligand.device)
                * h_ligand
                * h_context
            ).sum(dim=-1, keepdim=True)
        return (h_ligand * h_context).sum(dim=-1, keepdim=True)

    def current_logit_scale(self) -> torch.Tensor:
        if not self.use_logit_scale:
            return self.logit_scale.new_tensor(1.0)
        return torch.exp(self.logit_scale).clamp(max=self.max_logit_scale)

    def scale_rank_logit(self, cosine_delta: torch.Tensor) -> torch.Tensor:
        if not self.use_logit_scale:
            return cosine_delta
        return (
            self.current_logit_scale().to(device=cosine_delta.device, dtype=cosine_delta.dtype)
            * cosine_delta
        )

    def forward_pair(
        self, batch: dict[str, Any], clamp_mode: Any = None
    ) -> dict[str, torch.Tensor]:
        h_context = self.encode_context_text(batch["context_text"], batch.get("structured_context"))
        h_reference = self.encode_ligand_graph(batch["reference_graph"])
        h_candidate = self.encode_ligand_graph(batch["candidate_graph"])

        score_reference = self.score_from_embeddings(h_reference, h_context)
        score_candidate = self.score_from_embeddings(h_candidate, h_context)
        cosine_delta = score_candidate - score_reference
        rank_logit = self.scale_rank_logit(cosine_delta)
        self.point_head(h_reference, h_context)
        self.point_head(h_candidate, h_context)
        return {
            "score_candidate": score_candidate,
            "score_reference": score_reference,
            "cosine_delta": cosine_delta,
            "rank_logit": rank_logit,
            "pair_prob": torch.sigmoid(rank_logit),
            "current_logit_scale": self.current_logit_scale().detach(),
            "h_candidate": h_candidate,
            "h_reference": h_reference,
            "h_context": h_context,
        }
