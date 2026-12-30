"""RXNFP context encoder. Load a local, pretrained Reaction-BERT backbone."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _unwrap_backbone(model: nn.Module) -> nn.Module:
    candidates = [
        model,
        getattr(model, "bert", None),
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "bert", None),
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "forward"):
            return cand
    return model


def _hidden_size(model: nn.Module) -> int:
    for cand in [model, _unwrap_backbone(model)]:
        cfg = getattr(cand, "config", None)
        if cfg is not None and hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
    raise RuntimeError("Could not infer RXNFP/Reaction-BERT hidden_size")


def _resize_embeddings(model: nn.Module, tokenizer: Any) -> None:
    for cand in [model, _unwrap_backbone(model)]:
        if hasattr(cand, "resize_token_embeddings"):
            cand.resize_token_embeddings(len(tokenizer))
            return
    raise RuntimeError("RXNFP/Reaction-BERT model does not expose resize_token_embeddings")


class ConditionAwareRXNFPEncoder(nn.Module):
    def __init__(
        self,
        rxnfp_model: nn.Module,
        tokenizer: Any,
        output_dim: int = 256,
        max_length: int = 256,
        dropout: float = 0.1,
        pooling: str = "cls",
    ):
        super().__init__()
        self.rxnfp_model = rxnfp_model
        self.backbone = _unwrap_backbone(rxnfp_model)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.pooling = str(pooling)
        self.projection = nn.Sequential(
            nn.Linear(_hidden_size(self.backbone), output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )

    def resize_token_embeddings(self) -> None:
        _resize_embeddings(self.rxnfp_model, self.tokenizer)

    def forward(self, context_texts: list[str]) -> torch.Tensor:
        enc = self.tokenizer(
            context_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = next(self.parameters()).device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is None and isinstance(out, (tuple, list)) and len(out) > 0:
            hidden = out[0]
        if hidden is None:
            raise RuntimeError("RXNFP/Reaction-BERT forward did not return hidden states")

        if self.pooling == "mean":
            mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        else:
            pooled = hidden[:, 0, :]
        return F.normalize(self.projection(pooled), p=2, dim=-1)


def extend_tokenizer(
    tokenizer: Any, field_tokens: Sequence[str], condition_tokens: Sequence[str]
) -> tuple[int, int]:
    added_special = 0
    if hasattr(tokenizer, "add_special_tokens"):
        added_special = int(
            tokenizer.add_special_tokens({"additional_special_tokens": list(field_tokens)}) or 0
        )
    added_condition = 0
    if hasattr(tokenizer, "add_tokens"):
        added_condition = int(tokenizer.add_tokens(list(condition_tokens)) or 0)
    return added_special, added_condition
