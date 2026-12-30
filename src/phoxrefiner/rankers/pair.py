"""Shared forward path. Model inputs are restricted to context and ligands."""

import re
from functools import partial
from hashlib import sha256

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import BertModel, BertTokenizer

from .context import (
    FIELD_TOKENS,
    build_context_text,
    collect_condition_tokens,
    context_sample,
)
from .graph import collate_graphs
from .model import GINERXNFPConditionDualEncoderScorer
from .protocol import digest, metrics
from .rxnfp import ConditionAwareRXNFPEncoder, extend_tokenizer


class ReactionTokenizer(BertTokenizer):
    """RXNFP-compatible SMILES token boundaries, preserving case and bracket atoms."""

    symbols = re.compile(
        r"%\(\d{3}\)|\[[^\]]+\]|Br|Cl|>>|%\d{2}|"
        r"[BCFNOSPIbcnosp0-9()|.=#+\\/:~@?>*$%-]"
    )

    def _tokenize(self, text):
        return self.symbols.findall(text)


def build_model(train, backbone, device):
    # Construct the backbone first, as in the original implementation. The
    # state dict has both rxnfp_model.* and backbone.* aliases for this encoder.
    base = BertModel.from_pretrained(str(backbone), local_files_only=True, use_safetensors=True)
    base.eval().to(device)
    tokenizer = ReactionTokenizer(vocab_file=str(backbone / "vocab.txt"), do_lower_case=False)
    tokens = collect_condition_tokens(context_sample(row["context"]) for row in train)
    extend_tokenizer(tokenizer, FIELD_TOKENS, tokens)
    encoder = ConditionAwareRXNFPEncoder(base, tokenizer)
    encoder.resize_token_embeddings()
    return GINERXNFPConditionDualEncoderScorer(encoder).to(device)


def restore(model, checkpoint, train, data, backbone, arm=None):
    """Accept original or public checkpoints. Never silently mix split vocabularies."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if arm and cfg.get("arm", "D") != arm:
        raise ValueError(f"Expected an {arm} checkpoint")
    if "train_digest" in cfg:
        if digest(train) != cfg["train_digest"]:
            raise ValueError("Checkpoint and training data disagree")
    elif sha256((data / "train.jsonl").read_bytes()).hexdigest() != cfg["data_sha256"]["train"]:
        raise ValueError("Archived checkpoint requires its original training file")
    if sha256((backbone / "model.safetensors").read_bytes()).hexdigest() != cfg["backbone_sha256"]:
        raise ValueError("Checkpoint and model.safetensors disagree")
    if (
        "vocab_sha256" in cfg
        and sha256((backbone / "vocab.txt").read_bytes()).hexdigest() != cfg["vocab_sha256"]
    ):
        raise ValueError("Checkpoint and vocab.txt disagree")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    return saved["epoch"], cfg.get("arm", "D"), cfg["seed"]


def inputs(rows, generated=False):
    keys = (
        ("reference_ligand_smiles", "candidate_ligand_smiles")
        if generated
        else ("ref_ligand_smiles", "cand_ligand_smiles")
    )
    return [
        {
            "index": i,
            "ref": r[keys[0]],
            "cand": r[keys[1]],
            "text": build_context_text(context_sample(r["context"])),
            "delta": 0.0 if generated else float(r["delta_ee"]),
        }
        for i, r in enumerate(rows)
    ]


def collate(items, featurizer):
    return {
        "context_text": [r["text"] for r in items],
        "reference_graph": collate_graphs([r["ref"] for r in items], featurizer),
        "candidate_graph": collate_graphs([r["cand"] for r in items], featurizer),
        "sample_index": [r["index"] for r in items],
        "delta_ee": torch.tensor([r["delta"] for r in items], dtype=torch.float32),
    }


def loader(items, featurizer, seed, training=False):
    return DataLoader(
        items,
        batch_size=64 if training else 128,
        shuffle=training,
        collate_fn=partial(collate, featurizer=featurizer),
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def forward(model, batch, device):
    features = {"context_text": batch["context_text"]}
    for key in ("reference_graph", "candidate_graph"):
        graph = batch[key]
        if not graph["valid"].all() or not graph["descriptor_valid"].all():
            raise ValueError(f"Invalid graph or descriptor in {key}")
        features[key] = {k: v.to(device) for k, v in graph.items()}
    out = model.forward_pair(features)
    if not torch.isfinite(out["rank_logit"]).all():
        raise FloatingPointError("Non-finite score")
    return out


def pair_loss(out, delta):
    z = out["rank_logit"].reshape(-1)
    gap = (out["score_candidate"] - out["score_reference"]).reshape(-1)
    bce = F.softplus(-z)
    # The selection criterion uses the unscaled bilinear score difference.
    val = bce + 0.05 * F.relu(0.1 - gap)
    dot = ((out["h_candidate"] - out["h_reference"]) * out["h_context"]).sum(-1)
    train = (delta.reshape(-1).abs() / 20).clamp(0.2, 2.0) * bce + 0.05 * F.relu(0.1 - dot)
    return train, val, bce


@torch.no_grad()
def evaluate(model, batches, raw, device):
    model.eval()
    rows = []
    loss = 0.0
    for batch in batches:
        out = forward(model, batch, device)
        _, val, bce = pair_loss(out, batch["delta_ee"].to(device))
        loss += float(val.double().sum())
        z = out["rank_logit"].flatten()
        values = torch.stack(
            (
                z,
                z.sigmoid(),
                bce,
                out["score_reference"].flatten(),
                out["score_candidate"].flatten(),
            ),
            1,
        )
        for index, (logit, p, cross, sref, scand) in zip(
            batch["sample_index"], values.tolist(), strict=True
        ):
            if index != len(rows):
                raise ValueError("Evaluation order changed")
            source = raw[index]
            row = {
                k: source[k]
                for k in (
                    "pair_uid",
                    "group_id",
                    "ref_point_uid",
                    "cand_point_uid",
                    "ee_ref",
                    "ee_cand",
                    "delta_ee",
                    "heldout_side",
                    "heldout_key",
                )
                if k in source
            }
            row.update(
                logit=logit,
                preference=p,
                bce=cross,
                s_ref=sref,
                s_cand=scand,
                strict_correct=logit > 0,
            )
            rows.append(row)
    if len(rows) != len(raw):
        raise ValueError("Incomplete evaluation")
    return dict(metrics(rows), val_loss=loss / len(rows)), rows
