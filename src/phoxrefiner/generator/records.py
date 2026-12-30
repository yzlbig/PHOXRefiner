"""Pure Python input checks shared by training, dry runs and generation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from ..data.prompts import COMPACT_RULE
from ..io import records

# Exclude outcomes, reference answers, provenance and all other private metadata.
PROMPT_FIELDS = (
    "unit_uid",
    "unit_id",
    "unit_sites",
    "group_id",
    "current_fragment",
    "reference_cuts",
    "reference_ligand_smiles",
)


def read_rows(path: Path) -> list[dict]:
    rows = list(records(path))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_tasks(records: list[dict], split: str | None = None) -> None:
    seen = set()
    for i, row in enumerate(records, 1):
        turns = row.get("conversations", [])
        roles = [turn["from"] for turn in turns]
        if not (
            roles == ["system", "human", "gpt"] or (split is None and roles == ["system", "human"])
        ):
            raise ValueError(f"Unexpected roles at row {i}: {roles}")
        if not all(isinstance(t["value"], str) and t["value"].strip() for t in turns):
            raise ValueError(f"Empty dialogue content at row {i}")
        meta = row["meta"]
        uid = meta["unit_uid"]
        if not uid or uid in seen or not meta["group_id"]:
            raise ValueError(f"Missing group or missing/duplicate task ID at row {i}")
        seen.add(uid)
        if meta["unit_id"] not in {"R1", "R2", "R3", "R1+R2"}:
            raise ValueError(f"Unknown edit unit at row {i}")
        if split and meta.get("split") != split:
            raise ValueError(f"{uid} must have meta.split={split}")


def turns_for(row: dict, original: bool) -> list[dict]:
    """T0 fit and initial pool used the shorter instruction. Preserve user text."""
    turns = [dict(t) for t in row["conversations"]]
    if original:
        turns[0]["value"] = turns[0]["value"].removesuffix("\n" + COMPACT_RULE)
    return turns


def question(row: dict, original: bool) -> dict:
    meta = {k: row["meta"][k] for k in PROMPT_FIELDS}
    meta["sample_uid"] = meta["unit_uid"]
    return {"meta": meta, "conversations": turns_for(row, original)[:2]}


def prepare(train: list[dict], val: list[dict], feedback: list[dict] | None):
    check_tasks(train, "train")
    check_tasks(val, "val")
    by_id = {r["meta"]["unit_uid"]: r for r in train}
    groups = {r["meta"]["group_id"] for r in train}
    if any(r["meta"]["group_id"] in groups or r["meta"]["unit_uid"] in by_id for r in val):
        raise ValueError("Generator training and validation groups/tasks overlap")

    original = feedback is None
    examples = [(turns_for(r, original), 1.0) for r in train]
    validation = [(turns_for(r, original), 1.0) for r in val]
    if original:
        return examples, validation

    used = set()
    for row in feedback:
        uid = row["case_uid"]
        if uid not in by_id or row["unit_id"] != by_id[uid]["meta"]["unit_id"]:
            raise ValueError(f"Feedback does not match a training task: {uid}")
        if "group_id" in row and row["group_id"] != by_id[uid]["meta"]["group_id"]:
            raise ValueError(f"Feedback group mismatch: {uid}")
        fragment = row["fragment"]
        if not isinstance(fragment, str) or not fragment or any(c.isspace() for c in fragment):
            raise ValueError(f"Expected a single fragment string: {uid}")
        key = (uid, fragment)
        if key in used:
            raise ValueError(f"Duplicate feedback for {uid}")
        used.add(key)
        w = row["weight"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
            raise ValueError(f"Invalid feedback weight: {uid}")
        # Only the task ID, unit, fragment and weight are used. Never trust
        # externally supplied conversations, including those from evaluation.
        prompt = by_id[uid]["conversations"][:2]
        answer = {"from": "gpt", "value": f"{row['unit_id']}: {fragment}"}
        examples.append((prompt + [answer], float(w)))
    if not feedback or not math.isclose(
        math.fsum(w for _, w in examples[len(train) :]), len(feedback), rel_tol=1e-6
    ):
        raise ValueError("Feedback must be nonempty and normalized to mean weight one")
    return examples, validation


def encode(tokenizer, turns: list[dict], weight: float | None = None) -> dict:
    """Single-turn Llama 3 SFT. Only the fragment answer and EOT have labels."""

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def header(role):
        return f"<|start_header_id|>{role}<|end_header_id|>\n\n"

    source = [tokenizer.bos_token_id]
    source += tokens(header("system") + turns[0]["value"] + "<|eot_id|>")
    source += tokens(header("user") + turns[1]["value"] + "<|eot_id|>" + header("assistant"))
    target = tokens(turns[2]["value"] + "<|eot_id|>")
    if len(source) + len(target) > 1024:
        raise ValueError("SFT sequence exceeds 1024 tokens. Review the input before training.")
    data = {"input_ids": source + target, "labels": [-100] * len(source) + target}
    if weight is not None:
        data["weight"] = weight
    return data
