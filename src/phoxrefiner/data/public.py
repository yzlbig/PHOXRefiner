"""Allowlisted, provenance-free inputs for a separately authorized data release."""

from .splits import CONTEXT, PARTS, require

CUT_FIELDS = (
    "site",
    "core_idx",
    "core_element",
    "fragment_idx",
    "fragment_element",
    "bond_type",
)
TASK_FIELDS = (
    "unit_uid",
    "group_id",
    "split",
    "unit_id",
    "unit_sites",
    "masked_site",
    "current_fragment",
    "reference_ligand_smiles",
)
PAIR_FIELDS = (
    "pair_uid",
    "group_id",
    "context",
    "ref_point_uid",
    "cand_point_uid",
    "ref_ligand_smiles",
    "cand_ligand_smiles",
    "ee_ref",
    "ee_cand",
    "delta_ee",
    "label",
)


def minimal_task(row, split, context=None):
    """Keep exactly what is needed for prompting, training and reference assembly."""
    original = row["meta"]
    meta = {k: original[k] for k in TASK_FIELDS}
    reaction = context if context is not None else original["context"]
    meta["context"] = {key: reaction[key] for key, _ in CONTEXT}
    meta["reference_cuts"] = [
        {k: cut[k] for k in CUT_FIELDS} for cut in original["reference_cuts"]
    ]
    n = 2 if split == "test" else 3
    if split != "test":
        meta["target_fragment"] = original["target_fragment"]
    turns = [{"from": t["from"], "value": t["value"]} for t in row["conversations"][:n]]
    return {"conversations": turns, "meta": meta}


def minimal_pool(pair):
    """Re-pool direct comparisons, dropping source annotations and unused points."""
    pool = []
    for split in PARTS:
        for row in pair[split]:
            out = {k: row[k] for k in PAIR_FIELDS}
            out["context"] = {key: row["context"][key] for key, _ in CONTEXT}
            pool.append(out)
    return sorted(pool, key=lambda r: r["pair_uid"])


def validate_public_schema(pair, tasks):
    # A malformed public bundle is rejected even in non-journal mode.
    contexts = {}
    for rows in pair.values():
        for row in rows:
            require(set(row) == set(PAIR_FIELDS), "Unexpected comparison fields")
            require(
                set(row["context"]) == {key for key, _ in CONTEXT},
                "Unexpected context fields",
            )
            contexts[row["group_id"]] = row["context"]
    for split, rows in tasks.items():
        for row in rows:
            require(row == minimal_task(row, split), f"Unexpected metadata in {split}")
            require(
                row["meta"]["context"] == contexts.get(row["meta"]["group_id"]),
                "Unmatched task context",
            )
