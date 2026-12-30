"""Rebuild journal ranker inputs from raw experimental records.

Frozen group assignments participate in the historical pair IDs. Only the
IDs are inherited. The *ranker* partitions are built independently afterward.
"""

import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from rdkit import Chem

_VERSION = "abs_ee_uncapped_noaug_reference_cut_v4_20261115"
_SOLVENTS = {
    "dichloromethane": "DCM",
    "ch2cl2": "DCM",
    "methylene chloride": "DCM",
    "dimethylformamide": "DMF",
    "n,n-dimethylformamide": "DMF",
    "dimethylacetamide": "DMA",
    "n,n-dimethylacetamide": "DMA",
    "propylene carbonate": "PC",
    "tetrahydrofuran": "THF",
}


def _serialize(payload):
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _uid(prefix, payload):
    return prefix + "_" + hashlib.sha256(_serialize(payload)).hexdigest()[:20]


def _text(value):
    return (str(value).strip() or None) if value is not None else None


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _loading(value):
    text = _text(value)
    if text is None:
        return None
    text = text.replace(" ", "")
    if "/" in text:
        parts = [_number(s) for s in text.split("/", 1)]
        if None not in parts:
            return "/".join(str(int(x)) if x.is_integer() else str(x) for x in parts)
    return text


@lru_cache(maxsize=32768)
def _canonical(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return (
        Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if mol is not None
        else None
    )


def _reaction(row):
    """Preserve the historical order of operations for group identifiers."""
    substrates = {
        _text(s.get("smiles"))
        for s in row.get("substrates") or []
        if isinstance(s, dict)
    }
    substrates.discard(None)
    a, b = (sorted(substrates) + [None, None])[:2]
    cond = row.get("conditions") or {}
    solvent = _text(cond.get("solvent"))
    if solvent:
        solvent = _SOLVENTS.get(
            solvent.lower(), solvent.upper() if len(solvent) <= 4 else solvent
        )
    metal = row.get("metal") or {}
    name = _text(metal.get("type"))
    temperature = _number(cond.get("temperature"))
    fields = {
        "substrate1": a,
        "substrate2": b,
        "product": _text((row.get("product") or {}).get("smiles")),
        "metal": " ".join(name.split()) if name else None,
        "metal_loading": _loading(metal.get("loading")),
        "solvent": solvent,
        "temperature": math.floor(temperature / 10.0) * 10
        if temperature is not None
        else None,
    }
    # Compatibility identifier for a frozen corpus, never a security check.
    group_id = hashlib.md5(_serialize(fields), usedforsecurity=False).hexdigest()
    context = {
        "substrate1_smiles": _canonical(a) or a,
        "substrate2_smiles": _canonical(b) or b,
        "n_substrates": len(substrates),
        "product": _canonical(fields["product"]) or fields["product"],
        "metal": fields["metal"],
        "metal_loading": fields["metal_loading"],
        "solvent": solvent,
        "temp_bin_10c": fields["temperature"],
    }
    return group_id, context


def _ee(row):
    outcome = row.get("outcome") or {}
    for value in (outcome.get("ee"), outcome.get("best_ee"), row.get("best_ee")):
        if value is not None:
            return _number(value)
    return None


def curate(records, assignment=None):
    """Return eligible comparisons and exclusion counts, without exporting raw records."""
    groups = defaultdict(list)
    for row in records:
        gid, context = _reaction(row)
        smiles = _canonical(_text((row.get("ligand") or {}).get("smiles")))
        groups[(gid, smiles)].append((row["id"], _ee(row), context))

    points = defaultdict(list)
    stats = Counter(raw_rows=len(records), raw_units=len(groups))
    for (gid, ligand), members in groups.items():
        measured = [(abs(ee), ctx) for _, ee, ctx in members if ee is not None]
        if len({ee for ee, _ in measured}) > 1:
            stats["conflicting_units"] += 1
            stats["conflicting_rows"] += len(members)
            continue
        if assignment is not None and gid not in assignment:
            stats["outside_assignment_rows"] += len(members)
            continue
        if not ligand or not measured or measured[0][1]["n_substrates"] > 2:
            stats["unusable_rows"] += len(members)
            continue
        ee, context = measured[0]
        if ee > 100:
            raise ValueError(
                "Absolute ee must be expressed in percentage points between 0 and 100"
            )
        ids = [member[0] for member in members]
        point_id = _uid("pt", [gid, ligand, ee, ids])
        points[gid].append((ee, ligand, point_id, context))
        stats["source_points"] += 1
        stats["collapsed_extra_rows"] += len(members) - 1

    pairs = []
    for gid, group in sorted(points.items()):
        old_split = assignment[gid] if assignment is not None else "train"
        if old_split not in {"train", "val", "test"}:
            raise ValueError("Invalid source group assignment")
        for (low, ref, ref_id, ctx), (high, cand, cand_id, other) in combinations(
            sorted(group), 2
        ):
            if high - low < 5:
                continue
            if ctx != other:
                raise ValueError(f"Inconsistent context for group {gid}")
            relation = [gid, ref, cand]
            pair_id = _uid("pair", [_VERSION, old_split, relation, ref_id, cand_id])
            pairs.append(
                {
                    "pair_uid": pair_id,
                    "group_id": gid,
                    "context": ctx,
                    "ref_point_uid": ref_id,
                    "cand_point_uid": cand_id,
                    "ref_ligand_smiles": ref,
                    "cand_ligand_smiles": cand,
                    "ee_ref": low,
                    "ee_cand": high,
                    "delta_ee": high - low,
                    "label": 1,
                }
            )
    return pairs, dict(stats)
