"""Auditing split boundaries and reducing saved predictions without PyTorch."""

import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def write_rows(path, rows, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if replace else "x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
        stream.write("\n")


def digest(rows):
    """Check parsed content and row order independently of whitespace."""
    h = sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
    return h.hexdigest()


def partition(train, fold):
    """Training-only three-fold cross fitting. Validation is unchanged."""
    if fold not in (1, 2, 3):
        raise ValueError("Use --fold 1, 2 or 3")
    shuffled = sorted(train, key=lambda row: row["pair_uid"])
    random.Random(42).shuffle(shuffled)
    slots = [shuffled[i::3] for i in range(3)]
    return [r for i, slot in enumerate(slots, 1) if i != fold for r in slot], slots[fold - 1]


@lru_cache(maxsize=65536)
def canonical(smi, stereo=True):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smi)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid ligand in ranking data")
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


def audit(*splits):
    """Use group + unordered endpoint IDs and group + unordered structures."""
    seen = set()
    points = {}
    contexts = {}
    train_families = set()
    train_points = set()
    held_families = set()
    use_holdout = any("heldout_key" in row for part in splits[1:] for row in part)
    for index, rows in enumerate(splits):
        if not rows:
            raise ValueError("Empty ranking partition")
        new_families = set()
        for row in rows:
            uid = row["pair_uid"]
            group = row["group_id"]
            if index == 0 and "heldout_key" in row:
                raise ValueError(f"Held-out comparison in training at {uid}")
            if (
                index
                and use_holdout
                and ("heldout_key" not in row or row.get("heldout_side") not in ("ref", "cand"))
            ):
                raise ValueError(f"Missing holdout metadata at {uid}")
            if contexts.setdefault(group, row["context"]) != row["context"]:
                raise ValueError(f"Mismatched reaction context at {uid}")
            ref, cand, delta = (float(row[key]) for key in ("ee_ref", "ee_cand", "delta_ee"))
            if not (
                row["label"] == 1
                and 0 <= ref < cand <= 100
                and delta >= 5
                and abs(cand - ref - delta) < 1e-6
            ):
                raise ValueError(f"Expected the higher measured |ee| as candidate at {uid}")
            ids = []
            smiles = []
            for side in ("ref", "cand"):
                key = row[side + "_point_uid"]
                smi = row[side + "_ligand_smiles"]
                value = (group, smi, row["ee_" + side])
                if points.setdefault(key, value) != value:
                    raise ValueError(f"Inconsistent point identifier at {uid}")
                ids.append(key)
                smiles.append(canonical(smi))
                if index == 0 and use_holdout:
                    train_families.add(canonical(smi, False))
                elif "heldout_key" in row:
                    family = canonical(smi, False)
                    if row["heldout_side"] == side:
                        if family != row["heldout_key"] or family in train_families | held_families:
                            raise ValueError(f"Held-out family crossed a split at {uid}")
                        new_families.add(family)
                    elif family not in train_families or key not in train_points:
                        raise ValueError(f"Unknown comparator at {uid}")
            keys = {
                ("pair", uid),
                ("ids", group, *sorted(ids)),
                ("structures", group, *sorted(smiles)),
            }
            if seen.intersection(keys) or ids[0] == ids[1] or smiles[0] == smiles[1]:
                raise ValueError(f"Duplicate, reversed, or self pair at {uid}")
            seen.update(keys)
        if index == 0:
            train_points = set(points)
        held_families.update(new_families)


def metrics(rows):
    """Accuracy is strict. Labels are oriented with candidate winning."""
    n = len(rows)
    if not n or len({r["pair_uid"] for r in rows}) != n:
        raise ValueError("Expected distinct, nonempty prediction rows")
    groups = defaultdict(list)
    families = defaultdict(list)
    losses = []
    decisions = []
    use_logits = "logit" in rows[0]
    for r in rows:
        if use_logits != ("logit" in r):
            raise ValueError("Do not mix logits and probability-only outputs")
        if use_logits:
            z = float(r["logit"])
            if not math.isfinite(z):
                raise ValueError("Non-finite ranking prediction")
            losses.append(max(-z, 0) + math.log1p(math.exp(-abs(z))))
            direction = z
        else:
            p = float(r["preference"])
            if not 0 <= p <= 1:
                raise ValueError("Preference must be a probability")
            losses.append(-math.log(max(p, 1e-15)))
            direction = p - 0.5
        decisions.append(direction)
        groups[r["group_id"]].append(direction > 0)
        if "heldout_key" in r:
            families[r["heldout_key"]].append(direction > 0)

    def macro(d):
        return sum(sum(v) / len(v) for v in d.values()) / len(d)

    output = {
        "pairs": n,
        "reaction_groups": len(groups),
        "ties": sum(v == 0 for v in decisions),
        "pair_strict_accuracy": sum(v > 0 for v in decisions) / n,
        "group_mean_strict_accuracy": macro(groups),
        "bce": sum(losses) / n,
    }
    if families:
        output.update(ligand_macro=macro(families), heldout_families=len(families))
    return output
