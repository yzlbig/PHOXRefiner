"""Map release rows, reproduce both ranker protocols and reject data leakage."""

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import chain

from rdkit import Chem

PARTS = ("train", "val", "test")
SIDES = ("ref", "cand")
CONTEXT = (
    ("substrate1_smiles", "substrate1_smiles"),
    ("substrate2_smiles", "substrate2_smiles"),
    ("product_smiles", "product"),
    ("metal_precursor", "metal"),
    ("metal_loading", "metal_loading"),
    ("solvent", "solvent"),
    ("temperature_c", "temp_bin_10c"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=32768)
def canonical(smiles, stereo=True):
    mol = Chem.MolFromSmiles(smiles)
    require(mol is not None and mol.GetNumAtoms(), "Invalid ligand SMILES")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=stereo)


def ranker_row(row):
    """Preserve raw ligand SMILES, reaction grouping and product stereochemistry."""
    return {
        "pair_uid": row["pair_uid"],
        "group_id": row["group_id"],
        "context": {new: row["context"][old] for new, old in CONTEXT},
        "ref_point_uid": row["ref_point_uid"],
        "cand_point_uid": row["cand_point_uid"],
        "ref_ligand_smiles": row["ref_ligand_smiles"],
        "cand_ligand_smiles": row["cand_ligand_smiles"],
        "ee_ref": float(row["ee_ref"]),
        "ee_cand": float(row["ee_cand"]),
        "delta_ee": float(row["delta_ee"]),
        "label": row["label"],
    }


def release_pool(point_parts, pair_parts):
    """Only use direct observations, never add inferred or augmented comparisons."""
    points, groups = {}, {}
    for split in PARTS:
        for point in point_parts[split]:
            uid, gid = point["point_uid"], point["group_id"]
            require(uid not in points, f"Duplicate point {uid}")
            require(
                point["split"] == split and not point["is_augmented"],
                f"Wrong point split or augmentation: {uid}",
            )
            require(
                groups.setdefault(gid, split) == split,
                "Reaction group crosses upstream folders",
            )
            ee = float(point["ee_abs"])
            require(
                0 <= ee <= 100 and ee == abs(float(point["ee"])),
                f"Invalid point ee: {uid}",
            )
            require(
                point["y_high"] == int(ee >= 80), f"Incorrect threshold label: {uid}"
            )
            points[uid] = point

    pool = []
    for split in PARTS:
        for pair in pair_parts[split]:
            uid = pair["pair_uid"]
            require(
                not pair["is_augmented"] and pair["split"] == split,
                f"Wrong pair split or augmentation: {uid}",
            )
            for side in SIDES:
                point = points[pair[f"{side}_point_uid"]]
                require(
                    point["split"] == split
                    and point["group_id"] == pair["group_id"]
                    and point["context"] == pair["context"]
                    and point["ligand_smiles"] == pair[f"{side}_ligand_smiles"]
                    and point["provenance"] == pair["provenance"][side]
                    and float(point["ee_abs"])
                    == float(pair[f"ee_{side}_abs"])
                    == abs(float(pair[f"ee_{side}"])),
                    f"Pair/point mismatch: {uid}, {side}",
                )
            view = ranker_row(pair)
            for side in SIDES:
                view[f"ee_{side}"] = abs(view[f"ee_{side}"])
            pool.append(view)
    return pool, {"source_points": len(points)}


def check_pool(rows):
    """Reject reversed duplicates, conflicting endpoint IDs, mixed groups and bad labels."""
    pairs, relations, contexts, points = set(), set(), {}, {}
    for row in rows:
        uid, gid = row["pair_uid"], row["group_id"]
        require(uid and gid and uid not in pairs, f"Missing or duplicate ID: {uid}")
        pairs.add(uid)
        ctx = row["context"]
        require(
            all(k in ctx for k, _ in CONTEXT), f"Incomplete reaction context: {uid}"
        )
        require(contexts.setdefault(gid, ctx) == ctx, f"Mixed contexts in group {gid}")
        ends = []
        for side in SIDES:
            pid = row[f"{side}_point_uid"]
            smiles = row[f"{side}_ligand_smiles"]
            ee = row[f"ee_{side}"]
            require(pid and 0 <= ee <= 100, f"Invalid point: {uid}")
            signature = (gid, smiles, ee)
            require(
                points.setdefault(pid, signature) == signature,
                f"Inconsistent observation {pid}",
            )
            ends.append(canonical(smiles))
        relation = (gid, *sorted(ends))
        require(
            ends[0] != ends[1] and relation not in relations,
            f"Self, duplicate or reversed pair: {uid}",
        )
        relations.add(relation)
        gap = row["ee_cand"] - row["ee_ref"]
        require(
            row["label"] == 1
            and gap >= 5
            and math.isclose(gap, row["delta_ee"], abs_tol=1e-9),
            f"Bad ranking margin or label: {uid}",
        )
    require(pairs, "No eligible comparisons")
    return {"pairs": len(pairs), "points": len(points), "groups": len(contexts)}


def _ids(rows):
    return {row[f"{side}_point_uid"] for row in rows for side in SIDES}


def ranker_counts(parts):
    counts = {}
    for name, rows in parts.items():
        counts[name] = {
            "rows": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "points": len(_ids(rows)),
        }
        if rows and "heldout_key" in rows[0]:
            counts[name].update(
                novel_families=len({row["heldout_key"] for row in rows}),
                novel_wins=sum(row["heldout_side"] == "cand" for row in rows),
            )
    return counts


def _forest(gid, rows, seed):
    parent = {uid: uid for uid in _ids(rows)}

    def find(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    edges = sorted(rows, key=lambda row: row["pair_uid"])
    random.Random(f"{seed}:forest:{gid}").shuffle(edges)
    for edge in edges:
        left, right = find(edge["ref_point_uid"]), find(edge["cand_point_uid"])
        if left != right:
            parent[left] = right
            yield edge["pair_uid"]


def pair_completion(pool, seed=42):
    """Force a spanning forest into train so all held-out observations are known."""
    stats = check_pool(pool)
    grouped = defaultdict(list)
    for row in pool:
        grouped[row["group_id"]].append(row)
    mandatory = {
        uid for gid, rows in grouped.items() for uid in _forest(gid, rows, seed)
    }
    order = sorted(pool, key=lambda row: row["pair_uid"])
    remaining = [row for row in order if row["pair_uid"] not in mandatory]
    n = round(0.1 * len(order))
    require(
        n > 0 and 2 * n <= len(remaining),
        "Too few non-forest edges for two 10% partitions. Add more comparisons within groups.",
    )
    random.Random(f"{seed}:original_pair_split").shuffle(remaining)
    validation = {row["pair_uid"] for row in remaining[:n]}
    test = {row["pair_uid"] for row in remaining[n : 2 * n]}
    parts = {name: [] for name in PARTS}
    for row in order:
        uid = row["pair_uid"]
        name = "val" if uid in validation else "test" if uid in test else "train"
        parts[name].append(row)
    require(
        _ids(parts["val"] + parts["test"]) <= _ids(parts["train"]),
        "Unseen pair completion point",
    )
    stats.update(
        mandatory_training_forest_pairs=len(mandatory),
        seed=seed,
        parts=ranker_counts(parts),
    )
    return parts, stats


def family_holdout(pair_parts, seed=42):
    """Reserve connectivity families globally and require an observed training anchor."""
    pool = sorted(
        chain.from_iterable(pair_parts.values()), key=lambda row: row["pair_uid"]
    )
    check_pool(pool)
    keys = {
        row["pair_uid"]: tuple(
            canonical(row[f"{s}_ligand_smiles"], False) for s in SIDES
        )
        for row in pool
    }
    families = sorted(set(chain.from_iterable(keys.values())))
    n = len(families) // 10
    require(n > 0, "Family holdout requires at least ten connectivity families")
    random.Random(seed).shuffle(families)
    reserved = {
        key: "val" if i < n else "test" for i, key in enumerate(families[: 2 * n])
    }
    train = [
        row for row in pool if all(key not in reserved for key in keys[row["pair_uid"]])
    ]
    anchors = _ids(train)
    parts = {"train": train, "val": [], "test": []}
    dropped = Counter()
    for row in pool:
        endpoints = keys[row["pair_uid"]]
        novel = [i for i, key in enumerate(endpoints) if key in reserved]
        if not novel:
            continue
        if len(novel) > 1:
            dropped["both_endpoints_held_out"] += 1
            continue
        i = novel[0]
        if row[f"{SIDES[1 - i]}_point_uid"] not in anchors:
            dropped["anchor_not_observed_in_reaction"] += 1
            continue
        key = endpoints[i]
        parts[reserved[key]].append(dict(row, heldout_side=SIDES[i], heldout_key=key))
    require(
        all(parts.values()),
        "Family selection left an empty partition. Inspect coverage or choose another seed.",
    )
    return parts, {
        "seed": seed,
        "families": len(families),
        "reserved_per_holdout": n,
        "dropped": dict(dropped),
        "parts": ranker_counts(parts),
    }
