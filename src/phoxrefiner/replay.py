"""Historical evaluation. Measured outcomes enter only after selection."""

import hashlib
from collections import defaultdict

import numpy as np

from .chemistry import canonical
from .feedback import ARMS, choose, penalty_risk
from .io import index


def orientation(row, split):
    if split == "holdout":
        if row["heldout_side"] not in ("ref", "cand"):
            raise ValueError("Unknown heldout_side")
        return 1 if row["heldout_side"] == "cand" else -1
    if split != "pair":
        raise ValueError("Unknown evaluation split")
    ref, cand = [canonical(row[side + "_ligand_smiles"]) for side in ("ref", "cand")]
    a, b = sorted((ref, cand))
    bit = hashlib.sha256("|".join((row["group_id"], a, b)).encode()).digest()[0] & 1
    return 1 if cand == (a, b)[bit] else -1


def replay(pairs, f_preds, d_preds, split, pool_size=1668, *, features=None, model=None):
    rows = sorted(pairs, key=lambda r: r["pair_uid"])
    ids = index(rows, "pair_uid")

    def align(preds):
        lut = index(preds, "pair_uid")
        if ids.keys() != lut.keys():
            raise ValueError("Mismatched prediction IDs")
        for key, item in lut.items():
            for k in ("group_id", "ref_point_uid", "cand_point_uid"):
                if item[k] != ids[key][k]:
                    raise ValueError(f"Wrong prediction orientation or group for {key}")
        return np.array([lut[k]["logit"] for k in ids], float)

    if pool_size < 950:
        raise ValueError("Expected a source pool of at least 950 candidates")
    side = np.array([orientation(r, split) for r in rows])
    f, d = align(f_preds) * side, align(d_preds) * side
    smiles = [r[("cand" if s > 0 else "ref") + "_ligand_smiles"] for r, s in zip(rows, side)]
    k = round(len(rows) * 950 / pool_size)
    policies = {}
    penalty = None
    if model is not None or features is not None:
        if split != "pair" or model is None or features is None:
            raise ValueError("Penalty requires pair-completion features and the pair OOF model")
        by_uid = index(features, "pair_uid")
        if by_uid.keys() != ids.keys():
            raise ValueError("Mismatched Penalty predictions")
        penalty = penalty_risk([by_uid[key] for key in ids], f, d, model)
    for arm in ARMS if penalty is not None else ARMS[:3]:
        selected, weights, _ = choose(smiles, f, d, k, arm, penalty=penalty)
        policies[arm] = (selected, weights)

    delta = side * np.array([abs(r["ee_cand"]) - abs(r["ee_ref"]) for r in rows])

    def metrics(ix, w):
        return dict(
            n=len(ix),
            win_percent=float(100 * np.average(delta[ix] > 0, weights=w)),
            mean_delta_pp=float(np.average(delta[ix], weights=w)),
        )

    results = {}
    for arm, (ix, w) in policies.items():
        results[arm] = metrics(ix, w)
        if arm == "Penalty":
            continue
        anchors = defaultdict(list)
        for j, i in enumerate(ix):
            key = rows[i]["group_id"], rows[i][("ref" if side[i] > 0 else "cand") + "_point_uid"]
            anchors[key].append(j)
        fixed = np.zeros(len(ix))
        for members in anchors.values():
            if len(members) > 1:
                fixed[members] = w[members] / w[members].mean()
        valid = fixed > 0
        if any(valid):
            results[arm]["fixed_reference"] = metrics(np.array(ix)[valid], fixed[valid])
    return results
