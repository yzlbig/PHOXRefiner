"""Use only observed training edges in the auxiliary objective. No eval files needed."""

import hashlib
import json
import random
from collections import defaultdict

from .context import build_context_text, context_sample


def build_groups(rows, threshold=80):
    points = defaultdict(dict)
    allow = defaultdict(set)
    ctx = {}
    for r in rows:
        g = r["group_id"]
        if ctx.setdefault(g, r["context"]) != r["context"]:
            raise ValueError("group context mismatch")
        for s in ("cand", "ref"):
            uid = r[s + "_point_uid"]
            item = (r[s + "_ligand_smiles"], r["ee_" + s])
            if points[g].setdefault(uid, item) != item:
                raise ValueError("inconsistent training point")
        if not r["ee_cand"] > r["ee_ref"]:
            raise ValueError("expected a directed training pair")
        allow[g].add((r["cand_point_uid"], r["ref_point_uid"]))
    out = []
    for g, pts in sorted(points.items()):
        pos = sorted(k for k, v in pts.items() if v[1] >= threshold) or [
            min(pts, key=lambda k: (-pts[k][1], k))
        ]
        neg = sorted(set(pts) - set(pos))
        if not neg:
            continue
        out.append(
            {
                "group_id": g,
                "condition": ctx[g],
                "positive": pos,
                "negative": neg,
                "smiles": {k: v[0] for k, v in pts.items()},
                "edges": allow[g],
            }
        )
    return out, {
        "systems": len(points),
        "eligible_systems": len(out),
        "policy": "observed_training_edges_only",
    }


def draw_masked(groups, rng):
    group = rng.choice(groups)
    pos = rng.sample(group["positive"], min(4, len(group["positive"])))
    neg = rng.sample(group["negative"], min(4, len(group["negative"])))
    mask = [[(p, n) in group["edges"] for n in neg] for p in pos]
    return group, pos, neg, mask


def prepare(rows):
    groups, stats = build_groups(rows)
    if not groups:
        raise ValueError("No group with both positive and negative ligands")
    contexts = {g["group_id"]: build_context_text(context_sample(g["condition"])) for g in groups}
    allowed = sum(
        (p, n) in g["edges"] for g in groups for p in g["positive"] for n in g["negative"]
    )
    if not allowed:
        raise ValueError("No observed auxiliary training edges")
    return groups, contexts, dict(stats, unique_allowed_edges=allowed)


class Sampler:
    def __init__(self, prepared, seed, epoch):
        self.groups, self.ctx, self.metadata = prepared
        self.seed, self.epoch = seed, epoch
        self.draws = 0
        self.audit = hashlib.sha256()
        self.stat = {
            "valid_pairs": 0,
            "blocked_pairs": 0,
            "valid_pos": 0,
            "multi_neg_pos": 0,
            "empty": 0,
        }

    def draw(self, size):
        assert 0 < size <= 64
        items = []
        # One draw per rank per four training rows. Split a short tail across ranks.
        weights = [2, 2] * (size // 4) + [[], [1], [1, 1], [2, 1]][size % 4]
        for weight in weights:
            step, rank = divmod(self.draws, 2)
            rng = random.Random(f"{self.seed}:{self.epoch}:{step}:{rank}:contrast")
            g, p, n, m = draw_masked(self.groups, rng)
            gid = g["group_id"]
            self.audit.update(json.dumps([gid, p, n, m]).encode())
            valid = [sum(row) for row in m]
            self.stat["valid_pairs"] += sum(valid)
            self.stat["blocked_pairs"] += len(p) * len(n) - sum(valid)
            self.stat["valid_pos"] += sum(v > 0 for v in valid)
            self.stat["multi_neg_pos"] += sum(v > 1 for v in valid)
            self.stat["empty"] += int(not any(valid))
            self.draws += 1
            items.append((self.ctx[gid], [g["smiles"][u] for u in p + n], len(p), m, weight))
        assert sum(d[4] for d in items) == size
        return items
