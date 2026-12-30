"""Per-task counting and paired analyses for fixed-budget generation."""

from collections import Counter, defaultdict
from math import isclose

import numpy as np
from scipy.special import expit

from .chemistry import canonical
from .io import index


def evaluate(tasks, scores, expected=None):
    """Count distinct eligible ligands within tasks. Keep tasks with no hits."""
    cases = index([row["meta"] for row in tasks], "unit_uid")
    if not cases or any(m["split"] != "test" for m in cases.values()):
        raise ValueError("Expected nonempty generator test tasks")
    rows = index(scores, "candidate_uid")
    if expected is not None:
        source = index(expected, "candidate_uid")
        if source.keys() != rows.keys() or any(
            any(rows[uid].get(k) != v for k, v in r.items()) for uid, r in source.items()
        ):
            raise ValueError("Scores do not cover the same eligible structures and metadata")
    by_case = {
        uid: dict(case_uid=uid, group_id=m["group_id"], strict=0, H=0, both=0)
        for uid, m in cases.items()
    }
    seen, ligands = set(), set()
    for r in rows.values():
        uid = r["case_uid"]
        m = cases[uid]
        if (
            r["split"] != "test"
            or not r["strict"]
            or r.get("configuration")
            or r["group_id"] != m["group_id"]
            or r["unit_id"] != m["unit_id"]
            or r["reference_ligand_smiles"] != m["reference_ligand_smiles"]
        ):
            raise ValueError(f"Invalid primary evaluation row for {uid}")
        smi = canonical(r["candidate_ligand_smiles"])
        if (uid, smi) in seen or smi == canonical(m["reference_ligand_smiles"]):
            raise ValueError("Repeated or unchanged candidate in scored input")
        seen.add((uid, smi))
        for tag in ("f", "d"):
            z, p = r["z_" + tag], r["p_" + tag]
            if not np.isfinite(z) or not isclose(expit(z), p, abs_tol=1e-7):
                raise ValueError("Invalid score")
        hit = r["p_f"] > 0.5
        by_case[uid]["strict"] += 1
        by_case[uid]["H"] += int(hit)
        by_case[uid]["both"] += int(hit and r["p_d"] > 0.5)
        if hit:
            ligands.add(smi)
    partial = list(by_case.values())
    summary = {k: sum(r[k] for r in partial) for k in ("strict", "H", "both")}
    summary.update(
        tasks=len(cases),
        groups=len({m["group_id"] for m in cases.values()}),
        covered=sum(r["H"] > 0 for r in partial),
        distinct_preferred=len(ligands),
        mean_per_task=summary["H"] / len(cases),
    )
    return summary, partial


def exact_p(diffs):
    """Two-sided sign flips of integer group totals via their exact null distribution."""
    mass = {0: 1}
    for diff in diffs:
        if int(diff) != diff:
            raise ValueError("Sum integer differences over paired seeds before testing")
        if not diff:
            continue
        new = Counter()
        for k, n in mass.items():
            new[k + int(diff)] += n
            new[k - int(diff)] += n
        mass = new
    return sum(n for k, n in mass.items() if abs(k) >= abs(sum(diffs))) / sum(mass.values())


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return result.tolist()


def compare(left, right, *, seed=42, replicates=10000):
    """Use paired seeds as repeated measurements of the same test groups."""
    if not left or len(left) != len(right):
        raise ValueError("Provide one matched run per seed on both sides")
    runs = [index(rows, "case_uid") for rows in [*left, *right]]
    groups = {uid: r["group_id"] for uid, r in runs[0].items()}
    if not groups or any({uid: r["group_id"] for uid, r in run.items()} != groups for run in runs):
        raise ValueError("Different evaluation tasks or groups")
    counts = Counter(groups.values())
    names = sorted(counts)
    diffs = defaultdict(int)
    for a, b in zip(runs[: len(left)], runs[len(left) :]):
        for uid, g in groups.items():
            diffs[g] += b[uid]["H"] - a[uid]["H"]
    delta = np.array([diffs[g] for g in names])
    size = np.array([counts[g] for g in names])
    n = len(names)
    draws = np.random.default_rng(seed).multinomial(n, [1 / n] * n, replicates)
    samples = (draws @ delta) / (draws @ size) * len(groups) / len(left)
    return dict(
        delta=float(delta.sum() / len(left)),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        p=exact_p(delta.tolist()),
        groups=n,
        tasks=len(groups),
        seed_pairs=len(left),
    )
