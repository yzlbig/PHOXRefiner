"""PHOX-specific structural gates. All processing runs on CPU."""

import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from ..io import records
from .edit import assemble, check_target_2oxazoline, complexity, desc, identity, phosphorus_isomers

PAPER_LIMITS = json.loads(Path(__file__).with_name("limits.json").read_text(encoding="utf8"))


@lru_cache(maxsize=32768)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    return identity(mol)


def fit_limits(tasks, field="target_fragment", quantile=0.95):
    """Use distinct training fragments. Keep attachment dummies in descriptor counts."""
    by_site = defaultdict(dict)
    for row in tasks:
        m = row["meta"]
        if m.get("split", "train") != "train":
            raise ValueError("Fit fragment limits on training tasks only")
        mol = Chem.MolFromSmiles(m[field])
        if mol is not None:
            by_site[m["unit_id"]].setdefault(identity(mol), mol)
    limits = {}
    for site, mols in by_site.items():
        values = [complexity(mol) for mol in mols.values()]
        limits[site] = {
            key: int(np.ceil(np.quantile([x[key] for x in values], quantile))) for key in values[0]
        }
    if not limits:
        raise ValueError("No training fragments")
    return limits


def review_states(meta, candidate):
    cuts = meta["reference_cuts"]
    if meta["unit_id"] not in ("R1", "R2") or len(cuts) != 1 or cuts[0]["core_element"] != "P":
        return {}
    mol, atoms, unknown, legacy = desc(meta["reference_ligand_smiles"])
    if unknown or legacy or len(atoms) != 1:
        return {}
    p = mol.GetAtomWithIdx(atoms[0])
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    if (
        p.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        or p.GetDegree() != 3
        or len({ranks[j.GetIdx()] for j in p.GetNeighbors()}) != 2
    ):
        return {}
    return phosphorus_isomers(candidate)


def load_tasks(path, pair_dir=None):
    tasks = {}
    lookup = {}
    if pair_dir:
        for split in ("train", "val", "test"):
            for row in records(Path(pair_dir) / f"{split}.jsonl"):
                key = row["pair_uid"]
                if key in lookup:
                    raise ValueError(f"Duplicate source pair {key}")
                lookup[key] = (row["group_id"], row["ref_ligand_smiles"], row["context"])
    for row in records(path):
        m = row["meta"]
        uid = m["unit_uid"]
        if uid in tasks:
            raise ValueError(f"Duplicate generator unit {uid}")
        if pair_dir and "source_pair_uid" in m:
            group, ref, context = lookup[m["source_pair_uid"]]
            if group != m["group_id"] or canonical(ref) != canonical(m["reference_ligand_smiles"]):
                raise ValueError(f"Mismatched source pair for {uid}")
        else:
            if "context" not in m:
                raise ValueError("Provide --pair to resolve the original task context")
            context = m["context"]
        tasks[uid] = dict(m, context=context)
    if not tasks:
        raise ValueError("Empty task file")
    return tasks


def screen(tasks, raw, *, split, draws=16, limits=PAPER_LIMITS, allow_extra=False, ablate=False):
    """Return eligible edits, separate phosphorus configurations, and rejection counts."""
    if draws < 1 or split not in {"train", "test"} or (split == "test" and (allow_extra or ablate)):
        raise ValueError("Invalid protocol. Extra samples and complexity ablation are train-only")
    if any(m.get("split", split) != split for m in tasks.values()):
        raise ValueError("Task split mismatch")
    stats = Counter()
    sampled, answers, seen = defaultdict(set), set(), set()
    strict, review = [], []
    verified = {}
    for row in raw:
        uid = row["meta"]["unit_uid"]
        m = tasks[uid]
        sid = row["sample_id"]
        if (
            type(sid) is not int
            or sid < 0
            or sid in sampled[uid]
            or (sid >= draws and not allow_extra)
        ):
            raise ValueError(f"Invalid or duplicate draw {uid}/{sid}")
        for field in (
            "unit_id",
            "group_id",
            "reference_ligand_smiles",
            "current_fragment",
            "reference_cuts",
            "unit_sites",
        ):
            if field in row["meta"] and row["meta"][field] != m[field]:
                raise ValueError(f"Sample does not match {field} of {uid}")
        sampled[uid].add(sid)
        answer = row["raw_output"]
        stats["draws"] += 1
        if (uid, answer) in answers:
            stats["repeated_answer"] += 1
            continue
        answers.add((uid, answer))
        site = m["unit_id"]
        prefix, sep, frag = answer.strip().partition(":")
        frag = frag.strip()
        if not sep or prefix.strip() not in ({site, "R1", "R2"} if site == "R1+R2" else {site}):
            stats["site"] += 1
            continue
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(frag)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            stats["invalid_fragment"] += 1
            continue
        ref = m["reference_ligand_smiles"]
        if uid not in verified:
            verified[uid] = assemble(m, m["current_fragment"])[0] == canonical(ref)
        if not verified[uid]:
            stats["roundtrip_failed"] += 1
            continue
        try:
            with rdBase.BlockLogs():
                candidate, err = assemble(m, frag)
        except RuntimeError as exc:
            if "bond already exists" not in str(exc):
                raise
            candidate, err = None, "duplicate_bond"
        if candidate is None:
            stats["assembly_" + err.split(":")[0]] += 1
            continue
        if candidate == canonical(ref) or (uid, candidate) in seen:
            stats["unchanged_or_duplicate"] += 1
            continue
        seen.add((uid, candidate))
        stats["assembled"] += 1
        if not check_target_2oxazoline(candidate)["pass"]:
            stats["ring"] += 1
            continue
        values = complexity(mol)
        passes = all(value <= limits[site][key] for key, value in values.items())
        if not passes and not ablate:
            stats["complexity"] += 1
            continue
        cid = hashlib.sha256((uid + "\n" + candidate).encode()).hexdigest()[:24]
        result = dict(
            case_uid=uid,
            group_id=m["group_id"],
            unit_id=site,
            split=split,
            fragment=frag,
            candidate_uid=cid,
            reference_ligand_smiles=ref,
            candidate_ligand_smiles=candidate,
            context=m["context"],
            complexity=values,
            passes_p95=passes,
            strict=passes,
            configuration="",
        )
        if any(
            label == "?"
            for _, label in Chem.FindMolChiralCenters(
                Chem.MolFromSmiles(candidate), includeUnassigned=True
            )
        ):
            stats["unassigned"] += 1
            if split == "test":
                for tag, smi in review_states(m, candidate).items():
                    review.append(
                        dict(
                            result,
                            strict=False,
                            configuration=tag,
                            family=cid,
                            candidate_uid=cid + "_" + tag,
                            candidate_ligand_smiles=smi,
                        )
                    )
            continue
        strict.append(result)
    expected = set(range(draws))
    for uid in tasks:
        if not expected.issubset(sampled[uid]) or max(sampled[uid]) + 1 != len(sampled[uid]):
            raise ValueError(f"Incomplete sampling for {uid}")
    stats.update(tasks=len(tasks), eligible=len(strict), review_families=len(review) // 2)
    return (
        strict,
        review,
        dict(
            stats,
            rdkit=rdBase.rdkitVersion,
            split=split,
            ablate_complexity=ablate,
            minimum_draws=draws,
        ),
    )
