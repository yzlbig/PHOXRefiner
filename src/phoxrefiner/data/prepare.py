"""Build release-compatible data files and verify their relationships before writing."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from rdkit import rdBase

from ..io import index, records, save
from .prompts import COMPACT_RULE
from .public import minimal_pool, minimal_task, validate_public_schema
from .raw import curate
from .splits import (
    PARTS,
    family_holdout,
    pair_completion,
    ranker_row,
    release_pool,
    require,
)

SOURCE_TASKS = {
    "train": "train_full_with_provenance.jsonl",
    "val": "val_full_with_provenance.jsonl",
    "test": "test_questions_with_provenance.jsonl",
}
PUBLIC_TASKS = {s: f"{s}_tasks.jsonl" for s in PARTS}
PUBLIC_HASHES = (
    "177d6fc68cf28fced1027615f6715bb198bc9eba1231c0dc4546d5b2bb01e7d1",
    "c16336b86acd29913d4c8c352213bca99ad2a44d13340ecc2a1a9e9530e59e8c",
    "913423a646b9d7fb156f2a0cc86851d7c47b8b7a5162c444028c22f7348328ac",
)

# Independently recorded SHA-256 values for the actual training/evaluation inputs.
# Tuple order is train, validation, test. These are file digests, never row IDs.
PAPER = {
    "pair": (
        "590c3275639795dc4e7587e7e5e06fa1a133150bfafffd78f78808050fdc6269",
        "77025beea01db7382a3588dd83b28cbac391c85f1af0f5c28a2b7b235ef60741",
        "17605449735b9b33e92cd514116f50117a1b10ab18a59ec82865a05794a15ed7",
    ),
    "holdout": (
        "b0d17262ee9a1e72fa7110bbb3ccdf1df6457122ff02c83b51956c34f48cb102",
        "f8dcdbf4194d11911f38eef38cd71fce0c6d50385e434babfe5615574216d236",
        "092dfb5fab532fd88849201175153e9707896443a0153981eefcc95a47548921",
    ),
    "generator": (
        "751ee98472b9d173e73a126287beac73e798209142ed37b547d683a4a20368eb",
        "f2a6ff6d6a2251b13221458c018a9a2a23959177f01173593fe64e03574808f9",
        "857dfe9da1e33ae91889565d3d95b03a9513345f11b2ef2eb9b873b044207771",
    ),
}


def _filename(kind, part):
    return f"{part}_compact.jsonl" if kind == "generator" else f"{part}.jsonl"


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _read_parts(directory, names):
    return {
        part: list(records(directory / filename)) for part, filename in names.items()
    }


def _prepared(directory, kind):
    return _read_parts(directory, {s: _filename(kind, s) for s in PARTS})


def _digest_inputs(directory, filenames):
    return {name: _sha((directory / name).read_bytes()) for name in filenames}


def pair_from_release(source, seed=42):
    def upstream(kind):
        return _read_parts(source / "upstream", {s: f"{kind}_{s}.jsonl" for s in PARTS})

    pool, provenance = release_pool(upstream("point"), upstream("pair"))
    parts, stats = pair_completion(pool, seed)
    names = [f"{k}_{s}.jsonl" for k in ("point", "pair") for s in PARTS]
    stats.update(provenance, input_sha256=_digest_inputs(source / "upstream", names))
    return parts, stats


def pair_from_raw(raw_path, old_assignment=None, seed=42):
    raw = raw_path.read_bytes()
    require(
        isinstance(rows := json.loads(raw), list),
        "Expected a JSON array of experimental records",
    )
    hashes = {"raw": _sha(raw)}
    assignment = None
    if old_assignment:
        data = old_assignment.read_bytes()
        assignment = json.loads(data)
        hashes["assignment"] = _sha(data)
    pairs, stats = curate(rows, assignment)
    partitions, report = pair_completion([ranker_row(row) for row in pairs], seed)
    report.update(stats, input_sha256=hashes)
    return partitions, report


def validate_tasks(parts, pair=None, public=False):
    """Validate experiment partitions and retain distinct tasks with repeated prompts."""
    source = (
        index([row for rows in pair.values() for row in rows], "pair_uid")
        if pair
        else None
    )
    references = set()
    if public:
        require(pair is not None, "Missing public comparison pool")
        validate_public_schema(pair, parts)
        references = {(r["group_id"], r["ref_ligand_smiles"]) for r in source.values()}
    seen_units, groups, prompts, stats = set(), {}, {}, {}
    for split in PARTS:
        rows = parts[split]
        require(rows, f"No tasks in {split}")
        counts = Counter()
        for row in rows:
            turns, meta = row["conversations"], row["meta"]
            uid, gid = meta["unit_uid"], meta["group_id"]
            require(
                gid and uid and uid not in seen_units,
                f"Missing group or duplicate unit {uid}",
            )
            seen_units.add(uid)
            require(meta["split"] == split, f"Task split mismatch: {uid}")
            require(
                groups.setdefault(gid, split) == split,
                "Generator reaction group overlap",
            )
            roles = ["system", "human"] + ([] if split == "test" else ["gpt"])
            require([t["from"] for t in turns] == roles, f"Unexpected roles: {uid}")
            require(
                all(isinstance(t["value"], str) and t["value"].strip() for t in turns),
                f"Empty task {uid}",
            )
            prompt = (turns[0]["value"], turns[1]["value"])
            require(
                prompt[0].endswith("\n" + COMPACT_RULE)
                and prompt[0].count(COMPACT_RULE) == 1,
                f"Unexpected compact instruction: {uid}",
            )
            require(
                prompts.setdefault(prompt, split) == split, "Generator prompt overlap"
            )
            unit = meta["unit_id"]
            require(unit in {"R1", "R2", "R3", "R1+R2"}, f"Unsupported site {uid}")
            require(
                meta["unit_sites"] == unit.split("+")
                and meta["masked_site"] == meta["unit_sites"][0],
                f"Invalid site labels: {uid}",
            )
            require(
                meta["current_fragment"]
                and [c["site"] for c in meta["reference_cuts"]] == meta["unit_sites"],
                f"Invalid reference cuts: {uid}",
            )
            if split != "test":
                # The original joint-edit targets use the first masked site as their prefix.
                expected = meta["masked_site"] + ": " + meta["target_fragment"]
                require(turns[2]["value"] == expected, f"Wrong fragment target: {uid}")
            if public:
                require(
                    (gid, meta["reference_ligand_smiles"]) in references,
                    f"Reference not present in the comparison pool: {uid}",
                )
            elif source is not None:
                src = source[meta["source_pair_uid"]]
                require(
                    src["group_id"] == gid
                    and meta["reference_ligand_smiles"] == src["ref_ligand_smiles"]
                    and meta["source_candidate_ligand_smiles"]
                    == src["cand_ligand_smiles"],
                    f"Generator source pair mismatch: {uid}",
                )
            counts[unit] += 1
        stats[split] = {
            "rows": len(rows),
            "groups": sum(s == split for s in groups.values()),
            "prompts": sum(s == split for s in prompts.values()),
            "sites": dict(counts),
        }
    return {"parts": stats}


def generator_from_release(source, pair=None):
    directory = source / "training"
    parts = _read_parts(directory, SOURCE_TASKS)
    for rows in parts.values():
        for row in rows:
            row["conversations"][0]["value"] += "\n" + COMPACT_RULE
    stats = validate_tasks(parts, pair)
    stats["input_sha256"] = _digest_inputs(directory, SOURCE_TASKS.values())
    return parts, stats


def _paper_check(kind, hashes, public=False):
    targets = PUBLIC_HASHES if public and kind == "generator" else PAPER[kind]
    for split, expected in zip(PARTS, targets):
        name = _filename(kind, split)
        require(
            hashes[name] == expected,
            f"{kind}/{name} differs from the journal input. Check release, RDKit version, seed and file encoding.",
        )


def _rebuild_public(pool, tasks, seed):
    pair, stats = pair_completion(pool, seed)
    return {
        "pair": (pair, stats),
        "holdout": family_holdout(pair, seed),
        "generator": (tasks, validate_tasks(tasks, pair, public=True)),
    }


def build_inputs(source, seed=42, public=False):
    if public:
        pool = list(records(source / "comparisons.jsonl"))
        tasks = _read_parts(source, PUBLIC_TASKS)
        return _rebuild_public(pool, tasks, seed)
    pair, stats = pair_from_release(source, seed)
    return {
        "pair": (pair, stats),
        "holdout": family_holdout(pair, seed),
        "generator": generator_from_release(source, pair),
    }


def export(outputs, out, paper=False, dry_run=False, public=False):
    """Validate every table before creating any output directory. Never overwrite runs."""
    out = Path(out)
    nested = len(outputs) > 1
    blobs, report = {}, {}
    for kind, (parts, stats) in outputs.items():
        folder = out / kind if nested else out
        if not dry_run and folder.exists():
            raise FileExistsError(f"Choose a fresh output path: {folder}")
        hashes = {}
        for split in PARTS:
            name = _filename(kind, split)
            blob = "".join(
                json.dumps(r, ensure_ascii=kind == "holdout", allow_nan=False) + "\n"
                for r in parts[split]
            ).encode("utf-8")
            hashes[name] = _sha(blob)
            blobs[folder / name] = blob
        if paper:
            _paper_check(kind, hashes, public)
        report[kind] = dict(stats, sha256=hashes, rdkit=rdBase.rdkitVersion)
    if not dry_run:
        for kind in outputs:
            folder = out / kind if nested else out
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "manifest.json", report[kind])
        for filename, blob in blobs.items():
            with filename.open("xb") as stream:
                stream.write(blob)
    return report


def export_public(source, out, dry_run=False):
    """Create four files only after both source and filtered inputs match the paper."""
    out = Path(out)
    if not dry_run and out.exists():
        raise FileExistsError(f"Choose a fresh output path: {out}")
    original = build_inputs(source)
    private = export(original, out, paper=True, dry_run=True)
    pool = minimal_pool(original["pair"][0])
    contexts = {r["group_id"]: r["context"] for r in pool}
    tasks = {
        name: [
            minimal_task(row, name, contexts[row["meta"]["group_id"]]) for row in rows
        ]
        for name, rows in original["generator"][0].items()
    }
    rebuilt = _rebuild_public(pool, tasks, 42)
    filtered = export(rebuilt, out, paper=True, dry_run=True, public=True)
    for kind in original:
        require(
            private[kind]["parts"] == filtered[kind]["parts"], f"Changed {kind} counts"
        )
    files = {"comparisons.jsonl": pool, **{PUBLIC_TASKS[s]: tasks[s] for s in PARTS}}
    if not dry_run:
        out.mkdir(parents=True, exist_ok=False)
        for name, rows in files.items():
            save(out / name, rows, lines=True)
    return {
        "files": {name: len(rows) for name, rows in files.items()},
        "verified": filtered,
    }


def audit(root, seed=42, paper=False, public=False):
    """Recreate the split assignments, then compare structures and original file hashes."""
    loaded = {kind: _prepared(root / kind, kind) for kind in PAPER}
    pair, pair_stats = pair_completion(
        [r for rows in loaded["pair"].values() for r in rows], seed
    )
    require(
        pair == loaded["pair"],
        "Pair partition/order does not match the seeded forest protocol",
    )
    holdout, holdout_stats = family_holdout(pair, seed)
    require(
        holdout == loaded["holdout"],
        "Family partition/order does not match the seeded holdout protocol",
    )
    report = {
        "pair": pair_stats,
        "holdout": holdout_stats,
        "generator": validate_tasks(loaded["generator"], pair, public=public),
    }
    for kind in loaded:
        hashes = _digest_inputs(
            root / kind, [_filename(kind, split) for split in PARTS]
        )
        manifest = root / kind / "manifest.json"
        if manifest.exists():
            require(
                hashes == json.loads(manifest.read_text(encoding="utf-8"))["sha256"],
                f"Changed files in {kind}",
            )
        if paper:
            _paper_check(kind, hashes, public)
        report[kind]["sha256"] = hashes
    return report
