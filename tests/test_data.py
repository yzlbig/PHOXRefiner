"""Tiny artificial records for the split, lineage and leakage checks. No paper data."""

import copy
import json
from itertools import chain

import pytest

from phoxrefiner.data.__main__ import main
from phoxrefiner.data.prepare import (
    SOURCE_TASKS,
    audit,
    build_inputs,
    export,
    pair_from_raw,
    validate_tasks,
)
from phoxrefiner.data.raw import curate
from phoxrefiner.data.splits import (
    PARTS,
    SIDES,
    canonical,
    check_pool,
    family_holdout,
    pair_completion,
    ranker_row,
)
from phoxrefiner.io import save


def artificial(group, i):
    """Simple carbon chains exercise file handling and grouping, not edit chemistry."""
    return {
        "id": 100 * group + i,
        "substrates": [{"smiles": "C"}, {"smiles": "N"}],
        "product": {"smiles": "F[C@H](Cl)Br"},
        "ligand": {"smiles": "C" * i},
        "metal": {"type": "M", "loading": " 2.0 / 3 "},
        "conditions": {"solvent": "dichloromethane", "temperature": -1 + 10 * group},
        "outcome": {"ee": -6 * i},
    }


def pool():
    rows, _ = curate([artificial(0, i) for i in range(1, 13)])
    return [ranker_row(row) for row in rows]


def release(root):
    for idx, name in enumerate(PARTS):
        rows, _ = curate([artificial(idx, i) for i in range(1, 13)])
        points = {}
        for row in rows:
            row.update(is_augmented=False, split=name, provenance={})
            for s in SIDES:
                pid, ee = row[f"{s}_point_uid"], row[f"ee_{s}"]
                row["provenance"][s] = {"id": pid}
                row[f"ee_{s}_abs"] = ee
                points[pid] = {
                    "point_uid": pid,
                    "group_id": row["group_id"],
                    "context": row["context"],
                    "ligand_smiles": row[f"{s}_ligand_smiles"],
                    "ee": ee,
                    "ee_abs": ee,
                    "is_augmented": False,
                    "split": name,
                    "provenance": row["provenance"][s],
                    "y_high": 0,
                }
        save(root / "upstream" / f"point_{name}.jsonl", points.values(), lines=True)
        save(root / "upstream" / f"pair_{name}.jsonl", rows, lines=True)
        src = rows[0]
        meta = {
            "unit_uid": f"task_{name}",
            "group_id": src["group_id"],
            "split": name,
            "unit_id": "R1+R2",
            "masked_site": "R1",
            "unit_sites": ["R1", "R2"],
            "source_pair_uid": src["pair_uid"],
            "current_fragment": "[*:1]C[*:2]",
            "reference_cuts": [
                {
                    "site": f"R{s}",
                    "core_idx": 0,
                    "fragment_idx": s,
                    "bond_type": "SINGLE",
                    "core_element": "P",
                    "fragment_element": "C",
                    "extra": "sensitive",
                }
                for s in (1, 2)
            ],
            "reference_ligand_smiles": src["ref_ligand_smiles"],
            "source_candidate_ligand_smiles": src["cand_ligand_smiles"],
            "target_fragment": "[*:1]CC[*:2]",
        }
        turns = [
            {"from": "system", "value": "edit"},
            {"from": "human", "value": f"task {idx}"},
        ]
        if name != "test":
            turns.append({"from": "gpt", "value": "R1: [*:1]CC[*:2]"})
        save(
            root / "training" / SOURCE_TASKS[name],
            [{"meta": meta, "conversations": turns}],
            lines=True,
        )


def test_collapse_conflicts_and_gap():
    raw = [artificial(0, i) for i in (1, 2, 3, 4, 5)]
    for i, ee in ((1, 6), (2, 24), (6, None), (7, 10)):
        row = artificial(0, i)
        row["outcome"]["ee"] = ee
        raw.append(row)
    rows, stats = curate(raw)
    assert stats["collapsed_extra_rows"] == 1
    assert stats["conflicting_rows"] == 2
    assert stats["unusable_rows"] == 1
    assert stats["source_points"] == 5
    assert len(rows) == 9  # 6 vs 10 is below 5 pp
    assert rows[0]["context"]["metal_loading"] == "2/3"
    assert rows[0]["context"]["temp_bin_10c"] == -10
    assert rows[0]["context"]["solvent"] == "DCM"
    assert "@" in rows[0]["context"]["product"]
    assert all(row["delta_ee"] >= 5 and row["ee_ref"] >= 0 for row in rows)


def test_pair_forest_and_family_holdout():
    rows = pool()
    pair, stats = pair_completion(rows)
    assert stats["mandatory_training_forest_pairs"] == 11
    assert pair_completion(list(reversed(rows)))[0] == pair
    assert [len(pair[s]) for s in PARTS] == [52, 7, 7]
    holdout, stats = family_holdout(pair)
    assert stats["families"] == 12
    assert stats["dropped"]["both_endpoints_held_out"] == 1
    assert [len(holdout[s]) for s in PARTS] == [45, 10, 10]
    train = {row[f"{s}_point_uid"] for row in holdout["train"] for s in SIDES}
    for row in holdout["val"] + holdout["test"]:
        for s in SIDES:
            assert (row[f"{s}_point_uid"] not in train) == (s == row["heldout_side"])
    a, b = "F[C@H](Cl)Br", "F[C@@H](Cl)Br"
    assert canonical(a) != canonical(b) and canonical(a, False) == canonical(b, False)


def test_pair_errors():
    rows = pool()
    reverse = copy.deepcopy(rows[0])
    reverse["pair_uid"] = "new"
    for key in ("point_uid", "ligand_smiles"):
        a, b = f"ref_{key}", f"cand_{key}"
        reverse[a], reverse[b] = reverse[b], reverse[a]
    reverse["ee_ref"], reverse["ee_cand"] = reverse["ee_cand"], reverse["ee_ref"]
    with pytest.raises(ValueError, match="reversed pair"):
        check_pool(rows + [reverse])
    with pytest.raises(ValueError, match="forest"):
        pair_completion(rows[:11])
    with pytest.raises(ValueError, match="label"):
        check_pool([dict(rows[0], label=0)])


def test_cli_in_memory_export_audit_and_overwrite(tmp_path):
    source, out = tmp_path / "private", tmp_path / "data"
    release(source)
    args = ["prepare", "--source", str(source), "--out", str(out)]
    main([*args, "--dry-run"])
    assert not out.exists()
    main(args)
    assert audit(out)["generator"]["parts"]["test"]["rows"] == 1
    with pytest.raises(FileExistsError):
        export(build_inputs(source), out)
    with pytest.raises(ValueError, match="differs from the journal input"):
        export(build_inputs(source), tmp_path / "reject", paper=True)
    assert not (tmp_path / "reject").exists()
    with (out / "pair" / "train.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Changed files"):
        audit(out)


def test_raw_cli(tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text(
        json.dumps([artificial(0, i) for i in range(1, 13)]), encoding="utf-8"
    )
    assert pair_from_raw(raw)[0] == pair_completion(pool())[0]


def test_reject_prompt_leakage_and_wrong_splits(tmp_path):
    release(tmp_path)
    sets = build_inputs(tmp_path)
    tasks = sets["generator"][0]
    test = tasks["test"][0]
    test["conversations"].append({"from": "gpt", "value": "hidden answer"})
    with pytest.raises(ValueError, match="roles"):
        validate_tasks(tasks)
    test["conversations"] = copy.deepcopy(tasks["train"][0]["conversations"][:2])
    with pytest.raises(ValueError, match="prompt overlap"):
        validate_tasks(tasks)
    test["meta"]["group_id"] = tasks["train"][0]["meta"]["group_id"]
    with pytest.raises(ValueError, match="group overlap"):
        validate_tasks(tasks)
    assert len(list(chain.from_iterable(sets["pair"][0].values()))) == 198


def test_public_export_roundtrip(tmp_path, monkeypatch):
    from phoxrefiner.data import prepare
    from phoxrefiner.data.public import minimal_task

    src, bundle, dest = tmp_path / "src", tmp_path / "bundle", tmp_path / "out"
    release(src)
    with pytest.raises(ValueError, match="differs from the journal input"):
        prepare.export_public(src, bundle)
    assert not bundle.exists()

    # Pin separate reference digests for this tiny fixture only.
    original = build_inputs(src)
    hashes = export(original, dest, dry_run=True)
    expected = {k: tuple(v["sha256"].values()) for k, v in hashes.items()}
    monkeypatch.setattr(prepare, "PAPER", expected)
    contexts = {r["group_id"]: r["context"] for r in original["pair"][0]["train"]}
    filtered = {
        part: [minimal_task(r, part, contexts[r["meta"]["group_id"]]) for r in rows]
        for part, rows in original["generator"][0].items()
    }
    digests = export({"generator": (filtered, {})}, dest, dry_run=True)
    monkeypatch.setattr(
        prepare, "PUBLIC_HASHES", tuple(digests["generator"]["sha256"].values())
    )

    main(["export", "--source", str(src), "--out", str(bundle), "--dry-run"])
    assert not bundle.exists()
    main(["export", "--source", str(src), "--out", str(bundle)])
    assert len(list(bundle.iterdir())) == 4
    main(
        ["prepare", "--source", str(bundle), "--out", str(dest), "--paper", "--public"]
    )
    report = audit(dest, public=True, paper=True)
    assert report["pair"]["sha256"] == hashes["pair"]["sha256"]
    assert report["generator"]["parts"] == hashes["generator"]["parts"]
    task = json.loads((bundle / "test_tasks.jsonl").read_text(encoding="utf-8"))
    meta = task["meta"]
    assert len(task["conversations"]) == 2 and "target_fragment" not in meta
    assert (
        "context" in meta
        and "source_pair_uid" not in meta
        and "extra" not in meta["reference_cuts"][0]
    )
    assert all(
        "provenance" not in f.read_text(encoding="utf-8") for f in bundle.iterdir()
    )
