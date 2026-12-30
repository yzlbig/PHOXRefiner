from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from phoxrefiner.chemistry import fit_limits, load_tasks, screen
from phoxrefiner.demo import mock, run, samples, task
from phoxrefiner.evaluation import compare, evaluate, exact_p, holm
from phoxrefiner.feedback import FEATURES, fit_penalty, merge_pool, percentiles, select
from phoxrefiner.io import save
from phoxrefiner.replay import orientation, replay
from phoxrefiner.workflow import parser, plan


def example(split="train"):
    item = task(split)
    answers = ["R3: CC[*:3]", "R3: CCC[*:3]", "R3: CC(C)[*:3]"]
    return {item["meta"]["unit_uid"]: item["meta"]}, samples(item, answers)


def test_demo(tmp_path):
    expected = run(tmp_path)
    assert expected["strict"] == 3 and expected["H"] == 2
    assert expected["review_families"] == 1
    assert expected["tasks"] == 3 and expected["covered"] == 1
    assert expected["Baseline"] == [1, 1]
    assert sum(expected["Risk-Ensemble"]) == pytest.approx(2)
    with pytest.raises(FileExistsError):
        run(tmp_path)


def test_thresholds():
    edit = task("train")
    edit["meta"]["target_fragment"] = "CC[*:3]"
    assert fit_limits([edit])["R3"]["heavy"] == 2
    assert fit_limits([edit], "current_fragment")["R3"]["heavy"] == 1
    with pytest.raises(ValueError, match="training"):
        fit_limits([task("test")])


def test_public_context_and_original_lookup(tmp_path):
    row = task("test")
    m = row["meta"]
    source = dict(
        group_id=m["group_id"],
        ref_ligand_smiles=m["reference_ligand_smiles"],
        pair_uid="example-pair",
        context=m["context"],
    )
    for name in ["train", "val", "test"]:
        save(tmp_path / (name + ".jsonl"), [source] if name == "train" else [], lines=True)
    save(tmp_path / "public", [row], lines=True)
    del m["context"]
    m["source_pair_uid"] = source["pair_uid"]
    save(tmp_path / "original", [row], lines=True)
    contexts = [
        load_tasks(tmp_path / k, tmp_path)[m["unit_uid"]]["context"] for k in ("public", "original")
    ]
    assert contexts[0] == contexts[1] == source["context"]


def test_budget_and_ablation():
    tasks, raw = example("test")
    with pytest.raises(ValueError, match="Incomplete"):
        screen(tasks, raw[:2], split="test", draws=3)
    with pytest.raises(ValueError, match="duplicate"):
        screen(tasks, raw + [raw[0]], split="test", draws=3)
    with pytest.raises(ValueError, match="train-only"):
        screen(tasks, raw, split="test", draws=3, ablate=True)
    with pytest.raises(ValueError, match="split"):
        screen(tasks, raw, split="train", draws=3)
    tasks, raw = example()
    assert screen(tasks, raw, split="train", draws=2, allow_extra=True)[2]["draws"] == 3
    raw[0]["raw_output"] = "R3: CCCCCCCCC[*:3]"
    assert len(screen(tasks, raw, split="train", draws=3)[0]) == 2
    assert len(screen(tasks, raw, split="train", draws=3, ablate=True)[0]) == 3


def test_stereo_and_attachment_gates():
    item = task("test", 0, "R1")
    tasks = {item["meta"]["unit_uid"]: item["meta"]}
    raw = samples(item, ["R1: C[*:1]", "R1: C[*:2]", "R1: C.C[*:1]"])
    strict, review, stats = screen(tasks, raw, split="test", draws=3)
    assert strict == [] and stats["review_families"] == 1
    assert {r["configuration"] for r in review} == {"R", "S"}
    with pytest.raises(ValueError):
        evaluate([item], list(mock(review)))


def test_feedback_separation():
    tasks, raw = example()
    rows = list(mock(screen(tasks, raw, split="train", draws=3)[0]))
    pool = merge_pool(tasks, rows)
    assert merge_pool(tasks, list(reversed(rows)), pool) == pool
    picks = [select(pool, name, 2) for name in ("Baseline", "Risk", "Risk-Ensemble")]
    assert len({tuple(r["candidate_uid"] for r in arm) for arm in picks}) == 1
    assert all(sum(r["weight"] for r in arm) == pytest.approx(2) for arm in picks)
    assert np.allclose(percentiles([1.0, 2.0, 2.0]), [0, 0.75, 0.75])
    with pytest.raises(ValueError):
        merge_pool(tasks, [dict(rows[0], split="test")])
    with pytest.raises(ValueError):
        select(pool, "Risk", 4)


def test_threshold_and_coverage():
    tasks, raw = example("test")
    rows = screen(tasks, raw, split="test", draws=3)[0]
    scores = list(mock(rows))
    scores[0].update(p_f=0.5, z_f=0.0)
    result, _ = evaluate([task("test")], scores, rows)
    assert result["H"] == 1
    with pytest.raises(ValueError):
        evaluate([task("test")], scores[:-1], rows)
    with pytest.raises(ValueError):
        evaluate([task("test")], scores + [scores[0]])


def test_oof_model():
    folds = [
        [
            dict(pair_uid=str(i), error=i % 2, **{k: float(i) for k in FEATURES})
            for i in range(j, j + 2)
        ]
        for j in range(0, 6, 2)
    ]
    ids = [str(i) for i in range(6)]
    model = fit_penalty(folds, ids)
    assert model["n"] == 6
    with pytest.raises(ValueError):
        fit_penalty(folds, ids[:-1])


def test_retrospective_labels():
    row = dict(
        pair_uid="p1",
        ref_point_uid="a",
        cand_point_uid="b",
        group_id="g",
        ref_ligand_smiles="CC",
        cand_ligand_smiles="CO",
        ee_cand=60,
        ee_ref=40,
    )
    rev = dict(row, ref_ligand_smiles="CO", cand_ligand_smiles="CC")
    assert orientation(row, "pair") == -orientation(rev, "pair")
    result = replay(
        [dict(row, heldout_side="ref")], [dict(row, logit=2)], [dict(row, logit=1)], "holdout"
    )
    assert result["Baseline"]["mean_delta_pp"] == -20


def test_paired_statistics():
    a = [dict(case_uid=i, group_id=i, H=0) for i in range(1, 5)]
    b = [dict(r, H=1) for r in a]
    out = compare([a], [b])
    assert out["delta"] == 4 and out["p"] == pytest.approx(2 / 16)
    assert exact_p([0] * 95) == 1
    assert np.allclose(holm([0.02, 0.01, 0.5]), [0.04, 0.03, 0.5])
    with pytest.raises(ValueError):
        compare([a], [b[1:]])


def test_workflow_lineage():
    args = parser().parse_args(["--source", "example", "--profile", "paper", "--public"])
    assert not args.execute
    steps = plan(args)
    counts = Counter(s.stage for s in steps)
    assert counts["rankers"] == 18 and counts["penalty"] == 4
    assert sum("--min-per-prompt" in s.args for s in steps) == 1
    assert sum("evaluate" in s.args and s.args[2] == "phoxrefiner" for s in steps) == 25
    for step in steps:
        cmd = step.args
        if "--feedback" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            parent = Path(cmd[cmd.index("--adapter") + 1]).parent
            assert parent.name == "T" + str(int(out.name[1]) - 1)
            if step.stage != "t1":
                assert out.parent == parent.parent
        if "pool" in cmd:
            assert "train_compact.jsonl" in str(cmd)
            assert "test_compact.jsonl" not in str(cmd)
