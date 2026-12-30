"""Small, artificial examples for offline smoke tests. No measured data or trained model."""

from math import exp

from .chemistry import load_tasks, screen
from .evaluation import evaluate
from .feedback import merge_pool, select
from .io import save

REFERENCE = "C[C@H]1COC(c2ccccc2P(c2ccccc2)c2ccccc2)=N1"


def task(split, i=0, site="R3"):
    core, branch, elem, current = (
        (1, 0, "C", "C[*:3]") if site == "R3" else (11, 12, "P", "c1ccc([*:1])cc1")
    )
    cut = dict(
        bond_type="SINGLE",
        core_element=elem,
        core_idx=core,
        fragment_element="C",
        fragment_idx=branch,
        site=site,
    )
    meta = dict(
        unit_uid=f"demo-{split}-{i}",
        group_id="demo-group-" + split,
        split=split,
        unit_id=site,
        unit_sites=[site],
        reference_cuts=[cut],
        current_fragment=current,
        reference_ligand_smiles=REFERENCE,
        context={"example": split},
    )
    turns = [
        {"from": "system", "value": "Return one site-tagged fragment."},
        {"from": "human", "value": f"Edit {site} of {REFERENCE}. Existing fragment {current}."},
    ]
    if split != "test":
        turns.append({"from": "gpt", "value": site + ": CC[*:3]" if site == "R3" else "R1: C[*:1]"})
    return {"meta": meta, "conversations": turns}


def samples(row, answers):
    return [
        dict(
            meta=row["meta"], conversations=row["conversations"][:2], sample_id=i, raw_output=answer
        )
        for i, answer in enumerate(answers)
    ]


def mock(rows):
    for i, r in enumerate(rows):
        f, d = [(2.0, 1.0), (0.3, -2.0), (-1.0, -0.8)][i % 3]
        yield dict(r, z_f=f, z_d=d, p_f=1 / (1 + exp(-f)), p_d=1 / (1 + exp(-d)))


def run(out):
    from .generator.records import prepare

    summary = {"source": "synthetic tasks and fixed illustrative logits"}
    for split in ("train", "test"):
        tasks = [task(split)]
        answers = [
            "R3: CC[*:3]",
            "R3: CC(C)[*:3]",
            "R3: CCC[*:3]",
            "R3: [*:3]CC",
            "R3: C[*:3]",
            "R2: C[*:2]",
        ]
        raw = samples(tasks[0], answers)
        if split == "test":
            tasks.extend([task(split, 1, "R1"), task(split, 2)])
            raw.extend(samples(tasks[1], ["R1: C[*:1]"] * len(answers)))
            raw.extend(samples(tasks[2], ["R3: C[*:3]"] * len(answers)))
        folder = out / split
        save(folder / "tasks.jsonl", tasks, lines=True)
        save(folder / "raw.jsonl", raw, lines=True)
        lookup = load_tasks(folder / "tasks.jsonl")
        candidates, review, audit = screen(lookup, raw, split=split, draws=len(answers))
        save(folder / "candidates.jsonl", candidates, lines=True)
        save(folder / "phosphorus.jsonl", review, lines=True)
        save(folder / "audit.json", audit)
        scored = list(mock(candidates))
        save(folder / "scored.jsonl", scored, lines=True)
        if split == "train":
            pool = merge_pool(lookup, scored)
            save(folder / "pool.jsonl", pool, lines=True)
            for arm in ("Baseline", "Risk", "Risk-Ensemble"):
                picked = select(pool, arm, budget=2)
                save(folder / (arm + ".jsonl"), picked, lines=True)
                examples, _ = prepare(tasks, [task("val")], picked)
                summary[arm] = [round(w, 5) for _, w in examples[1:]]
        else:
            result, partial = evaluate(tasks, scored, candidates)
            save(folder / "counts.jsonl", partial, lines=True)
            summary.update(result, review_families=len(review) // 2)
    save(out / "metrics.json", summary)
    return summary
