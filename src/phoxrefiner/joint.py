"""Joint F42 rescoring of the strict candidate union for Table 4B."""

from argparse import ArgumentParser
from pathlib import Path
import json

from .evaluation import evaluate
from .io import index, records, save

ARMS = ("Baseline", "Risk", "Risk-Ensemble", "Penalty")


def inputs(root):
    suites = {"T0": root / "T0"}
    for t in [1, 2, 3]:
        for arm in ARMS:
            suites[f"T{t}/{arm}"] = root / "seed42" / arm / f"T{t}"
    union = {}
    pools = {}
    for label, folder in suites.items():
        path = folder / "test/screen/candidates.jsonl"
        rows = index(records(path), "candidate_uid")
        for uid, row in rows.items():
            if not row["strict"] or row["split"] != "test" or row.get("configuration"):
                raise ValueError(f"Not a primary test candidate in {path}")
            other = union.setdefault(uid, row)
            for k in (
                "candidate_ligand_smiles",
                "reference_ligand_smiles",
                "group_id",
                "case_uid",
                "unit_id",
                "context",
            ):
                if row[k] != other[k]:
                    raise ValueError(f"Conflicting {k} for shared UID {uid}")
        pools[label] = list(rows)
    return dict(sorted(union.items())), pools


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--scores", type=Path, help="After scoring the union, provide its scored JSONL"
    )
    cli.add_argument("--tasks", type=Path, default=Path("data/generator/test_compact.jsonl"))
    a = cli.parse_args()
    union, pools = inputs(a.runs)
    if not a.scores:
        save(a.out, union.values(), lines=True)
        return
    scores = index(records(a.scores), "candidate_uid")
    if scores.keys() != union.keys():
        raise ValueError("Incomplete joint scores")
    tasks = list(records(a.tasks))
    report = {}
    for label, ids in pools.items():
        result, _ = evaluate(tasks, [scores[k] for k in ids], [union[k] for k in ids])
        report[label] = result
    save(a.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
