"""Offline stages of PHOXRefiner. See also the data, rankers and generator modules."""

import argparse
import json
from pathlib import Path

from .chemistry import PAPER_LIMITS, fit_limits, load_tasks, screen
from .evaluation import compare, evaluate, holm
from .feedback import ARMS, fit_penalty, merge_pool, select
from .io import records, save
from .replay import replay


def load(path):
    return json.loads(path.read_text(encoding="utf8")) if path else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)

    def mode(name, help_text, *files):
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        for key in files:
            cmd.add_argument("--" + key, type=Path, required=True)
        return cmd

    mode("demo", "Run the CPU example with synthetic edits and illustrative logits", "out")
    limits = mode("limits", "Estimate site P95 from generator training tasks", "train", "out")
    limits.add_argument(
        "--field", choices=["target_fragment", "current_fragment"], default="target_fragment"
    )
    assemble = mode("screen", "Rebuild edits and apply structural gates", "tasks", "raw", "out")
    assemble.add_argument("--split", required=True, choices=["train", "test"])
    assemble.add_argument(
        "--pair", type=Path, help="Ranking data directory for provenance-based tasks"
    )
    assemble.add_argument(
        "--limits", type=Path, help="P95 JSON. Defaults to the published thresholds"
    )
    assemble.add_argument("--draws", type=int, default=16)
    assemble.add_argument(
        "--t0-extra", action="store_true", help="Accept T0 train-only supplemental draws"
    )
    assemble.add_argument(
        "--no-complexity", action="store_true", help="Train-only complexity ablation"
    )
    pool = mode(
        "pool",
        "Deduplicate this round's train candidates and preserve earlier representatives",
        "tasks",
        "scored",
        "out",
    )
    pool.add_argument("--history", type=Path)
    pool.add_argument("--pair", type=Path)
    pool.add_argument("--no-complexity", action="store_true")
    choose = mode("select", "Choose training edits and normalize their weights", "pool", "out")
    choose.add_argument("--budget", type=int, default=950)
    choose.add_argument("--arm", choices=ARMS, required=True)
    choose.add_argument("--model", type=Path, help="Fitted Penalty JSON")
    penalty = mode(
        "fit-penalty", "Fit an error model from three train-only OOF files", "train", "out"
    )
    penalty.add_argument("--folds", type=Path, nargs=3, required=True)
    mode(
        "evaluate",
        "Audit scores and compute the fixed-budget H",
        "tasks",
        "screen",
        "scored",
        "out",
    )
    hist = mode("replay", "Replay the policies on historical test pairs", "pairs", "f", "d", "out")
    hist.add_argument("--split", choices=["pair", "holdout"], required=True)
    hist.add_argument("--pool-size", type=int, default=1668)
    hist.add_argument("--features", type=Path)
    hist.add_argument("--model", type=Path)
    paired = mode("compare", "Compare paired seed runs by reaction group across rounds", "out")
    for side in ("left", "right"):
        paired.add_argument(
            "--" + side,
            nargs="+",
            action="append",
            type=Path,
            required=True,
            help="One tasks.jsonl per paired seed. Repeat flag per round",
        )
    a = parser.parse_args()
    if a.out.exists():
        parser.error(f"Use a fresh destination: {a.out}")
    if a.cmd == "demo":
        from .demo import run

        result = run(a.out)
    elif a.cmd == "limits":
        result = fit_limits(records(a.train), a.field)
        save(a.out, result)
    elif a.cmd == "screen":
        candidates, variants, result = screen(
            load_tasks(a.tasks, a.pair),
            records(a.raw),
            split=a.split,
            draws=a.draws,
            limits=load(a.limits) if a.limits else PAPER_LIMITS,
            allow_extra=a.t0_extra,
            ablate=a.no_complexity,
        )
        save(a.out / "candidates.jsonl", candidates, lines=True)
        save(a.out / "phosphorus.jsonl", variants, lines=True)
        save(a.out / "audit.json", result)
    elif a.cmd == "pool":
        rows = merge_pool(
            load_tasks(a.tasks, a.pair),
            records(a.scored),
            records(a.history) if a.history else (),
            ablate=a.no_complexity,
        )
        save(a.out, rows, lines=True)
        result = {"pool": len(rows)}
    elif a.cmd == "select":
        picked = select(records(a.pool), a.arm, a.budget, load(a.model))
        save(a.out, picked, lines=True)
        result = {
            "arm": a.arm,
            "selected": len(picked),
            "weight_sum": sum(r["weight"] for r in picked),
        }
    elif a.cmd == "fit-penalty":
        result = fit_penalty(
            [list(records(p)) for p in a.folds], [r["pair_uid"] for r in records(a.train)]
        )
        save(a.out, result)
    elif a.cmd == "evaluate":
        audit = load(a.screen / "audit.json")
        if audit["split"] != "test" or audit["ablate_complexity"]:
            raise ValueError("Evaluation requires strict generator test outputs")
        result, partial = evaluate(
            records(a.tasks), records(a.scored), records(a.screen / "candidates.jsonl")
        )
        if result["tasks"] != audit["tasks"] or result["strict"] != audit["eligible"]:
            raise ValueError("Inconsistent evaluation counts")
        result["draws"] = audit["draws"]
        save(a.out / "tasks.jsonl", partial, lines=True)
        save(a.out / "metrics.json", result)
    elif a.cmd == "replay":
        result = replay(
            records(a.pairs),
            records(a.f),
            records(a.d),
            a.split,
            a.pool_size,
            features=records(a.features) if a.features else None,
            model=load(a.model),
        )
        save(a.out, result)
    else:
        result = [
            compare([records(p) for p in lpaths], [records(p) for p in rpaths])
            for lpaths, rpaths in zip(a.left, a.right, strict=True)
        ]
        for run, p in zip(result, holm([v["p"] for v in result])):
            run["p_holm"] = p
        save(a.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
