"""Plan or run the complete main experiment with three separate Python environments."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Step:
    stage: str
    args: tuple[str, ...]


def plan(a):
    root = a.runs
    data = a.data
    rank = root / "rankers"
    tasks = data / "generator"
    train = tasks / "train_compact.jsonl"
    valid = tasks / "val_compact.jsonl"
    core = (sys.executable, "-m", "phoxrefiner")
    scorer = (a.ranker_python, "-m", "phoxrefiner.rankers")
    gen = (a.generator_python, "-m", "phoxrefiner.generator")
    steps = []

    def add(stage, *argv):
        steps.append(Step(stage, tuple(map(str, argv))))

    full = a.profile == "paper"
    seeds = [42, 43, 44] if full else [42]
    arms = (
        ["Baseline", "Risk-Ensemble", "Risk", "Penalty"] if full else ["Baseline", "Risk-Ensemble"]
    )
    penalty = rank / "penalty.json"
    if a.source:
        add(
            "data",
            sys.executable,
            "-m",
            "phoxrefiner.data",
            "prepare",
            "--source",
            a.source,
            "--out",
            data,
            "--paper",
            *(["--public"] if a.public else []),
        )
    add(
        "audit",
        sys.executable,
        "-m",
        "phoxrefiner.data",
        "audit",
        "--root",
        data,
        "--paper",
        *(["--public"] if a.public else []),
    )
    for split in ["pair", "holdout"] if full else ["pair"]:
        for seed in seeds:
            for arm in "DEF" if full else "DF":
                add(
                    "rankers",
                    *scorer,
                    "train",
                    "--data",
                    data / split,
                    "--backbone",
                    a.backbone,
                    "--arm",
                    arm,
                    "--seed",
                    seed,
                    "--output",
                    rank / split / f"{arm}{seed}",
                )
    pair = rank / "pair"
    scoring = ("--data", data / "pair", "--backbone", a.backbone)
    frozen = ("--f", pair / "F42/best.pt", "--d", pair / "D42/best.pt")
    if full:
        folds = [rank / f"fold{i}" for i in range(1, 4)]
        for i, dest in enumerate(folds, 1):
            add(
                "penalty",
                *scorer,
                "train",
                *scoring,
                "--arm",
                "F",
                "--seed",
                42,
                "--fold",
                i,
                "--output",
                dest,
            )
        add(
            "penalty",
            *core,
            "fit-penalty",
            "--train",
            data / "pair/train.jsonl",
            "--folds",
            *(d / "features.jsonl" for d in folds),
            "--out",
            penalty,
        )
        add(
            "replay",
            *scorer,
            "evaluate",
            *scoring,
            "--checkpoint",
            pair / "F42/best.pt",
            "--views",
            "--output",
            rank / "views",
        )
    for split in ["pair", "holdout"] if full else ["pair"]:
        for seed in seeds if split == "holdout" else [42]:
            options = (
                ["--model", penalty, "--features", rank / "views/test_predictions.jsonl"]
                if full and split == "pair"
                else []
            )
            add(
                "replay",
                *core,
                "replay",
                "--pairs",
                data / split / "test.jsonl",
                "--split",
                split,
                "--f",
                rank / split / f"F{seed}/test_predictions.jsonl",
                "--d",
                rank / split / f"D{seed}/test_predictions.jsonl",
                *options,
                "--out",
                root / "replay" / f"{split}{seed}.json",
            )

    def predict(stage, folder, split, initial=False, previous=None, views=False):
        unit = tasks / f"{split}_compact.jsonl"
        path = folder / split
        raw = path / "raw.jsonl"
        extra = initial and split == "train"
        add(
            stage,
            *gen,
            "sample",
            "--model",
            a.model,
            "--adapter",
            folder / "adapter",
            "--tasks",
            unit,
            "--gpus",
            a.sample_gpus,
            "--engine",
            a.engine,
            *(["--original-prompt", "--min-per-prompt", 50] if extra else []),
            "--out",
            raw,
        )
        add(
            stage,
            *core,
            "screen",
            "--tasks",
            unit,
            "--raw",
            raw,
            "--pair",
            data / "pair",
            "--split",
            split,
            *(["--t0-extra"] if extra else []),
            "--out",
            path / "screen",
        )
        add(
            stage,
            *scorer,
            "score",
            *scoring,
            *frozen,
            "--input",
            path / "screen/candidates.jsonl",
            *(["--views"] if views else []),
            "--output",
            path / "scored.jsonl",
        )
        if split == "test":
            add(
                stage,
                *core,
                "evaluate",
                "--tasks",
                unit,
                "--screen",
                path / "screen",
                "--scored",
                path / "scored.jsonl",
                "--out",
                path / "evaluation",
            )
        else:
            history = ["--history", previous / "train/pool.jsonl"] if previous else []
            add(
                stage,
                *core,
                "pool",
                "--tasks",
                unit,
                "--pair",
                data / "pair",
                "--scored",
                path / "scored.jsonl",
                *history,
                "--out",
                path / "pool.jsonl",
            )

    t0 = root / "T0"
    fit = (*gen, "train", "--model", a.model, "--train", train, "--val", valid)
    add("t0", *fit, "--seed", 42, "--gpus", a.t0_gpus, "--out", t0)
    predict("t0", t0, "test", initial=True)
    predict("t0", t0, "train", initial=True, views=full)

    for t in range(1, 4):
        stage = f"t{t}"
        for seed in seeds:
            for arm in arms if seed == 42 else arms[:2]:
                base = root / f"seed{seed}" / arm
                previous = t0 if t == 1 else base / f"T{t - 1}"
                folder = base / f"T{t}"
                feedback = base / f"feedback{t}.jsonl"
                add(
                    stage,
                    *core,
                    "select",
                    "--pool",
                    previous / "train/pool.jsonl",
                    "--arm",
                    arm,
                    *(["--model", penalty] if arm == "Penalty" else []),
                    "--out",
                    feedback,
                )
                add(
                    stage,
                    *fit,
                    "--seed",
                    seed,
                    "--gpus",
                    a.gpus,
                    "--adapter",
                    previous / "adapter",
                    "--feedback",
                    feedback,
                    "--out",
                    folder,
                )
                predict(stage, folder, "test")
                if t < 3:
                    predict(stage, folder, "train", previous=previous, views=arm == "Penalty")
    comparison = []
    for t in range(1, 4):
        for opt, arm in zip(("--left", "--right"), arms[:2]):
            comparison.extend(
                [
                    opt,
                    *[
                        root / f"seed{seed}" / arm / f"T{t}/test/evaluation/tasks.jsonl"
                        for seed in seeds
                    ],
                ]
            )
    add("compare", *core, "compare", *comparison, "--out", root / "comparison.json")
    if full:
        joint = (sys.executable, "-m", "phoxrefiner.joint", "--runs", root)
        union = root / "joint/candidates.jsonl"
        rescored = root / "joint/scored.jsonl"
        add("joint", *joint, "--out", union)
        add("joint", *scorer, "score", *scoring, *frozen, "--input", union, "--output", rescored)
        add(
            "joint",
            *joint,
            "--tasks",
            tasks / "test_compact.jsonl",
            "--scores",
            rescored,
            "--out",
            root / "joint/metrics.json",
        )
    return steps


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Authorized release. Omit if data already prepared")
    p.add_argument("--public", action="store_true", help="Reduced data bundle")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--model", type=Path, default=Path("models/Chem-R-8B"))
    p.add_argument("--backbone", type=Path, default=Path("models/bert_pretrained"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--ranker-python", default=".venv-rankers/bin/python")
    p.add_argument("--generator-python", default=".venv-generator/bin/python")
    p.add_argument("--profile", choices=["main", "paper"], default="main")
    p.add_argument("--t0-gpus", type=int, default=4)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--sample-gpus", type=int, default=2)
    p.add_argument("--engine", choices=["vllm", "transformers"], default="vllm")
    p.add_argument(
        "--only",
        nargs="+",
        choices=[
            "data",
            "audit",
            "rankers",
            "penalty",
            "replay",
            "t0",
            "t1",
            "t2",
            "t3",
            "compare",
            "joint",
        ],
        help="Run selected stages in dependency order",
    )
    p.add_argument(
        "--execute", action="store_true", help="Launch commands. By default only print the plan"
    )
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.engine == "transformers" and a.sample_gpus != 1:
        p.error("Pass --sample-gpus 1 for the Transformers backend")
    steps = plan(a)
    if a.only and set(a.only) - {s.stage for s in steps}:
        p.error("Data preparation needs --source. Penalty and joint scoring need --profile paper")
    for step in steps:
        if a.only and step.stage not in a.only:
            continue
        print(f"[{step.stage}] {shlex.join(step.args)}", flush=True)
        if a.execute:
            env = dict(
                os.environ,
                PYTHONHASHSEED="42",
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            subprocess.run(step.args, env=env, check=True)


if __name__ == "__main__":
    main()
