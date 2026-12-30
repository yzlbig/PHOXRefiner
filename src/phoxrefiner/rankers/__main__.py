"""Train D/E/F, evaluate saved predictions or score generated ligands."""

import argparse
import json
import os
from pathlib import Path

from .protocol import metrics, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit a ranker and evaluate the selected checkpoint")
    score = commands.add_parser(
        "score", help="Score generated ligand comparisons with frozen rankers"
    )
    replay = commands.add_parser(
        "evaluate", help="Evaluate a selected checkpoint against measured pairs"
    )
    report = commands.add_parser(
        "metrics", help="Recompute strict accuracies and BCE from saved predictions"
    )
    report.add_argument("--input", required=True, type=Path)
    prepare = commands.add_parser(
        "prepare-backbone", help="Verify and convert a local RXNFP bert_pretrained model"
    )
    prepare.add_argument("--input", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    classic = commands.add_parser("classic", help="Fit and evaluate the CPU baselines")
    classic.add_argument("--data", type=Path, required=True)
    classic.add_argument("--output", type=Path, required=True)
    baseline_names = ["LR", "RF", "XGBoost"]
    classic.add_argument("--methods", nargs="+", choices=baseline_names, default=baseline_names)
    classic.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    for sub in [train, score, replay]:
        sub.add_argument(
            "--data", type=Path, required=True, help="Directory containing split JSONL files"
        )
        sub.add_argument(
            "--backbone", type=Path, required=True, help="Local RXNFP bert_pretrained directory"
        )
        sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        sub.add_argument(
            "--output",
            type=Path,
            required=True,
            help="New run directory (train, evaluate) or JSONL file (score)",
        )
    train.add_argument("--arm", choices=["D", "E", "F"], required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument(
        "--fold", type=int, choices=[1, 2, 3], help="Cross-fit F42 on the training split only"
    )
    score.add_argument("--f", type=Path, required=True, help="F checkpoint")
    score.add_argument("--d", type=Path, help="Optional D checkpoint")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--views", action="store_true", help="Include ten-view Penalty features")
    replay.add_argument("--checkpoint", type=Path, required=True)
    replay.add_argument("--split", choices=["val", "test"], default="test")
    replay.add_argument("--views", action="store_true", help="Include ten-view features for F")
    args = parser.parse_args()
    if args.command == "classic":
        if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
            parser.error("Each method and each seed must be listed once")
        from .classic import run as run_baselines

        run_baselines(args)
        return
    if args.command == "prepare-backbone":
        from .backbone import prepare as prepare_backbone

        prepare_backbone(args.input, args.output)
        return
    if args.command == "metrics":
        print(json.dumps(metrics(read_rows(args.input)), indent=2))
        return
    if args.command == "train":
        if args.fold and (args.arm != "F" or args.seed != 42):
            parser.error("Out-of-fold training uses --arm F --seed 42")
        if args.epochs < 1:
            parser.error("--epochs must be positive")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch

    from . import run

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    run.seed_all(getattr(args, "seed", 42))
    operation = {"train": run.train, "score": run.score, "evaluate": run.replay}[args.command]
    operation(args, torch.device(device))


if __name__ == "__main__":
    main()
