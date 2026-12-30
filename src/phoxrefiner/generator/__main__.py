"""CLI for fitting and sampling the conditional fragment editor."""

import argparse
import os
from pathlib import Path

from .sampling import sample
from .training import train


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser(prog="python -m phoxrefiner.generator")
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train", help="Fit T0 or continue a previous LoRA adapter")
    fit.add_argument("--train", type=Path, required=True, help="Generator training tasks (compact)")
    fit.add_argument("--val", type=Path, required=True, help="Generator validation tasks (compact)")
    fit.add_argument("--feedback", type=Path, help="Selected and normalized training-only JSONL")
    fit.add_argument("--seed", type=int, default=42, help="Training and data-order seed")
    fit.set_defaults(run=train)
    draw = commands.add_parser("sample", help="Generate raw outputs using a frozen LoRA adapter")
    draw.add_argument("--tasks", type=Path, required=True, help="One compact task split (JSONL)")
    draw.add_argument(
        "--engine",
        choices=("vllm", "transformers"),
        help="Defaults to Transformers on one GPU or vLLM for tensor parallelism",
    )
    draw.add_argument(
        "--seed", type=int, default=0, help="Base engine seed, independent of training"
    )
    draw.add_argument("--draws", type=int, default=16)
    draw.add_argument(
        "--min-per-prompt",
        type=int,
        default=0,
        help="T0 training only. Set 50 for the historical supplemental draw budget",
    )
    draw.add_argument(
        "--original-prompt",
        action="store_true",
        help="Use the short T0 training instruction with an external adapter",
    )
    draw.set_defaults(run=sample)
    for command in (fit, draw):
        command.add_argument("--model", type=Path, help="Local Chem-R-8B directory")
        command.add_argument("--adapter", type=Path, help="Previous or frozen adapter directory")
        command.add_argument(
            "--out", type=Path, help="New training directory or new raw JSONL file"
        )
        command.add_argument(
            "--gpus", type=int, default=1, help="Processes or tensor parallel ranks"
        )
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate data and print the budget without loading models",
        )
    args = parser.parse_args()
    if args.gpus == 1 and not args.dry_run:
        # Trainer otherwise wraps a single process in DataParallel when more
        # cards are visible, invalidating the one-response weighting rule.
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[
            0
        ]
    args.run(args)


if __name__ == "__main__":
    main()
