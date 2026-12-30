"""Run with python -m phoxrefiner.data."""

import argparse
import json
from pathlib import Path

from .prepare import (
    _prepared,
    audit,
    build_inputs,
    export,
    export_public,
    generator_from_release,
    pair_from_raw,
    pair_from_release,
)
from .splits import family_holdout


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare or verify PHOXRefiner experiment inputs."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    help_text = {
        "prepare": "Build all three datasets from the group811 release.",
        "export": "Create a separate reduced data bundle from authorized journal inputs.",
        "pair": "Create a pair-completion split from the upstream release or raw measurements.",
        "holdout": "Build the global ligand-family holdout from pooled comparisons.",
        "generator": "Add compact prompts to the original edit tasks.",
        "audit": "Read-only verification of all three experiment inputs.",
    }
    for mode, description in help_text.items():
        command = modes.add_parser(mode, help=description, description=description)
        if mode == "pair":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument(
                "--source", type=Path, help="Release root containing upstream/"
            )
            source.add_argument(
                "--raw", type=Path, help="Raw JSON array of reaction records"
            )
            command.add_argument(
                "--assignment",
                type=Path,
                help="Original group membership for historical IDs",
            )
        elif mode in {"prepare", "generator", "export"}:
            command.add_argument(
                "--source",
                type=Path,
                required=True,
                help="Input directory (original group811 release or reduced data with --public)",
            )
        elif mode == "holdout":
            command.add_argument("--pair", type=Path, default=Path("data/pair"))
        if mode in {"prepare", "audit"}:
            command.add_argument(
                "--public",
                action="store_true",
                help="Use the reduced data schema and digests",
            )
        if mode == "audit":
            command.add_argument("--root", type=Path, default=Path("data"))
        else:
            default = Path("data") if mode == "prepare" else Path("data") / mode
            command.add_argument(
                "--out",
                type=Path,
                default=default if mode != "export" else None,
                required=mode == "export",
                help="New, private staging directory"
                if mode == "export"
                else f"Fresh output location (default {default})",
            )
            command.add_argument(
                "--dry-run",
                action="store_true",
                help="Only compute and verify in memory",
            )
        if mode == "export":
            continue
        if mode != "generator":
            command.add_argument("--seed", type=int, default=42)
        command.add_argument(
            "--paper", action="store_true", help="Require byte-identical journal inputs"
        )

    args = parser.parse_args(argv)
    try:
        if args.mode == "export":
            report = export_public(args.source, args.out, args.dry_run)
        elif args.mode == "audit":
            report = audit(args.root, args.seed, args.paper, args.public)
        else:
            if args.mode == "prepare":
                outputs = build_inputs(args.source, args.seed, args.public)
            elif args.mode == "pair":
                if args.assignment and not args.raw:
                    parser.error("--assignment is only valid with --raw")
                if args.raw and args.paper and not args.assignment:
                    parser.error(
                        "For --raw --paper provide version/group_assignment_old.json via --assignment"
                    )
                outputs = {
                    "pair": (
                        pair_from_raw(args.raw, args.assignment, args.seed)
                        if args.raw
                        else pair_from_release(args.source, args.seed)
                    )
                }
            elif args.mode == "holdout":
                outputs = {
                    "holdout": family_holdout(_prepared(args.pair, "pair"), args.seed)
                }
            else:
                outputs = {"generator": generator_from_release(args.source)}
            report = export(
                outputs,
                args.out,
                args.paper,
                args.dry_run,
                getattr(args, "public", False),
            )
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        parser.error(f"Input check failed: {exc}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
