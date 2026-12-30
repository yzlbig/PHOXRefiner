"""Check every printed CLI command without invoking model code or network calls."""

import argparse
import importlib
import sys
from unittest.mock import patch

import pytest

from phoxrefiner.demo import run
from phoxrefiner.io import records, save
from phoxrefiner.joint import ARMS, inputs
from phoxrefiner.workflow import plan, parser


@pytest.mark.parametrize("profile", ["main", "paper"])
def test_all_parsers(profile):
    class Parsed(Exception):
        pass

    original = argparse.ArgumentParser.parse_args

    def stop_after_parse(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise Parsed

    settings = parser().parse_args(["--profile", profile, "--source", "example", "--public"])
    outputs = set()
    for step in plan(settings):
        _, _, module, *args = step.args
        for flag in ["--output", "--out"]:
            if flag in args:
                dest = args[args.index(flag) + 1]
                assert dest not in outputs
                outputs.add(dest)
        entry = module if module.endswith(".joint") else module + ".__main__"
        cli = importlib.import_module(entry)
        with (
            patch.object(sys, "argv", [module, *args]),
            patch.object(argparse.ArgumentParser, "parse_args", stop_after_parse),
            pytest.raises(Parsed),
        ):
            cli.main()


def test_joint_rescoring_links_by_identity(tmp_path):
    run(tmp_path / "demo")
    rows = list(records(tmp_path / "demo/test/candidates.jsonl"))
    folders = [tmp_path / "T0"] + [
        tmp_path / "seed42" / a / f"T{t}" for a in ARMS for t in (1, 2, 3)
    ]
    for i, folder in enumerate(folders):
        save(folder / "test/screen/candidates.jsonl", rows[i % 2 :], lines=True)
    union, pools = inputs(tmp_path)
    assert len(pools) == 13 and len(union) == 3
    assert list(union) == sorted(union)
    assert len(pools["T1/Baseline"]) == 2
