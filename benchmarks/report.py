"""Calculate table summaries from the supplied aggregates or a workflow output tree."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent


def csv_rows(name):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize(root=None):
    rankers = []
    for row in csv_rows("ranking.csv"):
        if root:
            files = [
                root
                / "rankers"
                / row["split"]
                / (row["ranker"] + str(s))
                / "test_predictions.jsonl"
                for s in (42, 43, 44)
            ]
            correct = []
            for path in files:
                with path.open(encoding="utf8") as f:
                    scores = [json.loads(line)["logit"] for line in f if line.strip()]
                if len(scores) != int(row["n"]):
                    raise ValueError(f"Unexpected number of test comparisons in {path}")
                correct.append(sum(z > 0 for z in scores))
        else:
            correct = [int(row[f"correct{s}"]) for s in (42, 43, 44)]
        percent = [100 * h / int(row["n"]) for h in correct]
        rankers.append(
            [row["split"], row["ranker"], round(mean(percent), 2), round(stdev(percent), 2)]
        )
    data = csv_rows("generation.csv")
    if root:
        joint = read(root / "joint/metrics.json")
        for r in data:
            start = r["round"] == "T0"
            path = root / "T0" if start else root / ("seed" + r["seed"]) / r["method"] / r["round"]
            result = read(path / "test/evaluation/metrics.json")
            if result["tasks"] != 624 or result["draws"] != 9984:
                raise ValueError("Unexpected generator test budget")
            r.update(result)
            if r["seed"] == "42":
                key = "T0" if start else r["round"] + "/" + r["method"]
                r["H_joint_seed42"] = joint[key]["H"]

    def average(t, method, key="H"):
        values = [int(r[key]) for r in data if r["round"] == t and r["method"] == method]
        if len(values) != 3:
            raise ValueError("Expected three seed runs")
        return mean(values)

    rounds = []
    for t in ["T1", "T2", "T3"]:
        x, y = [average(t, m) for m in ["Baseline", "Risk-Ensemble"]]
        rounds.append([t, round(x, 2), round(y, 2), round(100 * (y - x) / x, 2)])
    replay = []
    for r in csv_rows("replay.csv"):
        if root:
            seeds = [42] if r["split"] == "pair" else [42, 43, 44]
            q = [
                read(root / "replay" / (r["split"] + str(s) + ".json"))[r["policy"]] for s in seeds
            ]
            w, d = [round(mean(item[k] for item in q), 2) for k in ("win_percent", "mean_delta_pp")]
        else:
            w, d = map(float, (r["win_weight_percent"], r["delta_ee_pp"]))
        replay.append([r["split"], r["policy"], w, d])
    return {
        "ranker_accuracy_percent_mean_sd": rankers,
        "replay_win_percent_delta_pp": replay,
        "H_Baseline_RiskEnsemble_relative_percent": rounds,
        "H_joint_seed42": {
            r["round"] + "/" + r["method"]: int(r["H_joint_seed42"])
            for r in data
            if r["seed"] == "42"
        },
        "distinct_preferred_T3": {
            m: round(average("T3", m, "distinct_preferred"), 2)
            for m in ["Baseline", "Risk-Ensemble"]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, help="Complete output of the paper profile")
    args = p.parse_args()
    print("New workflow outputs" if args.runs else "Archived aggregates only")
    print(json.dumps(summarize(args.runs), indent=2))
