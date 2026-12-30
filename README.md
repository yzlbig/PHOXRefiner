# PHOXRefiner

**Reaction-specific optimization of PHOX ligands** · [中文说明](docs/zh.md)

Given a reference ligand and a reaction, which small structural changes are worth testing? PHOXRefiner explores replacements at a selected site while keeping the rest of the ligand intact. It compares each candidate with the reference under the same reaction conditions.

![A reference PHOX ligand and three local edits. Teal highlights the methyl group and its ethyl, isopropyl and n-propyl replacements.](docs/ligand-edits.svg)

*In the demo, three edits replace the highlighted methyl group with ethyl, isopropyl or n-propyl.*

## How it works

1. **Generate local edits.** The [fragment generator](docs/generator.md) proposes replacements for the selected site.
2. **Check the structures.** The [screening step](docs/evaluation.md) assembles each ligand, checks stereochemistry and removes duplicate or unchanged structures.
3. **Rank the candidates.** The [ranking models](docs/rankers.md) estimate which ligand in each pair is more promising for the reaction.
4. **Learn from feedback.** Selected edits from training tasks guide the next round of generation. Risk-aware feedback gives less weight to uncertain rankings.

## Quick start

Run the demo from the repository root in a clean Python 3.11 environment. It uses synthetic examples and fixed scores, so you can try it on a CPU without downloading data or model weights.

```bash
python -m pip install ".[core]"
python -m phoxrefiner demo --out runs/demo
```

### Reading the results

The demo illustrates the difference between **candidate count** and **task coverage**. Two of the three structures shown alongside the reference rank above it. Both come from the same task, so only one of the three tasks has a preferred candidate.

| File in `runs/demo/` | What to look for |
| --- | --- |
| `test/candidates.jsonl` | Which edits passed the structural checks |
| `test/counts.jsonl` | Per-task counts, including tasks with no qualifying edits |
| `metrics.json` | Overall counts and the weights assigned to training examples |

## Reproducing the study

Run `python benchmarks/report.py` to recompute the reported summaries from the [aggregate results](benchmarks/). For the full workflow, see the [experiment guide](docs/workflow.md), [data preparation notes](docs/data.md) and [reproduction record](docs/verification.md).

## Research data

We welcome [questions about the study data](https://github.com/yzlbig/PHOXRefiner/issues/new?template=data-access.yml) from researchers interested in reproducing or extending this work.
