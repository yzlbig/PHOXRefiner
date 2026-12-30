# PHOXRefiner

**Reaction-specific optimization of PHOX ligands** · [中文说明](docs/zh.md)

PHOXRefiner helps researchers decide which changes to a PHOX ligand are worth testing in an asymmetric reaction. Starting from a reference ligand, it proposes local changes that may improve enantioselectivity while preserving the rest of the structure.

Each comparison pairs a candidate with its reference under the same reaction conditions. The ranking model considers the substrates, metal, solvent and temperature to estimate which ligand is more likely to give a higher absolute enantiomeric excess (ee). The score helps prioritize experiments without predicting the size of the improvement.

![A reference PHOX ligand and three candidates with a shared scaffold and different substituents](docs/ligand-edits.svg)

## How it works

1. **Propose a change.** The [fragment generator](docs/generator.md) suggests replacements at a chosen site. Each proposal specifies how the new fragment attaches to the reference scaffold.
2. **Screen the assembled ligand.** The [structural checks](docs/evaluation.md) verify the attachment points and stereochemistry. Within each task, the workflow removes duplicate structures and edits that reproduce the reference.
3. **Compare under the same conditions.** The [ranking models](docs/rankers.md) learn from measured ligand pairs. At inference, they compare the candidate and reference using their structures and the shared reaction conditions.
4. **Learn from selected edits.** The workflow balances model preference with structural diversity when selecting training examples. Risk-aware feedback gives uncertain comparisons less influence on the next round of training. Test candidates stay out of this process.

## Quick start

Run the demo from the repository root in a clean Python 3.11 environment. It uses synthetic tasks and fixed scores, so you can explore the workflow on a CPU without downloading experimental data or model weights.

```bash
python -m pip install ".[core]"
python -m phoxrefiner demo --out runs/demo
```

### Reading the results

Start with `runs/demo/metrics.json`. The demo reports **two preferred candidates** and **one covered task**. Both candidates belong to the same task. The other two tasks remain in the evaluation even though no candidates passed screening.

| File in `runs/demo/` | What you can inspect |
| --- | --- |
| `test/audit.json` | How many proposals passed screening and why others were excluded |
| `test/candidates.jsonl` | The structures that passed screening |
| `test/scored.jsonl` | Each candidate's scores relative to its reference |
| `test/counts.jsonl` | Candidate counts for every task, including those with zero results |
| `train/pool.jsonl` | The pool of edits available for training feedback |

## What the benchmarks measure

**Ligand ranking.** Pair completion tests whether the model can rank two ligands it has seen in other comparisons. Family holdout tests how well the model generalizes when one ligand belongs to a family with a connectivity pattern absent from training.

**Candidate generation.** Each round uses the same test tasks and sampling budget. Counting preferred candidates shows how many alternatives the model identifies. Task coverage shows whether those alternatives span many tasks or cluster in a few.

**Historical replay.** The workflow selects from previously measured ligand pairs before consulting their recorded outcomes. The recorded outcomes show how often the selection favored the better ligand and the average change in absolute ee. Newly generated ligands still require experimental validation.

## Reproducing the study

Run `python benchmarks/report.py` to recompute the reported summaries from the [aggregate results](benchmarks/). For the full workflow, see the [experiment guide](docs/workflow.md), [data preparation notes](docs/data.md) and [reproduction record](docs/verification.md).

## Research data

We welcome [questions about the study data](https://github.com/yzlbig/PHOXRefiner/issues/new?template=data-access.yml) from researchers interested in reproducing or extending this work.
