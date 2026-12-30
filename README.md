# PHOXRefiner

**Reaction-specific PHOX ligand optimization with contrastive ranking and risk-aware feedback**

PHOXRefiner edits one substituent unit of a reference ligand, checks the assembled structure and ranks it under the same reaction conditions. Selected training edits become weighted examples for the next LoRA update. A ranker preference estimates which ligand wins. It does not measure enantiomeric excess.

[中文复现说明](docs/zh.md) · [Data](docs/data.md) · [Rankers](docs/rankers.md) · [Generator](docs/generator.md) · [Evaluation](docs/evaluation.md) · [Reproduction record](docs/verification.md)

## Start on CPU

From the repository root, use a clean Python 3.11 environment. No trained model or experimental dataset is needed for this check.

```bash
python -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -r requirements/core.txt pytest
python -m pip install -e . --no-deps
python -m phoxrefiner demo --out runs/demo
python benchmarks/report.py
python -m pytest -q
```

The demo uses artificial tasks and fixed illustrative logits. It exercises RDKit assembly, stereochemical screening, feedback selection, weight normalization, training-example construction and evaluation. Expect **3 test tasks, 3 strict candidates, H = 2, 1 phosphorus review family**. Inspect `runs/demo/test/counts.jsonl` to see how tasks with zero hits are counted. Use a fresh destination on each invocation.

The report script recomputes table summaries from [archived aggregate counts](benchmarks/). It does not run the models. Optional tests that need deep-learning libraries are skipped in the core environment.

## What you need for the experiments

| Input | How to prepare it |
| --- | --- |
| Curated PHOX comparisons and annotated edit tasks | Obtain the separately authorized [four-file bundle or original release](docs/data.md) and run the integrity checks. The source tree contains no experimental records. |
| RXNFP Reaction-BERT | Follow the [pinned upstream revision and conversion steps](docs/rankers.md). Place the verified files in `models/bert_pretrained/`. |
| Chem-R-8B | Follow the [generator guide](docs/generator.md). Supply the local model and tokenizer in `models/Chem-R-8B/`. |
| Compute | Use Linux, Python 3.11 and BF16-capable CUDA hardware for the generator. The experiment used four GPUs for T0 and two for each update. A single-GPU option is available. |

The ranker graph code and chemistry gates were verified with different RDKit versions. Use separate environments. The commands below assume the CPU environment is active and Python 3.11 is on the path.

```bash
python3.11 -m venv .venv-rankers
python3.11 -m venv .venv-generator
.venv-rankers/bin/python -m pip install -r requirements/rankers.txt
.venv-generator/bin/python -m pip install -r requirements/generator.txt
.venv-rankers/bin/python -m pip install -e . --no-deps
.venv-generator/bin/python -m pip install -e . --no-deps
```

For the original two-GPU vLLM sampler also install the optional packages in [generator setup](docs/generator.md). The single-GPU example below uses Transformers. Different backends can change sampling trajectories.

## Reproduce the main comparison

The workflow prints its commands unless you pass `--execute`. Set `BUNDLE` to an authorized reduced data directory. Omit `--public` for the original nine-file release. Use new data and run directories or set `--data` and `--runs` explicitly.

```bash
# Preview the single-GPU run. This step reads no data and launches no training.
python -m phoxrefiner.workflow --public --source "$BUNDLE" \
  --engine transformers --sample-gpus 1 --t0-gpus 1 --gpus 1

# Prepare data and verify the nine input files.
python -m phoxrefiner.workflow --public --source "$BUNDLE" --only data audit --execute

# Fit D42 and F42, replay historical pairs and run T0 through T3.
python -m phoxrefiner.workflow --public --engine transformers --sample-gpus 1 \
  --t0-gpus 1 --gpus 1 --only rankers replay t0 t1 t2 t3 compare --execute
```

The default `main` profile compares Baseline with Risk-Ensemble at generator seed 42. The `paper` profile includes the D/E/F comparison on both splits, three OOF folds for Penalty, historical replay, four feedback policies at seed 42 and paired generator repeats at 43 and 44. It also re-scores the joint strict candidate union with the same frozen rankers. Run it in a separate output tree using the original hardware layout and vLLM.

```bash
python -m phoxrefiner.workflow --profile paper --public --runs runs/paper --execute
python benchmarks/report.py --runs runs/paper
```

Both commands above assume `data/` has already been prepared from the reduced bundle. Use `--only` to select stages whose prerequisites already exist. Each stage stops at the first failing command. Existing outputs are protected. To continue an interrupted stage, use the printed plan to run the missing commands with clean output paths. Keep one history per method and seed.

## From the paper to the code

| Stage | Source | Main output |
| --- | --- | --- |
| Clean observations, orient pairs, construct splits, import edit tasks | [data](src/phoxrefiner/data/) | Split JSONL and integrity manifests |
| Train and evaluate D, E and F | [rankers](src/phoxrefiner/rankers/) | Selected checkpoint, held-out logits and accuracy |
| Fit T0 and sample conditional fragment edits | [generator](src/phoxrefiner/generator/) | LoRA adapter, raw task draws |
| Assemble, screen and enumerate phosphorus configurations | [chemistry](src/phoxrefiner/chemistry/) | Eligible candidates and a separate review set |
| Rank, deduplicate, select and reweight | [feedback](src/phoxrefiner/feedback.py) | Train-only history and 950 weighted edits per update |
| Evaluate fixed-budget generation and historical outcomes | [evaluation](src/phoxrefiner/evaluation.py), [replay](src/phoxrefiner/replay.py), [joint](src/phoxrefiner/joint.py) | Per-task counts, paired group statistics, weighted historical improvements |

See [verification and limits](docs/verification.md) for the original counts, the P95 definition, the near-threshold scoring difference and which supplementary analyses are outside the automated workflow.

## Release status

This is a pre-publication source package. Code licensing and the data access arrangement are pending author approval. No rights to third-party models, experimental records or trained checkpoints are conveyed by this package. See [release notes](docs/release.md).
