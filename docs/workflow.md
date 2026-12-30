# Experiment guide

[Overview](../README.md) · [Reproduction record](verification.md) · [Evaluation](evaluation.md)

## Check the installation

Use the environment from the [quick start](../README.md#quick-start) to run the CPU tests and recompute the [aggregate results](../benchmarks/).

```bash
python -m pip install pytest
python -m pytest -q
python benchmarks/report.py
```

Tests for optional dependencies are skipped when those packages are absent. The demo uses synthetic examples and fixed scores. Expect three test tasks, three candidates passing the structural checks, two preferred candidates and one phosphorus configuration family for review. A model preference does not measure enantiomeric excess. Use a fresh output directory for each run.

## Prepare the experiment

Full experiments require [authorized local data](data.md), a [reaction encoder](rankers.md) and a [fragment generator](generator.md). Follow the linked guides for model preparation. Use Linux, Python 3.11 and GPUs with CUDA and BF16 support. The ranking and chemistry steps use different RDKit versions. From the repository root, create two additional environments alongside the CPU environment.

```bash
python3.11 -m venv .venv-rankers
python3.11 -m venv .venv-generator
.venv-rankers/bin/python -m pip install -r requirements/rankers.txt
.venv-generator/bin/python -m pip install -r requirements/generator.txt
.venv-rankers/bin/python -m pip install -e . --no-deps
.venv-generator/bin/python -m pip install -e . --no-deps
```

## Run the main comparison

Set `BUNDLE` to your authorized local directory. The `--public` flag selects the reduced four-file input format. It neither downloads nor publishes data. Omit that flag throughout for the original nine-file format. The workflow previews commands by default. Only `--execute` runs them.

```bash
# Preview the single-GPU run. This step reads no data and launches no training.
python -m phoxrefiner.workflow --public --source "$BUNDLE" \
  --engine transformers --sample-gpus 1 --t0-gpus 1 --gpus 1

# Prepare data and verify the nine input files.
python -m phoxrefiner.workflow --public --source "$BUNDLE" --only data audit --execute

# Train the pairwise and joint contrastive rankers, replay historical pairs,
# then fit the initial generator and run three feedback rounds.
python -m phoxrefiner.workflow --public --engine transformers --sample-gpus 1 \
  --t0-gpus 1 --gpus 1 --only rankers replay t0 t1 t2 t3 compare --execute
```

The default comparison uses a single seed to compare baseline feedback with risk weighting from an ensemble. Use `--only` to run individual stages after preparing their inputs. Existing outputs are protected. Keep a separate history for each method and seed.

## Run the full comparison

The paper profile adds both ranking splits, all three ranking objectives, cross-fitting, four feedback policies, repeated runs and joint scoring of the pooled candidates. Follow the [generator setup](generator.md#environment) for the original multi-GPU sampling backend. The recorded layout used four GPUs for initial training and two for each update. A different sampling backend can change the generated candidates.

With the reduced inputs already prepared in `data/`, run the full workflow in a new output directory.

```bash
python -m phoxrefiner.workflow --profile paper --public --runs runs/paper --execute
python benchmarks/report.py --runs runs/paper
```

See the [reproduction record](verification.md) for the screening thresholds, scoring differences near the decision boundary and the limits of these checks.
