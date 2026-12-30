# Reaction-conditioned rankers

The pairwise, mean contrastive and joint contrastive rankers learn from the same directed comparisons. Feedback uses two frozen models trained with seed 42. The joint contrastive ranker provides the primary score, and Risk-Ensemble also uses the pairwise ranker's score. A positive logit favors the candidate. The output is a model preference and has no units of ee.

## Environment and backbone

Use a separate CPython 3.11 environment. The archived ranker features use RDKit 2022.09.5. The structure-screening environment uses a different version. The commands below assume the repository root and a POSIX shell. A single GPU is recommended for training. CPU inference is supported with `--device cpu`.

```bash
python3.11 -m venv .venv-rankers
. .venv-rankers/bin/activate
python -m pip install -r requirements/rankers.txt
python -m pip install -e . --no-deps
```

The original runs used PyTorch 2.4.0 with CUDA 12.1. If needed, install the appropriate PyTorch wheel for your system before the requirements file. This package implements GINE using PyTorch operations directly.

Obtain an authorized local copy of [RXNFP's pretrained Reaction-BERT](https://github.com/rxn4chemistry/rxnfp/tree/6fd48f4927c2178555cc5d71dbfb225fb178f43c/rxnfp/models/transformers/bert_pretrained). The original revision contains `vocab.txt`, `config.json` and `pytorch_model.bin`. Choose `bert_pretrained`. The other RXNFP directories contain different models. The converter verifies all three files and exports the state dictionary to safetensors in a **new** directory. No source files are changed.

```bash
git clone https://github.com/rxn4chemistry/rxnfp.git vendor/rxnfp
git -C vendor/rxnfp checkout --detach 6fd48f4927c2178555cc5d71dbfb225fb178f43c
python -m phoxrefiner.rankers prepare-backbone \
  --input vendor/rxnfp/rxnfp/models/transformers/bert_pretrained \
  --output models/bert_pretrained
```

Keep third-party assets out of the publication archive. An already converted local checkpoint may be used directly if the directory also contains the matching vocabulary and config. The reference `model.safetensors` SHA-256 is `222181c973cc69d179748ca13bd267bddea2db4bc8ff15b81e58453459297e5c`. The exact input hashes are in [backbone.py](../src/phoxrefiner/rankers/backbone.py).

## Train and select

Prepare the pair or holdout data first. Each input directory contains `train.jsonl`, `val.jsonl` and `test.jsonl`. Each row has a unique `pair_uid`, `group_id`, `context`, `ref_point_uid`, `cand_point_uid`, `ref_ligand_smiles`, `cand_ligand_smiles`, `ee_ref`, `ee_cand`, `delta_ee` and `label`. Orient the higher measured absolute ee as the candidate (`label=1`, gap at least five percentage points). The family holdout adds `heldout_side` and `heldout_key` on validation and test rows. Use the same fixed split for seeds 42, 43 and 44.

Train the two feedback rankers on the pair-completion split. The `--arm` argument selects the ranker, and the output directory name combines its code with the training seed.

```bash
for arm in D F; do
  PYTHONHASHSEED=42 python -m phoxrefiner.rankers train \
    --data data/pair --backbone models/bert_pretrained \
    --arm "$arm" --seed 42 --output "runs/${arm}42"
done
```

For the full comparison run the following in a fresh output tree. Each command trains a new model from RXNFP. The family holdout checkpoints are used only for evaluation and historical replay.

```bash
for split in pair holdout; do
  for arm in D E F; do
    for seed in 42 43 44; do
      PYTHONHASHSEED="$seed" python -m phoxrefiner.rankers train \
        --data "data/$split" --backbone models/bert_pretrained \
        --arm "$arm" --seed "$seed" --output "runs/comparison/$split/$arm$seed"
    done
  done
done
```

Every run records training and validation digests, software versions, the order of training batches and the auxiliary draw digest. The model sees the original stereochemical ligand strings. A case-sensitive SMILES tokenizer and the sorted reaction-condition tokens from training build the RXNFP input vocabulary. The condition text contains both substrates, product, metal precursor, solvent, temperature, and metal/ligand equivalents parsed from percentage loadings. Missing or unparsed loadings use missing-field tokens. Measurements and candidate identities are excluded from this text. The graph branch uses four GINE layers, 256-dimensional states, 10 normalized descriptors and 2,048 Morgan fingerprint bits at radius two. The scale starts at 10 and is capped at 20.

All three rankers use weighted binary cross entropy and a dot-product hinge loss.

| Ranker | `--arm` | Additional loss |
| --- | --- | --- |
| Pairwise ranker | `D` | None |
| Mean contrastive ranker | `E` | Mean softplus over observed competitors per positive |
| Joint contrastive ranker (primary) | `F` | Joint log-sum-exp over observed competitors and a zero term |

Both contrastive rankers weight the additional loss by 0.1. They sample groups uniformly, then up to four positives and four negatives without replacement within a draw. An observed absolute ee of at least 80 designates positives. If the group lacks such a point, only the highest-ranked point is positive. The mask uses **only direct training comparisons**, excluding all unobserved combinations. A positive without an observed competitor is omitted from the mean. An empty draw contributes zero. The final short batch follows the original two-stream sampling weights.

| Protocol | Train / validation / evaluation | Eligible groups | Direct auxiliary edges | Draws per epoch |
| --- | --- | ---: | ---: | ---: |
| Pair completion | 5,262 / 658 / 658 | 338 | 2,588 | 2,632 |
| Family holdout | 4,241 / 959 / 980 | 292 | 2,178 | 2,121 |
| Cross fitting, folds 1–3 | 3,508 / 658 / 1,754 | 308 / 310 / 301 | 1,745 / 1,767 / 1,684 | 1,754 |

AdamW uses learning rates 2e−5 for RXNFP and 1e−3 for the rest, weight decay 1e−4 and gradient clipping at 1. Batches contain 64 training or 128 evaluation comparisons. The scheduler halves the learning rate on a validation loss plateau with patience 4. Training ends after at most 30 epochs or five consecutive epochs without improvement. Checkpoint ordering uses validation group-macro accuracy, then lower validation loss, then the earliest epoch. Validation uses unweighted BCE and a hinge on the **unscaled bilinear gap**. The main training hinge uses the **dot-product gap**. Both use margin 0.1 and coefficient 0.05.

## Evaluate measured comparisons

Training restores `best.pt` before reading test rows. The run directory contains `run_config.json`, `curve.jsonl`, `selection.json`, `val_pairs_best.jsonl`, `test_predictions.jsonl` and `test_metrics.json`. The prediction file preserves identifiers, direction, unscaled scores `s_ref` and `s_cand`, scaled `logit`, `preference`, per-row `bce` and `strict_correct`. A tie counts as an error. A reaction group's contribution to the macro accuracy is its mean strict accuracy, independent of group size.

```bash
# Recompute statistics from the saved decisions without loading a model.
python -m phoxrefiner.rankers metrics --input runs/F42/test_predictions.jsonl

# Re-run inference on measured pairs with the selected model.
python -m phoxrefiner.rankers evaluate --data data/pair \
  --backbone models/bert_pretrained --checkpoint runs/F42/best.pt \
  --split test --device cpu --output runs/recheck-F42
```

Use `--views` when evaluating the joint contrastive ranker to add the four risk features for historical replay. For the historical numbers prefer the predictions saved immediately after selection. CPU/GPU kernels, batch order and software versions can affect comparisons close to zero. In a CPU check with the original seed-42 checkpoints, the pairwise and joint contrastive rankers each differed from the archived GPU decisions on one of 658 pair-completion comparisons. The affected logits were within 4e−7 of zero. The joint contrastive ranker matched all 980 archived family-holdout decisions. These checks reused trained weights and do not establish equality after retraining.

## Score generated candidates

Pass one JSON object per row with `candidate_uid`, `group_id`, `context`, `reference_ligand_smiles` and `candidate_ligand_smiles`. The full reaction context uses the same keys as the training pairs. The output preserves all input columns. The joint contrastive ranker (`--f`) adds `z_f`, `p_f` and `margin_f`. Supplying the pairwise ranker (`--d`) also adds `z_d`, `p_d` and `margin_d`. A margin here is the **unscaled** bilinear score difference. The logit equals the learned scale times this margin. No candidate ee is required.

```bash
python -m phoxrefiner.rankers score --data data/pair \
  --backbone models/bert_pretrained --f runs/F42/best.pt --d runs/D42/best.pt \
  --input candidates.jsonl --output scored.jsonl
```

The frozen checkpoints must use the same training rows as `--data`, which reconstructs the condition vocabulary. Reuse both checkpoints through all rounds. Generate test candidates in a separate file from training feedback.

## Cross fitting for Penalty

The Penalty ablation requires three additional fits of the joint contrastive ranker with seed 42, one per fold. Each run sorts only the original training pairs by UID, shuffles with seed 42 and holds out every third row starting at its fold offset. The other two folds supply direct edges and condition tokens. The original validation set selects the epoch. These runs never open `test.jsonl`.

```bash
for fold in 1 2 3; do
  PYTHONHASHSEED=42 python -m phoxrefiner.rankers train \
    --arm F --seed 42 --fold "$fold" --data data/pair \
    --backbone models/bert_pretrained --output "runs/fold$fold"
done
```

Each run writes `heldout_predictions.jsonl`, `heldout_metrics.json` and `features.jsonl`. Fit the error model on the three disjoint `features.jsonl` files. Pass `--views` to the candidate scoring command for Penalty. Each pair gets ten alternative stereochemically equivalent SMILES views on CPU. A difference at most 1e−5 from the same-device original is treated as numerical noise and replaced with the primary margin. The output fields are `abs_margin`, `aligned_mean`, `margin_std` and `agreement`. The last three describe the ten views relative to the primary direction. A molecule with fewer than ten verified alternatives raises an error. The other feedback arms do not need these extra computations.

## CPU baselines

The classical comparisons use a separate environment with RDKit 2024.09.6 and precomputed splits from the data step. Use a Linux environment for the pinned CPU-only XGBoost wheel. Set `--methods LR RF` to omit XGBoost. Each method defaults to seeds 42, 43 and 44.

```bash
python3.11 -m venv .venv-classic
. .venv-classic/bin/activate
python -m pip install -r requirements/classic.txt
python -m pip install -e . --no-deps
for split in pair holdout; do
  python -m phoxrefiner.rankers classic --data "data/$split" --output "runs/classic/$split"
done
```

LR combines signed differences of chiral ligand fingerprints with interactions between each active bit and each of seven reaction fields. RF and XGBoost concatenate signed differences with reaction-side fingerprints and one-hot conditions. All three fit both directions of each training pair, weighted by the clipped absolute ee gap divided by 20. Prediction averages the forward probability and the complement of the reversed probability. Each method and seed has separate validation and test predictions and metrics. The file `test_summary.json` gives the mean and sample standard deviation across seeds. The saved CPU predictions contain `preference` probabilities. The `metrics` command accepts these files too.
