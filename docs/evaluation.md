# Screening, feedback and evaluation

The [workflow](../src/phoxrefiner/workflow.py) prints a runnable plan for each profile. The examples below unpack one round. Use the core environment for chemistry and tables, and the ranker environment for inference. Copy the path variables from the same experiment. Do not combine a trial with another training seed's history.

## Screen frozen outputs

Use compact generator tasks, the matching raw predictions and the original pair directory. The full task format uses the source pair identifier to resolve only the group, reaction context and reference. The reduced bundle supplies the reaction context directly. Neither route passes measured outcomes to the ranker at candidate inference.

```bash
python -m phoxrefiner limits --train data/generator/train_compact.jsonl \
  --out runs/limits.json
python -m phoxrefiner screen --split test --tasks data/generator/test_compact.jsonl \
  --pair data/pair --raw runs/T0/test_raw.jsonl --out runs/test_screen
```

The default cutoffs come from [limits.json](../src/phoxrefiner/chemistry/limits.json). Pass `--limits runs/limits.json` for newly fitted cutoffs. The fit uses distinct, canonical **training target fragments** by edit type and rounds the linear P95 up. The attachment dummy contributes to neighbor degree. The branch count covers non-ring carbons of degree at least three. The longest carbon path counts atoms and excludes ring carbons.

| Site | Heavy atoms | Rotatable bonds | Longest carbon path | Branches | Stereocenters |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 15 | 1 | 3 | 2 | 0 |
| R2 | 15 | 1 | 3 | 2 | 0 |
| R1+R2 | 42 | 9 | 3 | 2 | 2 |
| R3 | 14 | 2 | 4 | 2 | 1 |

Each task must have exactly one sample at each zero-based draw index. Joint edits accept the joint tag or either component tag and require both dummy labels. The original fragment must reconstruct the canonical reference. Assembly checks the original cuts, attachment elements, edited scope, preserved tetrahedral parity, sanitization, supported bridge and 2-oxazoline ring. Repeated structures within the same task and unchanged ligands are excluded. The strict stereocenter check follows RDKit's `FindMolChiralCenters(includeUnassigned=True)` convention. This is a computational filter and does not establish chemical feasibility.

- `candidates.jsonl` contains only accepted natural edits for the requested protocol.
- `phosphorus.jsonl` contains a separate R/S review set for eligible R1 or R2 edits that break reference symmetry. Score it separately with the same ranker command. Neither configuration enters feedback or H.
- `audit.json` records draw counts, structural rejections, eligibility and the RDKit version.

## Score and count

Score each candidate with the frozen joint contrastive ranker (`--f`, primary) and the frozen pairwise ranker (`--d`). Both checkpoints in this example use training seed 42.

```bash
.venv-rankers/bin/python -m phoxrefiner.rankers score --data data/pair \
  --backbone models/bert_pretrained --f runs/F42/best.pt --d runs/D42/best.pt \
  --input runs/test_screen/candidates.jsonl --output runs/test_scored.jsonl
python -m phoxrefiner evaluate --tasks data/generator/test_compact.jsonl \
  --screen runs/test_screen --scored runs/test_scored.jsonl --out runs/test_metrics
```

`evaluate` checks that the scored rows cover the same eligible UIDs and structural metadata. After deduplicating isomeric SMILES within each task, H counts candidates that the primary ranker prefers to the reference (**p_F > 0.5**). `both` counts candidates for which the primary and pairwise probabilities (`p_f` and `p_d`) both exceed 0.5. `covered` counts tasks with at least one candidate preferred by the primary ranker. `distinct_preferred` deduplicates the preferred ligands across the entire evaluation. The mean uses every test task, including tasks without a valid candidate. Test groups and task IDs remain fixed across rounds.

## Build the next training set

```bash
python -m phoxrefiner screen --split train --t0-extra --tasks data/generator/train_compact.jsonl \
  --pair data/pair --raw runs/T0/train_raw.jsonl --out runs/train_screen
.venv-rankers/bin/python -m phoxrefiner.rankers score --data data/pair \
  --backbone models/bert_pretrained --f runs/F42/best.pt --d runs/D42/best.pt \
  --input runs/train_screen/candidates.jsonl --output runs/train_scored.jsonl
python -m phoxrefiner pool --tasks data/generator/train_compact.jsonl --pair data/pair \
  --scored runs/train_scored.jsonl --out runs/pool.jsonl
python -m phoxrefiner select --pool runs/pool.jsonl --arm Risk-Ensemble \
  --budget 950 --out runs/feedback.jsonl
```

Use `--t0-extra` only for the augmented initial training pool. In later rounds omit it and pass `--history` with the previous pool to `pool`. The pool key combines sorted reaction context, canonical reference, edit unit and canonical candidate. Older representatives persist. Among new duplicates, keep the smallest candidate UID. The UID is a 24-hex SHA-256 prefix of task ID, newline and assembled isomeric SMILES. Sorting by UID fixes the tie order. The portable workflow re-scores current strict candidates before merging. The historical batch sometimes scored only new representatives. Check numerical ties when comparing runs.

Greedy selection maximizes `0.8 p_F − 0.2 max_similarity`, starting at zero similarity. Use 1,024-bit Morgan fingerprints of radius 2 and Tanimoto similarity. There is no hard score cutoff for selection. Baseline, Risk and Risk-Ensemble use the same rule. Let z be the joint contrastive ranker's logit (`z_f`) and u the pairwise ranker's logit (`z_d`). Risk uses −|z| and Risk-Ensemble uses −sign(z)(z+u)/2. Rank the full current pool with average ties, scale ranks to [0, 1], then normalize `1 − 0.5 q` to mean one among selected edits. Baseline weights are one. Combine 950 edits with the original 4,989 examples. Use the preceding best adapter and only the latest selection for each update.

For the first-round complexity ablation use `--no-complexity` on both training `screen` and `pool`. Keep the test gate unchanged. For Penalty run the three folds in the [ranker guide](rankers.md), fit the training error model with `fit-penalty`, request `--views` when scoring train candidates and pass the resulting model to `select --arm Penalty --model ...`. Penalty subtracts 0.1 times the full-pool adjusted risk percentile at selection and uses unit training weights. Print the exact commands with `python -m phoxrefiner.workflow --profile paper --only penalty t0 t1`.

## Historical replay and uncertainty

```bash
python -m phoxrefiner replay --split pair --pairs data/pair/test.jsonl \
  --f runs/F42/test_predictions.jsonl --d runs/D42/test_predictions.jsonl \
  --out runs/replay42.json
```

Pair orientation uses the low bit of the first SHA-256 byte of the reaction ID and sorted canonical structures joined by vertical bars. On family holdout the unseen ligand is the candidate. The selection budget is the nearest integer to `N × 950 / pool_size` with 1,668 as default. Use 2,093 or 2,311 for the additional fractions. Outcomes enter after selection. The report includes the weight share of wins and weighted mean change in absolute ee in percentage points. The fixed-reference variant renormalizes each group of at least two selected edits. For family holdout, match the joint contrastive and pairwise rankers by training seed (42, 43 or 44) and average the three reports. Penalty replay is restricted to pair completion.

`compare` accepts one `--left` and one `--right` list of per-task files per round. Match seeds in the same order. The method sums paired differences across seeds within reaction, uses exact two-sided group sign flips and applies Holm correction across the supplied rounds. It bootstraps 10,000 grouped samples, scaling effects to the original task count. The joint scoring stage combines 13 strict candidate sets from the shared initial round and three feedback rounds for each of four seed-42 branches. It scores the union once and maps one score per UID back to each set. Keep joint and original batch counts separate.
