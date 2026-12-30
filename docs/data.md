# Data preparation and split checks

The experimental records, curated edit tasks and historical group assignments are not public. See [data access](../README.md#data-access) to submit a request for individual review. Approval is not guaranteed. The examples below assume you already have authorized local inputs and are using a POSIX shell from the repository root.

The `--public` flag selects the reduced input format. Both input formats contain restricted research data. The commands read and write local files only.

## Choose an input set

| Available material | What it enables |
| --- | --- |
| Reduced bundle with four JSONL files | Rebuild both ranker protocols and all generator inputs with private metadata removed |
| Original group811 release with nine JSONL files | Rebuild the nine original model inputs byte for byte or stage a reduced bundle |
| Raw measurement JSON and the original group map | Independently audit the cleaning and rebuild both ranker protocols |
| Repository alone | Run the data tests using artificial examples on CPU |

Use Python 3.11 and RDKit 2024.09.6 for the first two routes. From a fresh environment run

```bash
python -m pip install -r requirements/data.txt
export PYTHONPATH="$PWD/src"
```

To test without private files, install `pytest` and run `python -m pytest -q tests/test_data.py`. The tests cover duplicate handling, group and prompt leakage, held-out endpoints, corruption checks, the reduced schema and overwrite protection.

### Reduced bundle

Set `BUNDLE` to the directory containing `comparisons.jsonl`, `train_tasks.jsonl`, `val_tasks.jsonl` and `test_tasks.jsonl`. The comparison pool has 6,578 directed comparisons, ordered by pair ID. Tasks already include the compact instruction. Rebuild using a fresh output directory.

```bash
python -m phoxrefiner.data prepare --public --source "$BUNDLE" --out data --paper
python -m phoxrefiner.data audit --public --root data --paper
```

The ranker files have the original SHA-256 digests. The three generator files have their own fixed digests because their metadata is reduced. The system and user prompts, training and validation targets, edit sites, task IDs, reaction groups, cut bonds and row order remain unchanged. To score an assembled proposal, use the reaction fields in `meta.context`. The reduced test files omit the target fragment, candidate structure, outcome, source pair identifier and source provenance.

### Original group811 release

Set `RELEASE` to the source directory named `ligand_fragment_group811_20261117`. Only these files are read by `prepare`.

```text
upstream/
  point_train.jsonl     point_val.jsonl     point_test.jsonl
  pair_train.jsonl      pair_val.jsonl      pair_test.jsonl
training/
  train_full_with_provenance.jsonl
  val_full_with_provenance.jsonl
  test_questions_with_provenance.jsonl
```

```bash
python -m phoxrefiner.data prepare --source "$RELEASE" --out data --paper
python -m phoxrefiner.data audit --root data --paper
```

Append `--dry-run` to `prepare` to check all output digests in memory. The regular command refuses existing output subdirectories. Each new directory has a `manifest.json` containing counts, file digests and the RDKit version. `audit` recomputes the split assignments from the comparison pool, verifies row order and checks existing manifests. `--paper` additionally checks the chosen schema against fixed journal file digests in [prepare.py](../src/phoxrefiner/data/prepare.py). For a different dataset omit `--paper`. A different split seed must be passed to both commands.

**Keep original outputs private.** The full generator metadata contains historical outcomes and reference answers even on test tasks. Only the system and human turns enter inference. The generator module builds prompts from those two turns and uses a separate metadata allowlist. Do not feed whole JSON objects to a language model.

### Preparing a reduced bundle locally

Authorized data owners can prepare a reduced bundle for local use. Choose an unused private directory outside the code checkout as `BUNDLE`.

```bash
python -m phoxrefiner.data export --source "$RELEASE" --out "$BUNDLE" --dry-run
python -m phoxrefiner.data export --source "$RELEASE" --out "$BUNDLE"
python -m phoxrefiner.data prepare --public --source "$BUNDLE" --paper --dry-run
```

`export` first verifies all nine original file digests. It projects each row onto a fixed set of fields, rebuilds the splits in memory, verifies all nine output digests for the reduced schema and compares counts and site distributions before writing. It excludes unused observations, source record lists, filenames, original pair links in generator tasks, candidate cuts, test targets and raw provenance. The four files still contain chemical structures, prompts and measured absolute ee. This command only writes locally. It grants no data license and performs no upload.

## What the commands reproduce

| Output | Train | Validation | Test | Evaluation unit |
| --- | ---: | ---: | ---: | --- |
| `data/pair/{train,val,test}.jsonl` | 5,262 | 658 | 658 | Observation pair |
| `data/holdout/{train,val,test}.jsonl` | 4,241 | 959 | 980 | Pair with one unseen connectivity family at validation and test |
| `data/generator/{train,val,test}_compact.jsonl` | 4,989 | 624 | 624 | Edit task |
| Generator reaction groups | 130 | 91 | 95 | Disjoint between splits |
| Generator distinct prompts | 1,204 | 295 | 296 | System plus human text |

**Pair completion.** The upstream files contain 4,967 curated observations. Exactly 2,250 contribute to the 6,578 comparisons in 405 groups. Each row uses the lower absolute ee as reference and the higher as candidate, with a minimum gap of 5 percentage points. The importer checks group, context, provenance, label and magnitude against each endpoint and rejects augmented or repeated edges. A shuffled spanning forest contributes 1,845 mandatory training edges. Seed 42 assigns the remaining edges to complete the 80/10/10 split. Validation and test observations all occur in training, while undirected ligand pairs within each reaction remain unique. The 658 test pairs span 143 reaction groups.

**Family holdout.** The code pools the same direct comparisons and derives non-isomeric canonical SMILES keys. It shuffles the 441 sorted keys with seed 42, reserving 44 each for validation and test. It retains stereochemistry in model inputs. It removes 309 comparisons with two held-out endpoints and 89 with no observed training partner in that reaction. The test set spans 121 reaction groups and 41 represented held-out families. Each evaluation row records the unseen end as `heldout_side` and its connectivity key as `heldout_key`.

**Generation.** The starting inputs are the curated edit units with their original reaction-group assignment, fragments and cut indices. The release imports these annotations. Rebuilding them from a raw reaction table alone would also require the curated scaffold decomposition maps and edit-unit decisions. During preparation, source pairs are checked across the full comparison pool because generator and ranker splits serve different purposes. All 95 generator test groups occur in pair-completion training. These tests measure generation for held-out generator reactions with a ranker familiar with those reactions.

A generator row has `conversations` and `meta`. Training and validation use `system`, `human` and `gpt` turns. Test rows contain only `system` and `human`. The original joint edit has `unit_id=R1+R2` and `masked_site=R1`. The supervised answer starts with `R1: `. Feedback rows use the edit unit prefix. The preparation step appends the compact instruction once. [Generator training](generator.md) removes that suffix for stages using the original prompt. Repeated prompts with different task IDs count separately in the 624-task, 16-draw protocol.

Use [the ranker guide](rankers.md) for training the three ligand ranking models and [the generator guide](generator.md) for SFT and sampling.

## Optional audit from raw experimental records

Use a separate environment with `rdkit==2026.3.2` for this step. Different RDKit releases can change directional bond notation, metal-containing substrate strings and observation IDs. The supplied pair-release pathway preserves those strings. Set `RAW` to `merged.json` and use the historical assignment under `version/` in the original release.

```bash
python -m phoxrefiner.data pair --raw "$RAW" \
  --assignment "$RELEASE/version/group_assignment_old.json" \
  --out audit-data/pair --paper
python -m phoxrefiner.data holdout --pair audit-data/pair \
  --out audit-data/holdout --paper
```

The raw file is a JSON array. Each record supplies `id`, `ligand.smiles`, `substrates[].smiles`, `product.smiles`, `metal.type`, `metal.loading`, `conditions.solvent`, `conditions.temperature` and `outcome.ee` in percentage points. The historical identifier uses sorted distinct substrate strings, product, metal, loading, normalized solvent and temperature floored to a 10 °C bin. The assignment preserves historical eligibility and ID construction. Ranker partitions are drawn later. For a custom collection, omit `--assignment` and `--paper`. Keep identifiers unique and supply enough within-group edges for both evaluation partitions.

The audited inputs contain 6,760 raw rows in 5,706 reaction–ligand units. The cleaner excludes 1,262 rows from 406 units with conflicting absolute ee, 266 outside the frozen assignment and 71 unusable rows. It collapses 194 extra duplicate rows. The remaining 4,967 observations yield 6,578 direct comparisons. Derived outputs exclude conflicting outcomes, and no augmented comparison enters the split.
