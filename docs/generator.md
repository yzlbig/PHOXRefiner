# Generator training and sampling

The generator writes one site-prefixed fragment per draw. Structural screening and scoring by the joint contrastive and pairwise rankers follow generation. Keep train-pool generation separate from evaluation. Use the generator split even when a source pair has a different ranker split.

## Environment

Use a dedicated Linux environment with Python 3.11, BF16-capable CUDA GPUs and a local copy of [the pretrained generator](https://huggingface.co/weidawang/Chem-R-8B). Obtain the model separately under its applicable terms. Start from the repository root. The archived environment used PyTorch 2.4.0+cu121. A compatible GPU driver and PyTorch build are required.

```bash
python -m venv .venv-generator
source .venv-generator/bin/activate
python -m pip install -r requirements/generator.txt
export PYTHONPATH="$PWD/src"
export MODEL="$PWD/models/Chem-R-8B"
export DATA="$PWD/data/generator"
```

By default, sampling uses Transformers on a single GPU with a merged LoRA model in memory. Expect different sampled outputs across backends. Both backends need host memory for the merge.

To follow the archived sampling setup, use the command below in the generator environment and add `--engine vllm --gpus 2` to each **sample** command. vLLM uses a temporary merged model and needs about 16 GB of free space in the output directory in addition to the output files. Its historical dependency `pyairports` requires a source build. A wheels-only environment should use the default Transformers path.

```bash
python -m pip install -r requirements/generator.txt 'vllm==0.6.1' 'outlines==0.0.46'
```

## Validate the budget without a GPU

Start with the three compact JSONL files from the data preparation step. Dry runs only use Python's standard library. They check task structure, split membership and feedback weights where applicable. They do not load a tokenizer or test model availability.

```bash
python -m phoxrefiner.generator train --dry-run --gpus 4 \
  --train "$DATA/train_compact.jsonl" --val "$DATA/val_compact.jsonl"
python -m phoxrefiner.generator sample --dry-run --tasks "$DATA/train_compact.jsonl" \
  --original-prompt --min-per-prompt 50
python -m phoxrefiner.generator sample --dry-run --tasks "$DATA/test_compact.jsonl"
python -m unittest discover -s tests -p test_generator.py
```

The unit tests include a CPU-only gradient check with a randomly initialized miniature model. It runs when the generator dependencies are installed and requires no checkpoint.

| Stage | System instruction | Expected rows or draws |
| --- | --- | ---: |
| Initial training and validation | Original, short | 4,989 / 624 |
| Initial training pool | Original, short | 79,824 + 13,960 |
| Training and validation in feedback rounds 1–3 | Compact | 5,939 / 624 |
| Generation for the next training pool after rounds 1 and 2 | Compact | 79,824 |
| Evaluation before and after each update | Compact | 9,984 per evaluation |

The compact files append one known rule to the system message. The loader removes that suffix for initial training and for sampling the initial training pool. All evaluations use the compact instruction, including the one before the first update. Training and evaluation use different renderers. SFT follows the single-turn Llama 3 template, while sampling calls the original tokenizer's chat template with an assistant prefix. At generation time the code keeps just the system and human turns and a fixed set of assembly fields. It excludes answers and measured outcomes.

## Train the initial generator and sample fragments

Use a fresh output directory. `--gpus` chooses the worker count for training or tensor parallelism for vLLM. The CLI launches distributed training internally. Use `CUDA_VISIBLE_DEVICES` to select cards, and set `--gpus 1` to trade throughput for lower hardware requirements.

```bash
python -m phoxrefiner.generator train --model "$MODEL" --seed 42 --gpus 4 \
  --train "$DATA/train_compact.jsonl" --val "$DATA/val_compact.jsonl" --out runs/T0
python -m phoxrefiner.generator sample --model "$MODEL" --adapter runs/T0/adapter \
  --tasks "$DATA/test_compact.jsonl" --out runs/T0/test_raw.jsonl
python -m phoxrefiner.generator sample --model "$MODEL" --adapter runs/T0/adapter \
  --tasks "$DATA/train_compact.jsonl" --original-prompt --min-per-prompt 50 \
  --out runs/T0/train_raw.jsonl
```

The primary budget is **16 draws per task** with temperature 0.7, top-p 0.9, up to 1,024 new tokens and a 2,048-token vLLM window. The historical engine seed was 0. Keep this fixed when changing training seeds. Each JSONL record includes `case_uid`, `group_id`, zero-based `sample_id`, `raw_output`, the rendered prompt, filtered metadata and the two input turns. The sidecar `*.meta.json` records settings, counts and SHA-256 hashes.

**Historical initial pool.** After the 16 draws per task, the archived workflow topped up 652 of 1,204 distinct training prompts to at least 50 draws across all task IDs with identical prompts. A new engine used seed 42. The extra counts were 34 × 291, 18 × 209 and 2 × 152, giving 93,784 training draws in total. `--min-per-prompt 50` reproduces this budget, attaching extra draws to the first matching training task with sample IDs starting at 16. Omit this option for the uniform 16-draw protocol. Keep these variants separate in reports. The additional draws never enter the test set. For adapters produced here, `train.json` identifies the initial adapter and enables the short instruction on the training split automatically. Supply `--original-prompt` explicitly for an external initial adapter.

## Update one branch

Screen the **training** draws, score with frozen rankers, update that branch's cumulative pool and select feedback. Use the screening flag `--t0-extra` only for the supplemented initial training draws. Each selected JSONL row must have `case_uid` matching a training `meta.unit_uid`, a matching `unit_id`, a single `fragment` string without its prefix, and a finite positive `weight`. Feedback weights must average one across the selected set. Keep the selector's output order. The loader rebuilds the prompt from the training task and adds the answer `<unit_id>: <fragment>`. For joint edits this produces `R1+R2:` in feedback, while the original supervised examples retain their historical `R1:` prefix.

```bash
export BRANCH=runs/seed42/Risk-Ensemble
export FEEDBACK="$BRANCH/feedback1.jsonl"
python -m phoxrefiner.generator train --gpus 2 --model "$MODEL" --seed 42 \
  --train "$DATA/train_compact.jsonl" --val "$DATA/val_compact.jsonl" \
  --feedback "$FEEDBACK" --adapter runs/T0/adapter --out "$BRANCH/T1"
python -m phoxrefiner.generator sample --model "$MODEL" \
  --adapter "$BRANCH/T1/adapter" --tasks "$DATA/test_compact.jsonl" \
  --out "$BRANCH/T1/test_raw.jsonl"
python -m phoxrefiner.generator sample --model "$MODEL" \
  --adapter "$BRANCH/T1/adapter" --tasks "$DATA/train_compact.jsonl" \
  --out "$BRANCH/T1/train_raw.jsonl"
```

Repeat for the second and third updates using each branch's own previous best adapter, an updated selection from its history and the same original 4,989 rows. Do not append older feedback files to the current selection. After the third update, sample only the test tasks. Baseline, Risk and Risk-Ensemble share the initial selected examples. Penalty changes the selection and keeps unit weights. All four policies start from the same initial adapter. Compare generator training seeds 42, 43 and 44 for Baseline and Risk-Ensemble, with each seed also controlling data order. Keep evaluation and training-pool sampling seeds fixed.

## Training details and checks

The portable implementation uses Transformers and PEFT directly. The experiment used LLaMA-Factory. The training defaults live in [training.py](../src/phoxrefiner/generator/training.py). They use LoRA rank 16, scale 16, dropout 0.05 on all seven attention and MLP projection types, BF16, AdamW, learning rate 2e-5, cosine schedule, warm-up ratio 0.03, three epochs and effective batch 32. The original layout used four GPUs with eight accumulation steps for initial training and two GPUs with sixteen for later rounds. Evaluation runs every 100 steps on the unweighted validation split. `adapter/` contains the selected model with lowest validation loss and `train.json` records lineage and step counts. Initial training ran 468 steps and selected step 400. Each update ran 558 steps.

SFT masks the prompt and supervises the response including its end-of-turn token. Initial training uses the trainer's default target-token normalization. For each later round the microbatch contains one response. Its mean target-token cross-entropy is multiplied by the example weight before gradient accumulation. Original supervised rows retain weight one. The trainer starts a new optimizer for each round and continues the existing adapter.

In a read-only comparison with the archived inputs, all 6,563 training and validation token/label hashes for the first update matched. Rendered prompts matched the 79,824 primary draws for the initial training pool and the 9,984 baseline test draws after the first update. A small randomly initialized model confirmed both gradient scaling and unweighted validation. These checks cover preprocessing and the objective. The portable pipeline has not repeated full 8B training or generation. GPU layout, library versions, numerical kernels and sampling order can change trajectories.
