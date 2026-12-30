"""Frozen-adapter sampling. Only prompts reach the model."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import tempfile
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

from .records import check_tasks, file_hash, question, read_rows


def plan_samples(rows, draws, minimum=0, original=False):
    check_tasks(rows)
    splits = {r["meta"].get("split") for r in rows}
    if len(splits) != 1:
        raise ValueError("Sample one generator split per file")
    if (original or minimum) and splits != {"train"}:
        raise ValueError("Short prompts and supplemental draws apply only to training tasks")
    if draws < 1 or minimum < 0:
        raise ValueError("Use positive draws and a nonnegative minimum")
    tasks = [question(r, original) for r in rows]
    # A task can occur multiple times with different unit IDs. The main budget
    # applies to *each ID*. Supplemental draws pool identical prompts only.
    groups = defaultdict(list)
    for i, task in enumerate(tasks):
        key = tuple(t["value"].strip() for t in task["conversations"])
        groups[key].append(i)
    extra = defaultdict(list)
    for ids in groups.values():
        deficit = minimum - draws * len(ids)
        if deficit > 0:
            extra[deficit].append(ids[0])
    return tasks, len(groups), dict(sorted(extra.items(), reverse=True))


def render(tokenizer, task):
    if not tokenizer.chat_template:
        raise ValueError("The Chem-R-8B chat template is required for generation")
    messages = [
        {"role": role, "content": turn["value"]}
        for role, turn in zip(("system", "user"), task["conversations"])
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def write_batches(path, tasks, prompts, requests, offset, generate):
    """Validate the generation budget before publishing the output."""
    with path.open("a", encoding="utf-8") as stream:
        for n, ids in requests.items():
            for start in range(0, len(ids), 4):
                batch = ids[start : start + 4]
                outputs = generate([prompts[i] for i in batch], n)
                if len(outputs) != len(batch):
                    raise RuntimeError("Missing generator responses")
                for i, answers in zip(batch, outputs):
                    if len(answers) != n or not all(isinstance(s, str) for s in answers):
                        raise RuntimeError(f"Expected {n} string responses per task")
                    task = tasks[i]
                    meta = task["meta"]
                    for j, answer in enumerate(answers, offset):
                        row = dict(
                            task,
                            case_uid=meta["unit_uid"],
                            group_id=meta["group_id"],
                            prompt=prompts[i],
                            sample_id=j,
                            sample_idx=j,
                            raw_output=answer,
                        )
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()


def _vllm_worker(merged, gpus, seed, *write_args):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(merged),
        tensor_parallel_size=gpus,
        gpu_memory_utilization=0.9,
        max_model_len=2048,
        seed=seed,
        dtype="auto",
    )

    def generate(batch, n):
        params = SamplingParams(n=n, temperature=0.7, top_p=0.9, max_tokens=1024)
        results = engine.generate(batch, params, use_tqdm=False)
        return [[choice.text for choice in result.outputs] for result in results]

    write_batches(*write_args, generate)


def _transformers_generate(model, tokenizer):
    import torch

    @torch.inference_mode()
    def generate(batch, n):
        outputs = []
        for prompt in batch:
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
                model.device
            )
            # Limit KV-cache usage in the portable backend.
            replies = []
            for j in range(0, n, 4):
                tokens = model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    top_k=0,
                    num_return_sequences=min(4, n - j),
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
                new_tokens = tokens[:, inputs.input_ids.shape[1] :]
                replies.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
            outputs.append(replies)
        return outputs

    return generate


def sample(args):
    if args.engine is None:
        args.engine = "transformers" if args.gpus == 1 else "vllm"
    if args.gpus < 1 or (args.engine == "transformers" and args.gpus != 1):
        raise ValueError("Set --gpus 1 for Transformers or a positive GPU count for vLLM")
    rows = read_rows(args.tasks)
    original = args.original_prompt
    stage = None
    if args.adapter:
        manifest = args.adapter.parent / "train.json"
        if manifest.is_file() and args.adapter.name == "adapter":
            stage = json.loads(manifest.read_text(encoding="utf-8"))["stage"]
            if stage == "T0" and rows[0]["meta"].get("split") == "train":
                original = True
    if stage == "reflow" and (original or args.min_per_prompt):
        raise ValueError("Reflow adapters use the compact prompt and fixed task budget")
    tasks, unique, extra = plan_samples(rows, args.draws, args.min_per_prompt, original)
    plan = {
        "tasks": len(tasks),
        "distinct_prompts": unique,
        "original_prompt": original,
        "draws": args.draws,
        "engine": args.engine,
        "gpus": args.gpus,
        "seed": args.seed,
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 1024,
        "max_model_len": 2048,
        "supplemental_seed": 42 if extra else None,
        "supplemental_draws": sum(n * len(ids) for n, ids in extra.items()),
    }
    plan["total_draws"] = len(tasks) * args.draws + plan["supplemental_draws"]
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if not (args.adapter and args.model and args.out):
        raise ValueError("Sampling requires --model, --adapter and --out")
    if args.engine == "vllm" and not find_spec("vllm"):
        raise RuntimeError(
            "Install the optional vLLM dependencies or use --engine transformers --gpus 1"
        )
    out = args.out
    sidecar = out.with_name(out.name + ".meta.json")
    if out.exists() or sidecar.exists():
        raise FileExistsError(f"Use a fresh output path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="phox-sample-") as tmp:
        raw = Path(tmp) / "raw.jsonl"
        generate(args, tasks, extra, raw)
        with raw.open("rb") as f:
            if sum(1 for _ in f) != plan["total_draws"]:
                raise RuntimeError("Incomplete sampling run")
        plan.update(
            output_sha256=file_hash(raw),
            tasks_sha256=file_hash(args.tasks),
            adapter_sha256=file_hash(args.adapter / "adapter_model.safetensors"),
        )
        # Both files are on the same volume. Do not replace any previous run.
        os.link(raw, out)
        with sidecar.open("x", encoding="utf-8") as f:
            json.dump(plan, f, indent=2)


def generate(args, tasks, extra, raw):
    import peft
    import torch
    import transformers

    if torch.cuda.device_count() < args.gpus or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Sampling requires {args.gpus} visible BF16-capable CUDA GPU(s)")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = [render(tokenizer, task) for task in tasks]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    model = peft.PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    passes = [(args.seed, {args.draws: list(range(len(tasks)))}, 0)]
    if extra:
        passes.append((42, extra, args.draws))
    if args.engine == "transformers":
        model.to("cuda").eval()
        for seed, requests, offset in passes:
            transformers.set_seed(seed)
            write_batches(
                raw, tasks, prompts, requests, offset, _transformers_generate(model, tokenizer)
            )
    else:
        # The original sampler started a fresh vLLM engine for the extra draws.
        merged = raw.parent / "merged"
        model.save_pretrained(merged, max_shard_size="4GB", safe_serialization=True)
        tokenizer.save_pretrained(merged)
        del model
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        for seed, requests, offset in passes:
            worker = mp.get_context("spawn").Process(
                target=_vllm_worker,
                args=(merged, args.gpus, seed, raw, tasks, prompts, requests, offset),
            )
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"vLLM exited with status {worker.exitcode}")
