"""Chem-R-8B LoRA fitting. All ML dependencies are optional for --dry-run."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

from .records import encode, file_hash, prepare, read_rows


class ResponseWeighting:
    """Trainer mixin for a single response per microbatch, including Baseline."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        weight = inputs.pop("weight", None)
        if weight is None:
            if model.training:
                raise RuntimeError("Missing training weight")
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        if inputs["labels"].shape[0] != 1 or weight.numel() != 1 or num_items_in_batch is not None:
            raise RuntimeError("Expected a single response with mean token loss")
        # Trainer handles accumulation. Scaling the loss here also scales its
        # gradient. Normalizing by each microbatch's sum would cancel the weight.
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        scaled = loss * weight.reshape(())
        return (scaled, outputs) if return_outputs else scaled


def train(args):
    if args.gpus not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("--gpus must divide the effective batch size of 32")
    if not args.dry_run:
        if not args.model or not args.out:
            raise ValueError("Training requires --model and --out")
        if bool(args.adapter) != bool(args.feedback):
            raise ValueError("Use both --adapter and --feedback for a reflow update")
        if "LOCAL_RANK" not in os.environ:
            if args.out.exists():
                raise FileExistsError(f"Use a new training directory: {args.out}")
            if args.gpus > 1:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc_per_node",
                        str(args.gpus),
                        "--module",
                        "phoxrefiner.generator",
                        *sys.argv[1:],
                    ],
                    check=True,
                )
                return
        if int(os.environ.get("WORLD_SIZE", "1")) != args.gpus:
            raise ValueError("WORLD_SIZE must match --gpus")
    feedback = read_rows(args.feedback) if args.feedback else None
    training, validation = prepare(read_rows(args.train), read_rows(args.val), feedback)
    count = len(feedback or [])
    plan = {
        "stage": "reflow" if count else "T0",
        "base_rows": len(training) - count,
        "feedback_rows": count,
        "total_rows": len(training),
        "validation_rows": len(validation),
        "weight_sum": math.fsum(w for _, w in training),
        "seed": args.seed,
        "gpus": args.gpus,
        "gradient_accumulation_steps": 32 // args.gpus,
        "effective_batch": 32,
        "epochs": 3,
        "expected_steps": 3 * math.ceil(len(training) / 32),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    fit(args, plan, training, validation)


def fit(args, plan, training, validation):
    import peft
    import torch
    import transformers

    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Training requires {args.gpus} visible CUDA GPU(s)")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a BF16-capable CUDA GPU")
    transformers.set_seed(args.seed)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)

    # Keep the default Trainer target-token normalization for the original T0
    # SFT. Every feedback arm instead averages over responses.
    weighted = args.feedback is not None
    interval = min(100, plan["expected_steps"])
    settings = transformers.TrainingArguments(
        output_dir=str(args.out / "adapter"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=plan["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        num_train_epochs=plan["epochs"],
        optim="adamw_torch",
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        eval_strategy="steps",
        eval_steps=interval,
        save_strategy="steps",
        save_steps=interval,
        save_total_limit=1 if weighted else 2,
        save_only_model=weighted,
        logging_steps=5 if weighted else 10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        ddp_find_unused_parameters=False,
        ddp_timeout=1800,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.bos_token_id is None or tokenizer.convert_tokens_to_ids("<|eot_id|>") != 128009:
        raise ValueError("Expected the Chem-R-8B Llama 3 tokenizer")
    train_rows = [encode(tokenizer, t, w if weighted else None) for t, w in training]
    valid_rows = [encode(tokenizer, t) for t, _ in validation]

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    model.config.use_cache = False
    if args.adapter:
        model = peft.PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
    else:
        config = peft.LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = peft.get_peft_model(model, config)
    model.enable_input_require_grads()

    class WeightedTrainer(ResponseWeighting, transformers.Trainer):
        pass

    trainer_cls = WeightedTrainer if weighted else transformers.Trainer
    trainer = trainer_cls(
        model=model,
        args=settings,
        train_dataset=train_rows,
        eval_dataset=valid_rows,
        processing_class=tokenizer,
        data_collator=transformers.default_data_collator,
    )
    if weighted:
        trainer.model_accepts_loss_kwargs = False
    trainer.train()
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("No validation checkpoint selected")
    trainer.save_model()
    trainer.save_state()
    if trainer.is_world_process_zero():
        adapter = args.out / "adapter" / "adapter_model.safetensors"
        plan.update(
            steps=trainer.state.global_step,
            best_validation_loss=trainer.state.best_metric,
            best_step=trainer.state.best_global_step,
            adapter_sha256=file_hash(adapter),
            train_sha256=file_hash(args.train),
            validation_sha256=file_hash(args.val),
            feedback_sha256=file_hash(args.feedback) if weighted else None,
            parent_sha256=file_hash(args.adapter / adapter.name) if weighted else None,
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
        )
        with (args.out / "train.json").open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, allow_nan=False)
