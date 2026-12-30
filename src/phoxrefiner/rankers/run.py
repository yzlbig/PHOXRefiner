"""Training, held-out evaluation, and generation scoring for D/E/F."""

import json
import math
import random
from hashlib import sha256

import numpy as np
import torch
import transformers
from rdkit import rdBase

from . import auxiliary, sampling
from .graph import SmilesGraphFeaturizer
from .pair import build_model, evaluate, forward, inputs, loader, pair_loss, restore
from .protocol import audit, digest, partition, read_rows, write_json, write_rows
from .views import view_features


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def optimizer_for(model, config):
    backbone = list(model.context_encoder.backbone.parameters())
    ids = {id(p) for p in backbone}
    other = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": config["rxnfp_lr"]},
            {"params": other, "lr": config["head_lr"]},
        ],
        weight_decay=config["weight_decay"],
    )


def train_epoch(model, batches, optimizer, featurizer, prepared, device, config, epoch):
    model.train()
    sampler = sampling.Sampler(prepared, config["seed"], epoch) if prepared else None
    n = correct = 0
    total = primary = extra = 0.0
    order = sha256()
    for step, batch in enumerate(batches):
        order.update(json.dumps(batch["sample_index"]).encode())
        optimizer.zero_grad(set_to_none=True)
        out = forward(model, batch, device)
        loss = pair_loss(out, batch["delta_ee"].to(device))[0]
        aux = loss.new_zeros(())
        if sampler:
            draws = sampler.draw(loss.numel())
            # Separate dropout RNG keeps the D/E/F main data stream matched.
            devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed((config["seed"] * 1000 + epoch) * 1000 + step)
                z, mask, w = auxiliary.batch_scores(model, draws, device, featurizer)
                aux = auxiliary.aggregate(z, mask, w, config["aux_mode"])
        combined = loss.mean() + config["aux_weight"] * aux
        if not torch.isfinite(combined):
            raise FloatingPointError("Non-finite objective")
        combined.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        n += loss.numel()
        total += float(combined.detach()) * loss.numel()
        primary += float(loss.detach().sum())
        extra += float(aux.detach()) * loss.numel()
        correct += int((out["rank_logit"] > 0).sum())
    if n != len(batches.dataset):
        raise ValueError("Incomplete training epoch")
    stats = {
        "train_loss": total / n,
        "train_pair_strict_accuracy": correct / n,
        "primary_loss": primary / n,
        "auxiliary_loss": extra / n,
        "main_order": order.hexdigest(),
        "draws": 0,
    }
    if sampler:
        if sampler.draws != 2 * (n // 4) + min(2, n % 4):
            raise ValueError("Unexpected number of auxiliary draws")
        stats.update(draws=sampler.draws, draw_digest=sampler.audit.hexdigest(), **sampler.stat)
    return stats


def training_inputs(args):
    rows = read_rows(args.data / "train.jsonl")
    if args.fold:
        return partition(rows, args.fold)
    return rows, None


def train(args, device):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh run directory: {args.output}")
    train_rows, heldout = training_inputs(args)
    val_rows = read_rows(args.data / "val.jsonl")
    audit(train_rows, val_rows)
    prepared = sampling.prepare(train_rows) if args.arm != "D" else None
    cfg = {
        "arm": args.arm,
        "seed": args.seed,
        "fold": args.fold,
        "train_digest": digest(train_rows),
        "val_digest": digest(val_rows),
        "backbone_sha256": sha256((args.backbone / "model.safetensors").read_bytes()).hexdigest(),
        "vocab_sha256": sha256((args.backbone / "vocab.txt").read_bytes()).hexdigest(),
        "aux_mode": {"D": None, "E": "pair", "F": "multi"}[args.arm],
        "aux_weight": 0.1 if prepared else 0.0,
        "training_edges": prepared[-1] if prepared else None,
        "rxnfp_lr": 2e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "max_epochs": args.epochs,
        "patience": 5,
        "train_bs": 64,
        "val_bs": 128,
        "versions": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "rdkit": rdBase.rdkitVersion,
        },
    }
    model = build_model(train_rows, args.backbone, device)
    ft = SmilesGraphFeaturizer()
    tr = loader(inputs(train_rows), ft, args.seed + 401, training=True)
    va = loader(inputs(val_rows), ft, args.seed + 501)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "run_config.json", cfg)
    opt = optimizer_for(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=4, threshold=1e-3, min_lr=1e-6
    )
    best = None
    stale = 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        stats = train_epoch(model, tr, opt, ft, prepared, device, cfg, epoch)
        metrics, preds = evaluate(model, va, val_rows, device)
        scheduler.step(metrics["val_loss"])
        record = dict(epoch=epoch, **stats, **metrics)
        with (dest / "curve.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        key = (metrics["group_mean_strict_accuracy"], -metrics["val_loss"])
        if best is None or key > best:
            best = key
            stale = 0
            tmp = dest / "best.part"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "metrics": record,
                },
                tmp,
            )
            tmp.replace(dest / "best.pt")
            write_rows(dest / "val_pairs_best.jsonl", preds, replace=True)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    epoch, arm, seed = restore(
        model, dest / "best.pt", train_rows, args.data, args.backbone, args.arm
    )
    write_json(
        dest / "selection.json",
        {
            "epoch": epoch,
            "sha256": sha256((dest / "best.pt").read_bytes()).hexdigest(),
            "group_mean_strict_accuracy": best[0],
            "val_loss": -best[1],
        },
    )
    # Only the selected checkpoint may see the evaluation rows. Fold runs never read test.
    split = "heldout" if args.fold else "test"
    raw = heldout if args.fold else read_rows(args.data / "test.jsonl")
    audit(train_rows, val_rows, raw)
    test_items = inputs(raw)
    result, preds = evaluate(model, loader(test_items, ft, seed + 601), raw, device)
    result.update(
        seed=seed,
        arm=arm,
        split=split,
        selected_epoch=epoch,
        fold=args.fold,
        split_digest=digest(raw),
    )
    result[split + "_loss"] = result.pop("val_loss")
    write_rows(dest / (split + "_predictions.jsonl"), preds)
    write_json(dest / (split + "_metrics.json"), result)
    if args.fold:
        logits = [p["logit"] for p in preds]
        margins = [p["s_cand"] - p["s_ref"] for p in preds]
        features = view_features(model, test_items, margins, logits)
        rows = [
            dict(
                pair_uid=p["pair_uid"],
                group_id=p["group_id"],
                fold=args.fold,
                margin=m,
                logit=p["logit"],
                error=int(p["logit"] <= 0),
                **f,
            )
            for p, m, f in zip(preds, margins, features, strict=True)
        ]
        write_rows(dest / "features.jsonl", rows)
    print(json.dumps(result))


@torch.no_grad()
def score(args, device):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output file: {args.output}")
    rows = read_rows(args.input)
    if len({r["candidate_uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate_uid")
    if not rows:
        write_rows(args.output, [])
        return
    train_rows = read_rows(args.data / "train.jsonl")
    audit(train_rows)
    model = build_model(train_rows, args.backbone, device)
    items = inputs(rows, generated=True)
    batches = loader(items, SmilesGraphFeaturizer(), 643)
    for name, path in [("d", args.d), ("f", args.f)]:
        if path is None:
            continue
        restore(model, path, train_rows, args.data, args.backbone, name.upper())
        for batch in batches:
            out = forward(model, batch, device)
            vals = torch.stack(
                [out[k].flatten() for k in ("rank_logit", "score_candidate", "score_reference")], 1
            )
            for index, (logit, sc, sr) in zip(batch["sample_index"], vals.tolist(), strict=True):
                row = rows[index]
                row["z_" + name] = logit
                row["p_" + name] = 1 / (1 + math.exp(-logit))
                row["margin_" + name] = sc - sr
    if args.views:
        features = view_features(
            model, items, [r["margin_f"] for r in rows], [r["z_f"] for r in rows]
        )
        for row, feat in zip(rows, features, strict=True):
            row.update(feat)
    write_rows(args.output, rows)


def replay(args, device):
    """Evaluate an existing full-split checkpoint without creating an optimizer."""
    if args.output.exists():
        raise FileExistsError(f"Use a fresh run directory: {args.output}")
    train_rows = read_rows(args.data / "train.jsonl")
    val_rows = read_rows(args.data / "val.jsonl")
    splits = [train_rows, val_rows]
    if args.split == "test":
        splits.append(read_rows(args.data / "test.jsonl"))
    audit(*splits)
    raw = splits[-1]
    model = build_model(train_rows, args.backbone, device)
    epoch, arm, seed = restore(model, args.checkpoint, train_rows, args.data, args.backbone)
    if args.views and arm != "F":
        raise ValueError("Ten-view risk features require F")
    items = inputs(raw)
    batches = loader(items, SmilesGraphFeaturizer(), seed + 601)
    result, preds = evaluate(model, batches, raw, device)
    result.update(
        seed=seed, arm=arm, split=args.split, selected_epoch=epoch, split_digest=digest(raw)
    )
    result[args.split + "_loss"] = result.pop("val_loss")
    if args.views:
        logits = [p["logit"] for p in preds]
        margins = [p["s_cand"] - p["s_ref"] for p in preds]
        features = view_features(model, items, margins, logits)
        for row, margin, feat in zip(preds, margins, features, strict=True):
            row.update(margin=margin, error=int(row["logit"] <= 0), **feat)
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / (args.split + "_predictions.jsonl"), preds)
    write_json(args.output / (args.split + "_metrics.json"), result)
    print(json.dumps(result))
