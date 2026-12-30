"""CPU baselines for directed ligand comparisons.

The vocabulary and all parameter fits use only training rows. The labels
identify the better ligand in the original orientation for all three methods.
"""

import json
from functools import lru_cache

import numpy as np
import scipy
import sklearn
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator as fg
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .protocol import audit, digest, read_rows, write_json, write_rows

PARAMS = {
    "LR": {"C": 1.0, "solver": "liblinear", "fit_intercept": False, "tol": 1e-6, "max_iter": 1000},
    "RF": {"n_estimators": 400, "max_features": "sqrt", "min_samples_leaf": 1, "n_jobs": 6},
    "XGBoost": {
        "n_estimators": 400,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "objective": "binary:logistic",
        "device": "cpu",
        "n_jobs": 6,
    },
}
SPLITS = ("train", "val", "test")
MOL = ("substrate1_smiles", "substrate2_smiles", "product_smiles")
CAT = ("metal_precursor", "metal_loading", "solvent", "temperature_c")
FPS = {n: fg.GetMorganGenerator(radius=2, fpSize=n, includeChirality=True) for n in (1024, 2048)}


@lru_cache(None)
def fp(s, n):
    if not s:
        return np.zeros(n, dtype=np.float32)
    m = Chem.MolFromSmiles(s)
    if m is None:
        raise ValueError("invalid SMILES")
    return FPS[n].GetFingerprintAsNumPy(m).astype(np.float32)


def matrices(parts):
    # The stored orientation is always lower to higher |ee|. Train both directions.
    # A condition-only offset cancels in linear pair comparisons, so LR uses
    # ligand-bit interactions with each of the seven raw context fields.
    cross = DictVectorizer(dtype=np.float64, sort=True)
    cats = DictVectorizer(dtype=np.float32, sort=True)
    out = {}
    for s, rs in parts.items():
        diff = sparse.csr_matrix(
            np.stack(
                [fp(r["cand_ligand_smiles"], 2048) - fp(r["ref_ligand_smiles"], 2048) for r in rs]
            )
        )
        ctx = [r["context"] for r in rs]

        def products(ctx=ctx, diff=diff):
            for i, c in enumerate(ctx):
                start, end = diff.indptr[i : i + 2]
                cond = [k + "=" + json.dumps(c[k]) + ":" for k in CAT + MOL]
                yield {
                    k + str(j): float(v)
                    for k in cond
                    for j, v in zip(diff.indices[start:end], diff.data[start:end])
                }

        tag = [
            {k: json.dumps(c[k]) for k in CAT}
            | {"no_substrate2": float(not c["substrate2_smiles"])}
            for c in ctx
        ]
        if s == "train":
            ints = cross.fit_transform(products())
            cat = cats.fit_transform(tag)
        else:
            ints = cross.transform(products())
            cat = cats.transform(tag)
        lr = sparse.hstack([diff, ints], format="csr", dtype=np.float64)
        rx = sparse.hstack(
            [cat] + [sparse.csr_matrix(np.stack([fp(c[k], 1024) for c in ctx])) for k in MOL],
            format="csr",
        )
        # Trees condition the effect of signed differences on context by branching.
        fwd = sparse.hstack([diff, rx], format="csr")
        rev = sparse.hstack([-diff, rx], format="csr")
        out[s] = {
            "LR": sparse.vstack([lr, -lr], format="csr"),
            "tree": sparse.vstack([fwd, rev], format="csr"),
        }
    return out


def evaluate(model, matrix, rows):
    forward, reverse = np.split(model.predict_proba(matrix)[:, 1], 2)
    if len(forward) != len(rows) or not np.isfinite(forward + reverse).all():
        raise ValueError("Incomplete or invalid baseline predictions")
    preference = np.clip(0.5 + 0.5 * (forward - reverse), 0, 1)
    correct = preference > 0.5

    def macro(field):
        groups = np.unique([r[field] for r in rows], return_inverse=True)[1].ravel()
        return float((np.bincount(groups, weights=correct) / np.bincount(groups)).mean())

    logp = -np.log(preference.clip(1e-15, 1))
    metrics = {
        "pairs": len(rows),
        "reaction_groups": len({r["group_id"] for r in rows}),
        "ties": int((preference == 0.5).sum()),
        "pair_strict_accuracy": float(correct.mean()),
        "group_mean_strict_accuracy": macro("group_id"),
        "bce": float(logp.mean()),
    }
    if "heldout_key" in rows[0]:
        metrics["ligand_macro"] = macro("heldout_key")
    predictions = []
    for raw, p, bce in zip(rows, preference, logp, strict=True):
        record = {
            key: raw[key]
            for key in (
                "pair_uid",
                "group_id",
                "ref_point_uid",
                "cand_point_uid",
                "ee_ref",
                "ee_cand",
                "delta_ee",
                "heldout_side",
                "heldout_key",
            )
            if key in raw
        }
        predictions.append(
            dict(record, preference=float(p), bce=float(bce), strict_correct=bool(p > 0.5))
        )
    return metrics, predictions


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh directory: {args.output}")
    classes = {"LR": LogisticRegression, "RF": RandomForestClassifier}
    versions = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "rdkit": rdBase.rdkitVersion,
        "sklearn": sklearn.__version__,
    }
    if "XGBoost" in args.methods:
        import xgboost

        classes["XGBoost"] = xgboost.XGBClassifier
        versions["xgboost"] = xgboost.__version__
    parts = {s: read_rows(args.data / (s + ".jsonl")) for s in SPLITS}
    audit(*parts.values())
    xs = matrices(parts)
    n = len(parts["train"])
    y = np.repeat([1, 0], n)
    weights = np.tile(np.clip([r["delta_ee"] / 20 for r in parts["train"]], 0.2, 2.0), 2)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "versions": versions,
        "inputs": {s: digest(rows) for s, rows in parts.items()},
        "parameters": PARAMS,
        "methods": args.methods,
        "seeds": args.seeds,
    }
    write_json(args.output / "run_config.json", config)
    summary = {}
    for method in args.methods:
        key = "LR" if method == "LR" else "tree"
        results = []
        for seed in args.seeds:
            order = np.random.default_rng(seed).permutation(2 * n)
            estimator = classes[method](random_state=seed, **PARAMS[method])
            estimator.fit(xs["train"][key][order], y[order], sample_weight=weights[order])
            if method == "LR" and max(estimator.n_iter_) >= estimator.max_iter:
                raise RuntimeError("Logistic regression failed to converge")
            dest = args.output / f"{method}{seed}"
            dest.mkdir()
            for split in ["val", "test"]:
                stats, preds = evaluate(estimator, xs[split][key], parts[split])
                write_rows(dest / (split + "_predictions.jsonl"), preds)
                write_json(
                    dest / (split + "_metrics.json"),
                    dict(stats, seed=seed, arm=method, split=split),
                )
                if split == "test":
                    results.append(stats)
                    print(json.dumps(dict(stats, arm=method, seed=seed)), flush=True)
        summary[method] = {}
        for field in ("pair_strict_accuracy", "group_mean_strict_accuracy", "ligand_macro", "bce"):
            if field in results[0]:
                values = [row[field] for row in results]
                summary[method][field] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                }
    write_json(args.output / "test_summary.json", summary)
