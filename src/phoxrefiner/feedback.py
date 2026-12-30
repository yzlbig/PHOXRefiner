"""Train-only experience pools, MMR, and risk-weighted feedback."""

from __future__ import annotations

import hashlib
import json
from math import isclose

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .chemistry import canonical
from .io import index

ARMS = ("Baseline", "Risk", "Risk-Ensemble", "Penalty")
FEATURES = ("abs_margin", "aligned_mean", "margin_std", "agreement")


def structure_key(row):
    key = (
        json.dumps(row["context"], sort_keys=True),
        canonical(row["reference_ligand_smiles"]),
        row["unit_id"],
        canonical(row["candidate_ligand_smiles"]),
    )
    return hashlib.sha256(
        json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def merge_pool(tasks, rows, history=(), *, ablate=False):
    """Prefer old representatives, then smallest candidate UID. Never use scores to break ties."""
    if any(m.get("split") != "train" for m in tasks.values()):
        raise ValueError("Pool requires generator training tasks")

    def check(row):
        task = tasks[row["case_uid"]]
        if (
            row["split"] != "train"
            or row.get("configuration")
            or not (row["strict"] or (ablate and not row["passes_p95"]))
        ):
            raise ValueError("Pool contains an ineligible candidate")
        for field in ("group_id", "reference_ligand_smiles", "unit_id", "context"):
            if task[field] != row[field]:
                raise ValueError(f"Mismatched {field} in feedback")
        if canonical(row["candidate_ligand_smiles"]) == canonical(row["reference_ligand_smiles"]):
            raise ValueError("Unchanged edit")
        uid = hashlib.sha256(
            (row["case_uid"] + "\n" + row["candidate_ligand_smiles"]).encode()
        ).hexdigest()[:24]
        if uid != row["candidate_uid"]:
            raise ValueError("Invalid candidate UID")
        return structure_key(row)

    past = {}
    for r in history:
        key = check(r)
        if r["structure_key"] != key or key in past:
            raise ValueError("Corrupt or repeated history key")
        past[key] = r
    fresh = {}
    for r in rows:
        key = check(r)
        if key not in past and (
            key not in fresh or r["candidate_uid"] < fresh[key]["candidate_uid"]
        ):
            fresh[key] = dict(r, structure_key=key)
    return sorted([*past.values(), *fresh.values()], key=lambda r: r["candidate_uid"])


def percentiles(values):
    if not np.isfinite(values).all() or not len(values):
        raise ValueError("Expected finite nonempty risk scores")
    return (rankdata(values, method="average") - 1) / max(1, len(values) - 1)


def mmr(smiles, probabilities, budget, bonus=0.0):
    """Greedy selection with O(pool size) additional memory. First maximum wins ties."""
    p = np.asarray(probabilities, dtype=float)
    if not 0 < budget <= len(p) == len(smiles) or not np.isfinite(p).all():
        raise ValueError(f"Invalid pool or budget {budget} for {len(p)} candidates")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    nearest = np.zeros(len(p))
    picked = []
    for _ in range(budget):
        i = int(np.argmax(0.8 * p - 0.2 * nearest + bonus))
        picked.append(i)
        np.maximum(nearest, DataStructs.BulkTanimotoSimilarity(fps[i], fps), out=nearest)
        nearest[i] = np.inf
    return picked


def fit_penalty(folds, train_ids):
    """Fit unweighted L2 logistic regression to three disjoint out-of-fold feature sets."""
    if len(folds) != 3 or any(not fold for fold in folds):
        raise ValueError("Supply all three nonempty OOF folds")
    rows = [r for fold in folds for r in fold]
    if set(index(rows, "pair_uid")) != set(train_ids):
        raise ValueError("OOF features must exactly cover the training pair IDs")
    x = np.array([[r[k] for k in FEATURES] for r in rows], float)
    y = np.array([r["error"] for r in rows], float)
    if set(y) != {0, 1} or not np.isfinite(x).all():
        raise ValueError("OOF features require finite values and both error labels")
    mu, sd = x.mean(0), x.std(0)
    eps = len(y) * np.finfo(float).eps
    scale = np.where(sd**2 <= eps * sd**2 + (eps * mu) ** 2, 1.0, sd)
    t = (x - mu) / scale

    def objective(w):
        z = t @ w[:-1] + w[-1]
        diff = expit(z) - y
        loss = np.logaddexp(0.0, z).sum() - y @ z + 0.5 * (w[:-1] @ w[:-1])
        return loss / len(y), np.r_[t.T @ diff + w[:-1], diff.sum()] / len(y)

    opt = minimize(
        objective,
        np.zeros(t.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-4, "ftol": 64 * np.finfo(float).eps, "maxiter": 100},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return dict(
        features=list(FEATURES),
        mean=mu.tolist(),
        scale=scale.tolist(),
        coef=opt.x[:-1].tolist(),
        intercept=float(opt.x[-1]),
        n=len(y),
    )


def penalty_risk(rows, f, d, model):
    if not model or model["features"] != list(FEATURES):
        raise ValueError("Penalty needs a fitted OOF model and ten-view features")
    x = np.array([[r[k] for k in FEATURES] for r in rows], float)
    lr = ((x - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]
    return lr + 0.5 * (abs(f) - np.sign(f) * d)


def choose(smiles, f, d, budget, arm, *, penalty=None, strength=0.5, probabilities=None):
    if arm not in ARMS or not 0 <= strength < 1:
        raise ValueError("Invalid feedback policy or strength")
    f, d = np.asarray(f, float), np.asarray(d, float)
    if not np.isfinite([f, d]).all():
        raise ValueError("Invalid ranker logits")
    bonus = 0.0
    q = np.zeros(len(f))
    if arm == "Penalty":
        if penalty is None:
            raise ValueError("Missing Penalty risk")
        bonus = -0.1 * percentiles(penalty)
    elif arm == "Risk":
        q = percentiles(-abs(f))
    elif arm == "Risk-Ensemble":
        q = percentiles(-np.sign(f) * (f + d) / 2.0)
    idx = mmr(smiles, expit(f) if probabilities is None else probabilities, budget, bonus)
    w = 1.0 - strength * q[idx]
    return idx, w / w.mean(), q[idx]


def select(pool, arm, budget=950, model=None):
    rows = sorted(pool, key=lambda r: r["candidate_uid"])
    index(rows, "candidate_uid")
    index(rows, "structure_key")
    for r in rows:
        if r["split"] != "train" or r.get("configuration"):
            raise ValueError("Feedback excludes test draws and enumerated stereoisomers")
        for suffix in ("f", "d"):
            if not isclose(expit(r["z_" + suffix]), r["p_" + suffix], abs_tol=1e-7):
                raise ValueError("Preference does not match logit")
    f, d = [np.array([r[k] for r in rows], float) for k in ("z_f", "z_d")]
    risk = penalty_risk(rows, f, d, model) if arm == "Penalty" else None
    ids, w, q = choose(
        [r["candidate_ligand_smiles"] for r in rows],
        f,
        d,
        budget,
        arm,
        penalty=risk,
        probabilities=[r["p_f"] for r in rows],
    )
    result = []
    for i, weight, percentile in zip(ids, w, q):
        item = {k: rows[i][k] for k in ("candidate_uid", "case_uid", "unit_id", "fragment")}
        result.append(
            dict(
                item,
                weight=float(weight),
                risk_percentile=float(percentile) if arm in ("Risk", "Risk-Ensemble") else None,
            )
        )
    return result
