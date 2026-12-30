"""CPU-only feature extraction for cross-fitted error estimation."""

from functools import lru_cache
from hashlib import sha256

import numpy as np
import torch
from rdkit import Chem

from .graph import SmilesGraphFeaturizer
from .pair import forward, loader


@lru_cache(maxsize=16384)
def variants(smiles):
    """Create the ten distinct, stereochemically verified, non-original views."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Cannot construct views of an invalid molecule")
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    seed = 1 + int.from_bytes(sha256(smiles.encode()).digest()[:4], "big") % (2**31 - 2)
    seen = {smiles}
    result = []
    for other in Chem.MolToRandomSmilesVect(mol, 160, randomSeed=seed, isomericSmiles=True):
        if other in seen:
            continue
        check = Chem.MolFromSmiles(other)
        if check is None or Chem.MolToSmiles(check, isomericSmiles=True) != canonical:
            continue
        seen.add(other)
        result.append(other)
        if len(result) == 10:
            return result
    raise ValueError(f"Only {len(result)} verified views. Penalty requires ten per ligand.")


@torch.no_grad()
def view_features(model, items, primary, logits):
    """Retain the original prediction when a view only differs by roundoff.

    The model is moved to the CPU. Call this function after all GPU predictions.
    """
    model.cpu().eval()
    device = torch.device("cpu")
    featurizer = SmilesGraphFeaturizer()

    def scores(rows):
        for batch in loader(rows, featurizer, 643):
            out = forward(model, batch, device)
            yield (
                torch.stack([out["cosine_delta"].flatten(), out["rank_logit"].flatten()], 1)
                .double()
                .numpy()
            )

    original = np.vstack(list(scores(items)))
    if not np.allclose(original[:, 1], logits, rtol=0, atol=1e-3):
        raise ValueError("Primary and replayed logits disagree")
    alternates = [
        dict(row, ref=a, cand=b)
        for row in items
        for a, b in zip(variants(row["ref"]), variants(row["cand"]), strict=True)
    ]
    values = np.vstack(list(scores(alternates)))[:, 0].reshape(-1, 10)
    primary = np.array(primary, dtype=np.float64)
    near = np.abs(values - original[:, 0, None]) <= 1e-5
    effective = np.where(near, primary[:, None], values)
    stable = near.all(axis=1)
    direction = np.sign(primary)
    return [
        {
            "abs_margin": float(abs(v)),
            "aligned_mean": float(abs(v) if stable[i] else direction[i] * effective[i].mean()),
            "margin_std": float(0 if stable[i] else effective[i].std()),
            "agreement": float((direction[i] * effective[i] > 0).mean()),
            "stable_within_tolerance": bool(stable[i]),
            "variant_margins": values[i].tolist(),
            "cpu_original": float(original[i, 0]),
        }
        for i, v in enumerate(primary)
    ]
