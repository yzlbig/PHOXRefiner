"""Apply the directed observed-edge mask before averaging each draw."""

import torch
from torch.nn import functional as F


def batch_scores(model, items, device, featurizer):
    from .graph import collate_graphs

    texts = []
    ligands = []
    owner = []
    idx = []
    masks = []
    weights = []
    for j, (text, smi, k, m, w) in enumerate(items):
        texts.append(text)
        start = len(ligands)
        ligands.extend(smi)
        owner.extend([j] * len(smi))
        n = len(smi) - k
        idx.append(
            list(range(start, start + k))
            + [start] * (4 - k)
            + list(range(start + k, start + len(smi)))
            + [start] * (4 - n)
        )
        masks.append([row + [False] * (4 - n) for row in m] + [[False] * 4 for _ in range(4 - k)])
        weights.append(w)
    graph = collate_graphs(ligands, featurizer)
    if not (bool(graph["valid"].all()) and bool(graph["descriptor_valid"].all())):
        raise ValueError("invalid graph in auxiliary branch")
    h = model.encode_context_text(texts)
    lig = model.encode_ligand_graph({k: v.to(device) for k, v in graph.items()})
    s = model.score_from_embeddings(lig, h[torch.tensor(owner, device=device)]).flatten()
    scaled = model.scale_rank_logit(s)
    z = scaled[torch.tensor(idx, device=device)]
    return (
        z,
        torch.tensor(masks, dtype=torch.bool, device=device),
        torch.tensor(weights, dtype=z.dtype, device=device),
    )


def aggregate(z, mask, weights, mode):
    gap = z[:, None, 4:] - z[:, :4, None]
    counts = mask.sum(dim=-1)
    if mode == "pair":
        term = F.softplus(gap).masked_fill(~mask, 0.0).sum(-1) / counts.clamp_min(1)
    elif mode == "multi":
        tmp = gap.masked_fill(~mask, -torch.inf)
        term = torch.logsumexp(torch.cat((torch.zeros_like(tmp[:, :, :1]), tmp), dim=-1), dim=-1)
    else:
        raise ValueError(mode)
    losses = term.sum(-1) / (counts > 0).sum(-1).clamp_min(1)
    return (losses * weights).sum() / weights.sum()
