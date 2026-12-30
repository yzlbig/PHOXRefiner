"""Stereochemical graph features and the fixed 2048+10 descriptor layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

ATOM_FEAT_DIM = 19
BOND_FEAT_DIM = 17
RDKit2D_DESCRIPTOR_DIM = 10
GRAPH_FEATURES_INCLUDE_CHIRALITY = True
GRAPH_FEATURES_INCLUDE_BOND_STEREO = True


@dataclass
class GraphItem:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    descriptor_features: torch.Tensor
    descriptor_valid: bool
    valid: bool


class SmilesGraphFeaturizer:
    def __init__(self, use_cache: bool = True, morgan_bits: int = 2048, morgan_radius: int = 2):
        self.use_cache = bool(use_cache)
        self.morgan_bits = int(morgan_bits)
        self.morgan_radius = int(morgan_radius)
        self.cache: dict[str, GraphItem] = {}
        self.invalid_count = 0
        self.invalid_descriptor_count = 0

    def featurize(self, smiles: str | None) -> GraphItem:
        key = "" if smiles is None else str(smiles)
        if self.use_cache and key in self.cache:
            return self.cache[key]
        graph = self._featurize_uncached(key)
        if self.use_cache:
            self.cache[key] = graph
        return graph

    def _featurize_uncached(self, smiles: str) -> GraphItem:
        if Chem is None or not smiles.strip():
            self.invalid_count += 1
            return _unknown_graph(self.morgan_bits)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            self.invalid_count += 1
            return _unknown_graph(self.morgan_bits)

        node_features = torch.tensor(
            [_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32
        )
        edge_src: list[int] = []
        edge_dst: list[int] = []
        edge_features: list[list[float]] = []
        for bond in mol.GetBonds():
            i = int(bond.GetBeginAtomIdx())
            j = int(bond.GetEndAtomIdx())
            bf = _bond_features(bond)
            edge_src.extend([i, j])
            edge_dst.extend([j, i])
            edge_features.extend([bf, bf])

        if len(edge_src) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, BOND_FEAT_DIM), dtype=torch.float32)
        else:
            edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
            edge_attr = torch.tensor(edge_features, dtype=torch.float32)
        desc, desc_valid = _rdkit_2d_features(mol, self.morgan_bits, self.morgan_radius)
        if not desc_valid:
            self.invalid_descriptor_count += 1
        return GraphItem(
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_attr,
            descriptor_features=desc,
            descriptor_valid=desc_valid,
            valid=True,
        )


def _one_hot_index(idx: int, size: int) -> list[float]:
    out = [0.0] * size
    if 0 <= idx < size:
        out[idx] = 1.0
    else:
        out[-1] = 1.0
    return out


def _atom_features(atom: Any) -> list[float]:
    atomic_num = min(float(atom.GetAtomicNum()) / 100.0, 1.0)
    degree = min(float(atom.GetDegree()) / 6.0, 1.0)
    formal_charge = max(min(float(atom.GetFormalCharge()), 3.0), -3.0) / 3.0
    chiral = _one_hot_index(int(atom.GetChiralTag()), 4)
    hyb = _one_hot_index(int(atom.GetHybridization()), 7)
    aromatic = 1.0 if atom.GetIsAromatic() else 0.0
    ring = 1.0 if atom.IsInRing() else 0.0
    total_h = min(float(atom.GetTotalNumHs()) / 4.0, 1.0)
    implicit_valence = min(float(atom.GetImplicitValence()) / 8.0, 1.0)
    explicit_valence = min(float(atom.GetExplicitValence()) / 8.0, 1.0)
    return (
        [atomic_num, degree, formal_charge]
        + chiral
        + hyb
        + [aromatic, ring, total_h, implicit_valence, explicit_valence]
    )


def _bond_features(bond: Any) -> list[float]:
    bt = bond.GetBondType()
    bond_type = [
        1.0 if bt == Chem.BondType.SINGLE else 0.0,
        1.0 if bt == Chem.BondType.DOUBLE else 0.0,
        1.0 if bt == Chem.BondType.TRIPLE else 0.0,
        1.0 if bt == Chem.BondType.AROMATIC else 0.0,
        1.0
        if bt
        not in {
            Chem.BondType.SINGLE,
            Chem.BondType.DOUBLE,
            Chem.BondType.TRIPLE,
            Chem.BondType.AROMATIC,
        }
        else 0.0,
    ]
    stereo = _one_hot_index(int(bond.GetStereo()), 6)
    direction = _one_hot_index(int(bond.GetBondDir()), 4)
    return (
        bond_type
        + [1.0 if bond.GetIsConjugated() else 0.0, 1.0 if bond.IsInRing() else 0.0]
        + stereo
        + direction
    )


def _rdkit_2d_features(mol: Any, morgan_bits: int, morgan_radius: int) -> tuple[torch.Tensor, bool]:
    dim = int(morgan_bits) + RDKit2D_DESCRIPTOR_DIM
    if Chem is None or Descriptors is None or rdMolDescriptors is None:
        return torch.zeros((dim,), dtype=torch.float32), False
    try:
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol, int(morgan_radius), nBits=int(morgan_bits)
        )
        arr = torch.tensor([float(x) for x in fp.ToBitString()], dtype=torch.float32)
        desc = torch.tensor(
            [
                float(Descriptors.MolWt(mol)) / 1000.0,
                float(rdMolDescriptors.CalcTPSA(mol)) / 300.0,
                float(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 20.0,
                float(rdMolDescriptors.CalcNumHBD(mol)) / 10.0,
                float(rdMolDescriptors.CalcNumHBA(mol)) / 20.0,
                float(rdMolDescriptors.CalcNumAromaticRings(mol)) / 10.0,
                float(rdMolDescriptors.CalcFractionCSP3(mol)),
                float(mol.GetNumHeavyAtoms()) / 100.0,
                float(rdMolDescriptors.CalcNumRings(mol)) / 10.0,
                float(mol.GetNumAtoms()) / 100.0,
            ],
            dtype=torch.float32,
        ).clamp(min=0.0, max=1.0)
        return torch.cat([arr, desc], dim=0), True
    except (ValueError, RuntimeError, OverflowError):
        return torch.zeros((dim,), dtype=torch.float32), False


def _unknown_graph(morgan_bits: int = 2048) -> GraphItem:
    x = torch.zeros((1, ATOM_FEAT_DIM), dtype=torch.float32)
    x[0, 0] = 1.0
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, BOND_FEAT_DIM), dtype=torch.float32)
    desc = torch.zeros((int(morgan_bits) + RDKit2D_DESCRIPTOR_DIM,), dtype=torch.float32)
    return GraphItem(
        node_features=x,
        edge_index=edge_index,
        edge_features=edge_attr,
        descriptor_features=desc,
        descriptor_valid=False,
        valid=False,
    )


def collate_graphs(
    smiles_list: list[str | None], featurizer: SmilesGraphFeaturizer
) -> dict[str, torch.Tensor]:
    xs: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_attrs: list[torch.Tensor] = []
    batch_index: list[torch.Tensor] = []
    valid: list[float] = []
    descriptor_features: list[torch.Tensor] = []
    descriptor_valid: list[float] = []
    node_offset = 0
    for graph_id, smiles in enumerate(smiles_list):
        g = featurizer.featurize(smiles)
        xs.append(g.node_features)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + node_offset)
            edge_attrs.append(g.edge_features)
        batch_index.append(torch.full((g.node_features.size(0),), graph_id, dtype=torch.long))
        valid.append(1.0 if g.valid else 0.0)
        descriptor_features.append(g.descriptor_features)
        descriptor_valid.append(1.0 if g.descriptor_valid else 0.0)
        node_offset += int(g.node_features.size(0))

    edge_index = (
        torch.cat(edge_indices, dim=1) if edge_indices else torch.empty((2, 0), dtype=torch.long)
    )
    edge_features = (
        torch.cat(edge_attrs, dim=0)
        if edge_attrs
        else torch.empty((0, BOND_FEAT_DIM), dtype=torch.float32)
    )
    return {
        "node_features": torch.cat(xs, dim=0),
        "edge_index": edge_index,
        "edge_features": edge_features,
        "batch_index": torch.cat(batch_index, dim=0),
        "valid": torch.tensor(valid, dtype=torch.float32).unsqueeze(-1),
        "descriptor_features": torch.stack(descriptor_features, dim=0),
        "descriptor_valid": torch.tensor(descriptor_valid, dtype=torch.float32).unsqueeze(-1),
    }
