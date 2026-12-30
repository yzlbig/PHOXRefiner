"""PHOX cut validation, tetrahedral parity preservation and deterministic assembly."""

from __future__ import annotations

import json
import re
from collections import deque
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdMolDescriptors

RSITE_LABELS = {"R1": 1, "R2": 2, "R3": 3}
TARGET_BRIDGE_ALLOWED_ATOMS = {"C", "O", "Si", "B"}


def canonicalize_smiles(smiles: Any) -> Tuple[Optional[str], Optional[Any], str]:
    if smiles is None or str(smiles).strip() == "":
        return None, None, "empty_smiles"
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None, None, "MolFromSmiles returned None"
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), mol, ""
    except Exception as exc:
        return None, None, f"rdkit_invalid:{exc}"


def parse_index_list(text: Any) -> List[int]:
    return [int(x) for x in re.findall(r"\d+", str(text or ""))]


def parse_attachment_pair(text: Any) -> Optional[Tuple[int, int]]:
    nums = parse_index_list(text)
    if len(nums) < 2:
        return None
    return nums[0], nums[-1]


def check_target_2oxazoline(smiles: Any) -> Dict[str, Any]:
    """Validate the 2-oxazoline ring and a supported external P,N bridge.

    Role names use the figure's N1/C2/O3/C4/C5 numbering. Atom indices in the
    returned trace belong only to the SMILES parsed in this call.
    """
    _can, mol, err = canonicalize_smiles(smiles)
    if mol is None:
        return {
            "pass": False,
            "reason": f"invalid_smiles:{err}",
            "ring_atoms": {},
            "ring_bonds": {},
            "bridge_path": [],
        }

    ring_seen = False
    wrong_bonds = False
    wrong_exit = False
    bridge_reason = ""
    for ring_tuple in mol.GetRingInfo().AtomRings():
        ring = set(ring_tuple)
        if len(ring) != 5 or sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in ring) != [
            "C",
            "C",
            "C",
            "N",
            "O",
        ]:
            continue
        n = next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "N")
        o = next(i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O")
        c2_matches = [
            i
            for i in ring
            if mol.GetAtomWithIdx(i).GetSymbol() == "C"
            and mol.GetBondBetweenAtoms(i, n)
            and mol.GetBondBetweenAtoms(i, o)
        ]
        if len(c2_matches) != 1:
            continue
        c2 = c2_matches[0]
        c4_matches = [
            i
            for i in ring - {c2}
            if mol.GetAtomWithIdx(i).GetSymbol() == "C" and mol.GetBondBetweenAtoms(i, o)
        ]
        c5_matches = [
            i
            for i in ring - {c2}
            if mol.GetAtomWithIdx(i).GetSymbol() == "C" and mol.GetBondBetweenAtoms(i, n)
        ]
        if len(c4_matches) != 1 or len(c5_matches) != 1:
            continue
        c4, c5 = c4_matches[0], c5_matches[0]
        roles = {"N1": n, "C2": c2, "O3": o, "C4": c4, "C5": c5}
        pairs = (("N1", "C2"), ("C2", "O3"), ("O3", "C4"), ("C4", "C5"), ("C5", "N1"))
        bonds = {
            f"{a}-{b}": str(mol.GetBondBetweenAtoms(roles[a], roles[b]).GetBondType())
            if mol.GetBondBetweenAtoms(roles[a], roles[b])
            else "MISSING"
            for a, b in pairs
        }
        ring_seen = True
        if (
            bonds
            != {
                "N1-C2": "DOUBLE",
                "C2-O3": "SINGLE",
                "O3-C4": "SINGLE",
                "C4-C5": "SINGLE",
                "C5-N1": "SINGLE",
            }
            or mol.GetAtomWithIdx(c2).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        ):
            wrong_bonds = True
            reason = (
                "N1_C5_double" if bonds["C5-N1"] == "DOUBLE" else "ring_bond_orders_or_C2_chirality"
            )
            trace = {
                "pass": False,
                "reason": reason,
                "ring_atoms": roles,
                "ring_bonds": bonds,
                "bridge_path": [],
            }
            continue

        # Search from each chemically supported ring exit without traversing
        # the oxazoline ring. C2 and C5 (standard oxazoline C4) can both carry
        # P,N linkers; the latter includes documented phosphinite-oxazolines.
        # Preserve the existing linker atom and bond restrictions for now.
        p_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 15}

        def path_to_p(start: int, allowed_only: bool) -> List[int]:
            queue = []
            for neighbor in mol.GetAtomWithIdx(start).GetNeighbors():
                if neighbor.GetIdx() in ring:
                    continue
                bond = mol.GetBondBetweenAtoms(start, neighbor.GetIdx())
                if allowed_only and (
                    (
                        neighbor.GetIdx() not in p_atoms
                        and neighbor.GetSymbol() not in TARGET_BRIDGE_ALLOWED_ATOMS
                    )
                    or (bond.GetBondType() != Chem.BondType.SINGLE and not bond.GetIsAromatic())
                ):
                    continue
                queue.append((neighbor.GetIdx(), [start, neighbor.GetIdx()]))
            seen = {start}
            while queue:
                idx, path = queue.pop(0)
                if idx in seen:
                    continue
                seen.add(idx)
                if idx in p_atoms:
                    return path
                for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
                    j = neighbor.GetIdx()
                    if j in ring or j in seen:
                        continue
                    if allowed_only:
                        bond = mol.GetBondBetweenAtoms(idx, j)
                        if (
                            j not in p_atoms
                            and neighbor.GetSymbol() not in TARGET_BRIDGE_ALLOWED_ATOMS
                        ):
                            continue
                        if bond.GetBondType() != Chem.BondType.SINGLE and not bond.GetIsAromatic():
                            continue
                    queue.append((j, path + [j]))
            return []

        for exit_role, start in (("C2", c2), ("C5", c5)):
            valid_path = path_to_p(start, True)
            if valid_path:
                first_bond = mol.GetBondBetweenAtoms(valid_path[0], valid_path[1])
                if first_bond.GetBondType() == Chem.BondType.SINGLE or first_bond.GetIsAromatic():
                    return {
                        "pass": True,
                        "reason": "ok",
                        "ring_atoms": roles,
                        "ring_bonds": bonds,
                        "bridge_path": valid_path,
                        "bridge_exit_role": exit_role,
                        "bridge_type": "C_O_Si_B_linker",
                    }
        # Aminophosphine-oxazolines are a documented P,N-ligand family. Permit
        # only the specific neutral P(III)-N linker, with N immediately bonded
        # to P. This does not admit arbitrary nitrogen anywhere in the bridge.
        pn_path = path_to_p(c2, False)
        if len(pn_path) >= 4 and mol.GetAtomWithIdx(pn_path[-2]).GetSymbol() == "N":
            linker_n = mol.GetAtomWithIdx(pn_path[-2])
            phosphorus = mol.GetAtomWithIdx(pn_path[-1])
            intermediate = [mol.GetAtomWithIdx(i) for i in pn_path[1:-2]]
            path_bonds = [mol.GetBondBetweenAtoms(a, b) for a, b in zip(pn_path, pn_path[1:])]
            if (
                linker_n.GetFormalCharge() == 0
                and not linker_n.GetIsAromatic()
                and linker_n.GetDegree() in (2, 3)
                and phosphorus.GetFormalCharge() == 0
                and phosphorus.GetDegree() == 3
                and all(a.GetSymbol() in TARGET_BRIDGE_ALLOWED_ATOMS for a in intermediate)
                and all(
                    b.GetBondType() == Chem.BondType.SINGLE or b.GetIsAromatic() for b in path_bonds
                )
            ):
                return {
                    "pass": True,
                    "reason": "ok",
                    "ring_atoms": roles,
                    "ring_bonds": bonds,
                    "bridge_path": pn_path,
                    "bridge_exit_role": "C2",
                    "bridge_type": "aminophosphine_N_P_linker",
                }
        general_path = path_to_p(c2, False) or path_to_p(c5, False)
        if general_path:
            disallowed = [
                mol.GetAtomWithIdx(j).GetSymbol()
                for j in general_path[1:-1]
                if mol.GetAtomWithIdx(j).GetSymbol() not in TARGET_BRIDGE_ALLOWED_ATOMS
            ]
            bridge_reason = (
                f"bridge_disallowed_atom_{disallowed[0]}"
                if disallowed
                else "bridge_nonaromatic_unsaturation"
            )
        wrong_exit = True
        trace = {
            "pass": False,
            "reason": bridge_reason or "bridge_not_from_C2",
            "ring_atoms": roles,
            "ring_bonds": bonds,
            "bridge_path": [],
        }

    if wrong_exit or wrong_bonds:
        return trace
    return {
        "pass": False,
        "reason": "missing_target_2oxazoline_ring" if not ring_seen else "bridge_not_from_C2",
        "ring_atoms": {},
        "ring_bonds": {},
        "bridge_path": [],
    }


def edit_unit_cut_specs(
    smiles: str, decomp: Dict[str, Any], sites: Sequence[str]
) -> Tuple[List[Dict[str, Any]], str]:
    """Return actual cut bonds in the canonical atom-index space."""
    can, _mol, err = canonicalize_smiles(smiles)
    if not can:
        return [], err
    if can != decomp.get("canonical_smiles"):
        return [], "decomposition_reference_mismatch"
    mol = Chem.MolFromSmiles(can)
    core = set(parse_index_list(decomp.get("core_atom_indices", "")))
    specs = []
    for site in sites:
        pair = parse_attachment_pair(decomp.get(f"{site}_attachment_atom", ""))
        if not pair:
            return [], f"{site}_missing_cut"
        a, b = pair
        if a >= mol.GetNumAtoms() or b >= mol.GetNumAtoms():
            return [], f"{site}_cut_index_out_of_range"
        if a in core and b not in core:
            inside, outside = a, b
        elif b in core and a not in core:
            inside, outside = b, a
        else:
            return [], f"{site}_cut_not_core_to_fragment"
        bond = mol.GetBondBetweenAtoms(inside, outside)
        if bond is None:
            return [], f"{site}_cut_bond_absent"
        specs.append(
            {
                "site": site,
                "core_idx": inside,
                "fragment_idx": outside,
                "core_element": mol.GetAtomWithIdx(inside).GetSymbol(),
                "fragment_element": mol.GetAtomWithIdx(outside).GetSymbol(),
                "bond_type": str(bond.GetBondType()),
            }
        )
    return specs, ""


def _preserve_tetrahedral_parity(
    source: Any, result: Any, atom_map: Dict[int, int], neighbor_map: Dict[int, Dict[int, int]]
) -> None:
    """Carry a chiral tag through atom copying using actual neighbor permutations."""
    for old_idx, new_idx in atom_map.items():
        original = source.GetAtomWithIdx(old_idx)
        if original.GetChiralTag() not in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            continue
        old_neighbors = [a.GetIdx() for a in original.GetNeighbors()]
        mapped = [neighbor_map[old_idx][idx] for idx in old_neighbors]
        actual = [a.GetIdx() for a in result.GetAtomWithIdx(new_idx).GetNeighbors()]
        if len(mapped) != len(actual) or set(mapped) != set(actual):
            raise ValueError(f"chiral_neighbor_mapping_mismatch:{old_idx}")
        order = [mapped.index(idx) for idx in actual]
        odd = (
            sum(order[i] > order[j] for i in range(len(order)) for j in range(i + 1, len(order)))
            % 2
        )
        if odd:
            result.GetAtomWithIdx(new_idx).InvertChirality()


def _check_mapped_edit_scope(
    source: Any,
    result: Any,
    outside_map: Dict[int, int],
    neighbor_map: Dict[int, Dict[int, int]],
    specs: Sequence[Dict[str, Any]],
    fragment_map: Dict[int, int],
) -> str:
    """Verify the copied reference graph, cut boundary, and specified stereo by atom identity."""
    outside = set(outside_map)
    for old, new in outside_map.items():
        a, b = source.GetAtomWithIdx(old), result.GetAtomWithIdx(new)
        if (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope()) != (
            b.GetAtomicNum(),
            b.GetFormalCharge(),
            b.GetIsotope(),
        ):
            return f"outside_atom_changed:{old}"
        old_neighbors = [n.GetIdx() for n in a.GetNeighbors()]
        mapped_neighbors = [neighbor_map[old][n] for n in old_neighbors]
        actual_neighbors = [n.GetIdx() for n in b.GetNeighbors()]
        if len(mapped_neighbors) != len(actual_neighbors) or set(mapped_neighbors) != set(
            actual_neighbors
        ):
            return f"outside_neighbors_changed:{old}"
        if a.GetChiralTag() in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            order = [mapped_neighbors.index(n) for n in actual_neighbors]
            odd = (
                sum(
                    order[i] > order[j] for i in range(len(order)) for j in range(i + 1, len(order))
                )
                % 2
            )
            expected = a.GetChiralTag()
            if odd:
                expected = (
                    Chem.ChiralType.CHI_TETRAHEDRAL_CCW
                    if expected == Chem.ChiralType.CHI_TETRAHEDRAL_CW
                    else Chem.ChiralType.CHI_TETRAHEDRAL_CW
                )
            if b.GetChiralTag() != expected:
                return f"outside_stereo_changed:{old}"
    old_bonds = {
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
        ): b
        for b in source.GetBonds()
        if b.GetBeginAtomIdx() in outside and b.GetEndAtomIdx() in outside
    }
    new_bonds = {
        tuple(sorted((outside_map[a], outside_map[b]))): bond for (a, b), bond in old_bonds.items()
    }
    actual_outside = {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b
        for b in result.GetBonds()
        if b.GetBeginAtomIdx() in outside_map.values() and b.GetEndAtomIdx() in outside_map.values()
    }
    if set(actual_outside) != set(new_bonds):
        return "outside_bonds_changed"
    for pair, old_bond in old_bonds.items():
        new_bond = actual_outside[tuple(sorted((outside_map[pair[0]], outside_map[pair[1]])))]
        if (
            old_bond.GetBondType() != new_bond.GetBondType()
            or old_bond.GetStereo() != new_bond.GetStereo()
        ):
            return f"outside_bond_order_or_stereo_changed:{pair[0]}-{pair[1]}"
    expected_cuts = set()
    for spec in specs:
        core = outside_map[spec["core_idx"]]
        frag = neighbor_map[spec["core_idx"]][spec["fragment_idx"]]
        expected_cuts.add(tuple(sorted((core, frag))))
        old_bond = source.GetBondBetweenAtoms(spec["core_idx"], spec["fragment_idx"])
        new_bond = result.GetBondBetweenAtoms(core, frag)
        if new_bond is None or new_bond.GetBondType() != old_bond.GetBondType():
            return f"cut_bond_changed:{spec['site']}"
    new_fragment_atoms = set(fragment_map.values())
    actual_cuts = {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
        for b in result.GetBonds()
        if (b.GetBeginAtomIdx() in outside_map.values() and b.GetEndAtomIdx() in new_fragment_atoms)
        or (b.GetEndAtomIdx() in outside_map.values() and b.GetBeginAtomIdx() in new_fragment_atoms)
    }
    if actual_cuts != expected_cuts:
        return "extra_or_missing_cut_bond"
    return ""


def extract_edit_unit(
    smiles: str, decomp: Dict[str, Any], sites: Sequence[str]
) -> Tuple[Optional[str], str]:
    """Extract one connected component with one dummy per cut (including shared R1/R2)."""
    specs, err = edit_unit_cut_specs(smiles, decomp, sites)
    if err:
        return None, err
    can = decomp["canonical_smiles"]
    mol = Chem.MolFromSmiles(can)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    core = set(parse_index_list(decomp.get("core_atom_indices", "")))
    starts = [s["fragment_idx"] for s in specs]
    atoms = set()
    stack = list(starts)
    while stack:
        idx = stack.pop()
        if idx in atoms or idx in core:
            continue
        atoms.add(idx)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors())
    if not all(s["fragment_idx"] in atoms for s in specs):
        return None, "cuts_do_not_share_component"
    specified = {frozenset((s["core_idx"], s["fragment_idx"])) for s in specs}
    boundary = {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in mol.GetBonds()
        if (b.GetBeginAtomIdx() in atoms) != (b.GetEndAtomIdx() in atoms)
    }
    if boundary != specified:
        return None, "unrepresented_component_boundary:" + ",".join(
            "-".join(map(str, sorted(e)))
            for e in sorted(boundary - specified, key=lambda e: sorted(e))
        )
    rw = Chem.RWMol()
    mapping = {}
    for idx in sorted(atoms):
        a = Chem.Atom(mol.GetAtomWithIdx(idx))
        a.SetAtomMapNum(0)
        mapping[idx] = rw.AddAtom(a)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in mapping and b in mapping:
            rw.AddBond(mapping[a], mapping[b], bond.GetBondType())
    for spec in specs:
        dummy = Chem.Atom(0)
        dummy.SetAtomMapNum(RSITE_LABELS[spec["site"]])
        di = rw.AddAtom(dummy)
        rw.AddBond(
            di,
            mapping[spec["fragment_idx"]],
            mol.GetBondBetweenAtoms(spec["core_idx"], spec["fragment_idx"]).GetBondType(),
        )
    try:
        out = rw.GetMol()
        neighbor_map = {
            idx: {
                n.GetIdx(): mapping[n.GetIdx()]
                for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                if n.GetIdx() in mapping
            }
            for idx in mapping
        }
        for spec in specs:
            neighbor_map[spec["fragment_idx"]][spec["core_idx"]] = next(
                a.GetIdx()
                for a in out.GetAtoms()
                if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == RSITE_LABELS[spec["site"]]
            )
        _preserve_tetrahedral_parity(mol, out, mapping, neighbor_map)
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, canonical=True, isomericSmiles=True), ""
    except Exception as exc:
        return None, f"unit_extract_sanitize_failed:{exc}"


def apply_edit_unit(
    reference_smiles: str,
    decomp: Dict[str, Any],
    sites: Sequence[str],
    fragment: str,
    allow_attachment_element_change: bool = False,
) -> Tuple[Optional[str], str]:
    """Replace one complete unit using site dummy labels and the reference cut bonds.

    The optional element change only relaxes the source attachment-element comparison;
    label identity, cut count, sanitization, edit scope and stereo checks still apply.
    """
    specs, err = edit_unit_cut_specs(reference_smiles, decomp, sites)
    if err:
        return None, err
    if not sites or len(sites) > 2:
        return None, "unsupported_edit_unit_size"
    frag = Chem.MolFromSmiles(fragment)
    if frag is None or len(Chem.GetMolFrags(frag)) != 1:
        return None, "invalid_or_disconnected_fragment"
    labels = {RSITE_LABELS[s] for s in sites}
    dummies = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
    if (
        len(dummies) != len(labels)
        or {a.GetAtomMapNum() for a in dummies} != labels
        or any(a.GetDegree() != 1 for a in dummies)
    ):
        return None, "dummy_labels_or_degrees_mismatch"
    mol = Chem.MolFromSmiles(decomp["canonical_smiles"])
    Chem.Kekulize(mol, clearAromaticFlags=True)
    frag = Chem.Mol(frag)
    Chem.Kekulize(frag, clearAromaticFlags=True)
    dummies = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
    core = set(parse_index_list(decomp.get("core_atom_indices", "")))
    old_atoms = set()
    stack = [s["fragment_idx"] for s in specs]
    while stack:
        idx = stack.pop()
        if idx in old_atoms or idx in core:
            continue
        old_atoms.add(idx)
        stack.extend(n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors())
    if not all(s["fragment_idx"] in old_atoms for s in specs):
        return None, "cuts_do_not_share_component"
    specified = {frozenset((s["core_idx"], s["fragment_idx"])) for s in specs}
    boundary = {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in mol.GetBonds()
        if (b.GetBeginAtomIdx() in old_atoms) != (b.GetEndAtomIdx() in old_atoms)
    }
    if boundary != specified:
        return None, "unrepresented_component_boundary:" + ",".join(
            "-".join(map(str, sorted(e)))
            for e in sorted(boundary - specified, key=lambda e: sorted(e))
        )
    rw = Chem.RWMol()
    old_map = {}
    for idx in range(mol.GetNumAtoms()):
        if idx not in old_atoms:
            a = Chem.Atom(mol.GetAtomWithIdx(idx))
            a.SetAtomMapNum(0)
            old_map[idx] = rw.AddAtom(a)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in old_map and b in old_map:
            rw.AddBond(old_map[a], old_map[b], bond.GetBondType())
    frag_map = {}
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() != 0:
            a = Chem.Atom(atom)
            a.SetAtomMapNum(0)
            frag_map[atom.GetIdx()] = rw.AddAtom(a)
    for bond in frag.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in frag_map and b in frag_map:
            rw.AddBond(frag_map[a], frag_map[b], bond.GetBondType())
    for spec in specs:
        dummy = next(a for a in dummies if a.GetAtomMapNum() == RSITE_LABELS[spec["site"]])
        nbr = dummy.GetNeighbors()[0]
        if not allow_attachment_element_change and nbr.GetSymbol() != spec["fragment_element"]:
            return None, f"{spec['site']}_attachment_element_mismatch"
        bond_type = mol.GetBondBetweenAtoms(spec["core_idx"], spec["fragment_idx"]).GetBondType()
        rw.AddBond(old_map[spec["core_idx"]], frag_map[nbr.GetIdx()], bond_type)
    try:
        out = rw.GetMol()
        old_neighbors = {
            idx: {
                n.GetIdx(): old_map[n.GetIdx()]
                for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                if n.GetIdx() in old_map
            }
            for idx in old_map
        }
        frag_neighbors = {
            idx: {
                n.GetIdx(): frag_map[n.GetIdx()]
                for n in frag.GetAtomWithIdx(idx).GetNeighbors()
                if n.GetIdx() in frag_map
            }
            for idx in frag_map
        }
        for spec in specs:
            dummy = next(a for a in dummies if a.GetAtomMapNum() == RSITE_LABELS[spec["site"]])
            nbr_idx = dummy.GetNeighbors()[0].GetIdx()
            old_neighbors[spec["core_idx"]][spec["fragment_idx"]] = frag_map[nbr_idx]
            frag_neighbors[nbr_idx][dummy.GetIdx()] = old_map[spec["core_idx"]]
        _preserve_tetrahedral_parity(mol, out, old_map, old_neighbors)
        _preserve_tetrahedral_parity(frag, out, frag_map, frag_neighbors)
        scope_error = _check_mapped_edit_scope(mol, out, old_map, old_neighbors, specs, frag_map)
        if scope_error:
            return None, "edit_scope_failed:" + scope_error
        Chem.SanitizeMol(out)
        Chem.AssignStereochemistry(out, cleanIt=True, force=True)
        return Chem.MolToSmiles(out, canonical=True, isomericSmiles=True), ""
    except Exception as exc:
        return None, f"unit_apply_sanitize_failed:{exc}"


def identity(mol):
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def complexity(mol):
    carbon = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.IsInRing()}
    longest = 0
    for start in carbon:
        queue = deque([(start, 1)])
        seen = {start}
        while queue:
            atom, depth = queue.popleft()
            longest = max(longest, depth)
            for neighbor in mol.GetAtomWithIdx(atom).GetNeighbors():
                idx = neighbor.GetIdx()
                if idx in carbon and idx not in seen:
                    seen.add(idx)
                    queue.append((idx, depth + 1))
    return {
        "heavy": mol.GetNumHeavyAtoms(),
        "rotatable": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "acyclic_carbon_path": longest,
        "branches": sum(a.GetIdx() in carbon and a.GetDegree() >= 3 for a in mol.GetAtoms()),
        "stereocenters": len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
    }


@lru_cache(maxsize=4096)
def reference_spec(smiles, serialized_cuts):
    mol = Chem.MolFromSmiles(smiles)
    canonical = identity(mol)
    mol = Chem.MolFromSmiles(canonical)
    cuts = json.loads(serialized_cuts)
    blocked = {frozenset((c["core_idx"], c["fragment_idx"])) for c in cuts}
    removed = set()
    todo = [c["fragment_idx"] for c in cuts]
    while todo:
        idx = todo.pop()
        if idx in removed:
            continue
        removed.add(idx)
        for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
            j = neighbor.GetIdx()
            if frozenset((idx, j)) not in blocked:
                todo.append(j)
    core = set(range(mol.GetNumAtoms())) - removed
    if not core or any(c["core_idx"] not in core for c in cuts):
        raise ValueError("Reference cut does not isolate the edit unit")
    decomp = {"canonical_smiles": canonical, "core_atom_indices": ",".join(map(str, sorted(core)))}
    for c in cuts:
        a, b = c["core_idx"], c["fragment_idx"]
        if (
            mol.GetAtomWithIdx(a).GetSymbol() != c["core_element"]
            or mol.GetAtomWithIdx(b).GetSymbol() != c["fragment_element"]
        ):
            raise ValueError("Reference cut atom identity mismatch")
        if str(mol.GetBondBetweenAtoms(a, b).GetBondType()) != c["bond_type"]:
            raise ValueError("Reference cut bond mismatch")
        decomp[c["site"] + "_attachment_atom"] = f"{a}-{b}"
    return decomp


def assemble(meta, fragment):
    reference = meta["reference_ligand_smiles"]
    cuts = meta["reference_cuts"]
    decomp = reference_spec(reference, json.dumps(cuts, sort_keys=True))
    return apply_edit_unit(reference, decomp, meta["unit_sites"], fragment)


@lru_cache(maxsize=1024)
def desc(s):
    m = Chem.MolFromSmiles(s)
    possible = Chem.FindPotentialStereo(m)
    missing = [(str(x.type), x.centeredOn) for x in possible if str(x.specified) != "Specified"]
    legacy = [
        i for i, label in Chem.FindMolChiralCenters(m, includeUnassigned=True) if label == "?"
    ]
    atoms = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 15]
    return m, atoms, missing, legacy


def phosphorus_isomers(sm):
    m, atoms, unk, leg = desc(sm)
    if len(atoms) != 1 or leg != atoms or unk != [("Atom_Tetrahedral", atoms[0])]:
        return {}
    idx = atoms[0]
    p = m.GetAtomWithIdx(idx)
    if (
        p.GetFormalCharge() != 0
        or p.GetDegree() != 3
        or p.GetTotalNumHs() != 0
        or any(b.GetBondType() != Chem.BondType.SINGLE for b in p.GetBonds())
    ):
        return {}
    if not check_target_2oxazoline(sm)["pass"]:
        return {}
    vals = {}
    for tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
        v = Chem.Mol(m)
        v.GetAtomWithIdx(idx).SetChiralTag(tag)
        Chem.SanitizeMol(v)
        Chem.AssignStereochemistry(v, cleanIt=True, force=True)
        can = identity(v)
        w, pa, un, le = desc(can)
        if un or le or len(pa) != 1 or not check_target_2oxazoline(can)["pass"]:
            return {}
        w = Chem.Mol(w)
        rdCIPLabeler.AssignCIPLabels(w)
        a = w.GetAtomWithIdx(pa[0])
        if not a.HasProp("_CIPCode"):
            return {}
        label = a.GetProp("_CIPCode")
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        Chem.AssignStereochemistry(w, cleanIt=True, force=True)
        if identity(w) != identity(m):
            raise ValueError("Failed phosphorus round trip")
        vals[label] = can
    if set(vals) != {"R", "S"} or vals["R"] == vals["S"]:
        return {}
    return vals
