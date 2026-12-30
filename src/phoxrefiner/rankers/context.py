"""Serialize reaction conditions without introducing the ligand or labels."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

FIELD_TOKENS: list[str] = [
    "[CTX]",
    "[SUB1]",
    "[SUB2]",
    "[PRODUCT]",
    "[SOLVENT]",
    "[METAL]",
    "[TEMP]",
    "[TEMP_BIN]",
    "[METAL_EQ]",
    "[LIGAND_EQ]",
    "[MISSING]",
    "[MISSING_SUB1]",
    "[MISSING_SUB2]",
    "[MISSING_PRODUCT]",
    "[MISSING_SOLVENT]",
    "[MISSING_METAL]",
    "[MISSING_TEMP]",
    "[MISSING_METAL_EQ]",
    "[MISSING_LIGAND_EQ]",
]


def get_field(obj: dict[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in obj and obj.get(name) is not None:
            val = obj.get(name)
            if not (isinstance(val, str) and val.strip() == ""):
                return val
    return default


def _clean_token_value(v: Any) -> str:
    s = str(v).strip()
    return s.replace(" ", "_")


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v.strip() == ""


def _num_to_float(v: Any) -> float | None:
    if _is_missing(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _bin_numeric(v: float | None, width: float, prefix: str) -> str | None:
    if v is None:
        return None
    lo = math.floor(v / width) * width
    hi = lo + width
    if abs(width - int(width)) < 1e-8:
        return f"{prefix}{int(lo)}_{int(hi)}"
    return f"{prefix}{lo:.3g}_{hi:.3g}"


def _fmt_num(v: float | None) -> str | None:
    if v is None:
        return None
    return f"{v:.6g}"


def build_context_text(sample: dict[str, Any]) -> str:
    """Build field-aware text from reaction context only.

    This intentionally excludes reference/candidate ligand strings, ee labels,
    pair labels, and delta_ee. The scorer gets ligand identity only through the
    ligand graph encoder.
    """

    sub1 = get_field(sample, ["substrate1_smiles", "substrate1"])
    sub2 = get_field(sample, ["substrate2_smiles", "substrate2"])
    product = get_field(sample, ["product_smiles", "product"])
    solvent = get_field(sample, ["solvent"])
    metal = get_field(sample, ["metal_precursor", "metal", "metal_type"])
    temp = _num_to_float(get_field(sample, ["temperature_c", "temperature", "temp_bin_10c"]))
    metal_eq = _num_to_float(get_field(sample, ["metal_equiv"]))
    ligand_eq = _num_to_float(get_field(sample, ["ligand_equiv"]))

    parts: list[str] = ["[CTX]"]
    parts.extend(["[SUB1]", str(sub1) if not _is_missing(sub1) else "[MISSING_SUB1]"])
    parts.extend(["[SUB2]", str(sub2) if not _is_missing(sub2) else "[MISSING_SUB2]"])
    parts.extend(["[PRODUCT]", str(product) if not _is_missing(product) else "[MISSING_PRODUCT]"])

    if _is_missing(solvent):
        parts.extend(["[SOLVENT]", "[MISSING_SOLVENT]"])
    else:
        parts.extend(["[SOLVENT]", f"solvent__{_clean_token_value(solvent)}"])

    if _is_missing(metal):
        parts.extend(["[METAL]", "[MISSING_METAL]"])
    else:
        parts.extend(["[METAL]", f"metal__{_clean_token_value(metal)}"])

    if temp is None:
        parts.extend(["[TEMP]", "[MISSING_TEMP]", "[TEMP_BIN]", "[MISSING_TEMP]"])
    else:
        parts.extend(
            [
                "[TEMP]",
                f"temp__{_fmt_num(temp)}",
                "[TEMP_BIN]",
                _bin_numeric(temp, 10.0, "temp_bin__") or "[MISSING_TEMP]",
            ]
        )

    if metal_eq is None:
        parts.extend(["[METAL_EQ]", "[MISSING_METAL_EQ]"])
    else:
        parts.extend(
            [
                "[METAL_EQ]",
                f"metal_eq__{_fmt_num(metal_eq)}",
                _bin_numeric(metal_eq, 0.05, "metal_eq_bin__") or "",
            ]
        )

    if ligand_eq is None:
        parts.extend(["[LIGAND_EQ]", "[MISSING_LIGAND_EQ]"])
    else:
        parts.extend(
            [
                "[LIGAND_EQ]",
                f"ligand_eq__{_fmt_num(ligand_eq)}",
                _bin_numeric(ligand_eq, 0.05, "ligand_eq_bin__") or "",
            ]
        )

    return " ".join(x for x in parts if x)


def collect_condition_tokens(samples):
    """Extend the RXNFP vocabulary with the sorted train-only condition tokens."""
    return sorted(
        {
            token
            for sample in samples
            for token in build_context_text(sample).split()
            if token.startswith(
                (
                    "solvent__",
                    "metal__",
                    "temp__",
                    "temp_bin__",
                    "metal_eq__",
                    "metal_eq_bin__",
                    "ligand_eq__",
                    "ligand_eq_bin__",
                )
            )
        }
    )


def parse_metal_ligand_equiv(s: str | None) -> tuple[float | None, float | None]:
    if s is None:
        return None, None
    s = str(s).strip()
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*/\s*([0-9]*\.?[0-9]+)\s*$", s)
    if not m:
        return None, None
    metal_pct = float(m.group(1))
    ligand_pct = float(m.group(2))
    return metal_pct / 100.0, ligand_pct / 100.0


def context_sample(ctx):
    columns = (
        "substrate1_smiles",
        "substrate2_smiles",
        "product_smiles",
        "solvent",
        "metal_precursor",
        "temperature_c",
    )
    sample = {key: ctx.get(key) for key in columns}
    sample["metal_equiv"], sample["ligand_equiv"] = parse_metal_ligand_equiv(
        ctx.get("metal_loading")
    )
    return sample
