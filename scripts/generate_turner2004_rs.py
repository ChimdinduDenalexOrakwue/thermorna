"""Generate compile-time Rust Turner-2004 parameter tables from rna_turner2004.par.

Source: Mathews et al. (PNAS 2004) / Turner & Mathews (NAR 2010) nearest-neighbor
RNA thermodynamic parameters (`rna_turner2004.par`).
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAR_PATH = PROJECT_ROOT / "data" / "raw" / "rna_turner2004.par"
OUT_PATH = PROJECT_ROOT / "rust" / "src" / "turner2004_data.rs"

INF_VAL = 10_000_000


def parse_par(path: Path) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    cur = None
    for line in path.read_text().splitlines():
        if line.startswith("#END"):
            break
        if line.startswith("# "):
            cur = line[2:].strip()
            sections[cur] = []
            continue
        if cur is None or line.startswith("#"):
            continue
        cleaned = re.sub(r"/\*.*?\*/", "", line).strip()
        if cleaned:
            sections[cur].extend(cleaned.split())
    return sections


def to_i32_list(tokens: list[str]) -> list[int]:
    out = []
    for t in tokens:
        if t.upper() in ("INF", "DEF"):
            out.append(INF_VAL)
        else:
            out.append(int(t))
    return out


def fmt_array(name: str, vals: list[int], cols: int = 12) -> str:
    kw = "static" if len(vals) >= 1000 else "const"
    lines = [f"pub {kw} {name}: [i32; {len(vals)}] = ["]
    for i in range(0, len(vals), cols):
        chunk = ", ".join(f"{v}" for v in vals[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("];")
    return "\n".join(lines)


def fmt_special_loops(name: str, tokens: list[str]) -> str:
    assert len(tokens) % 3 == 0
    entries = []
    for i in range(0, len(tokens), 3):
        seq = tokens[i]
        dg = int(tokens[i + 1])
        dh = int(tokens[i + 2])
        entries.append(f'    (b"{seq}", {dg}, {dh}),')
    n = len(entries)
    seq_len = len(tokens[0])
    body = "\n".join(entries)
    return f"pub const {name}: [(&[u8; {seq_len}], i32, i32); {n}] = [\n{body}\n];"


def main() -> None:
    sec = parse_par(PAR_PATH)
    parts = [
        "// Auto-generated from Turner 2004 RNA nearest-neighbor thermodynamic parameters.",
        "// Units: 10 cal/mol (dcal/mol), i.e., 100 = 1.00 kcal/mol.",
        "#![allow(clippy::unreadable_literal)]",
        "",
        f"pub const INF_ENERGY: i32 = {INF_VAL};",
        "",
    ]

    int_sections = [
        ("STACK_37", "stack", 49),
        ("STACK_H", "stack_enthalpies", 49),
        ("MISMATCH_HAIRPIN_37", "mismatch_hairpin", 175),
        ("MISMATCH_HAIRPIN_H", "mismatch_hairpin_enthalpies", 175),
        ("MISMATCH_INTERNAL_37", "mismatch_internal", 175),
        ("MISMATCH_INTERNAL_H", "mismatch_internal_enthalpies", 175),
        ("MISMATCH_INTERNAL_1N_37", "mismatch_internal_1n", 175),
        ("MISMATCH_INTERNAL_1N_H", "mismatch_internal_1n_enthalpies", 175),
        ("MISMATCH_INTERNAL_23_37", "mismatch_internal_23", 175),
        ("MISMATCH_INTERNAL_23_H", "mismatch_internal_23_enthalpies", 175),
        ("MISMATCH_MULTI_37", "mismatch_multi", 175),
        ("MISMATCH_MULTI_H", "mismatch_multi_enthalpies", 175),
        ("MISMATCH_EXTERIOR_37", "mismatch_exterior", 175),
        ("MISMATCH_EXTERIOR_H", "mismatch_exterior_enthalpies", 175),
        ("DANGLE5_37", "dangle5", 35),
        ("DANGLE5_H", "dangle5_enthalpies", 35),
        ("DANGLE3_37", "dangle3", 35),
        ("DANGLE3_H", "dangle3_enthalpies", 35),
        ("INT11_37", "int11", 1225),
        ("INT11_H", "int11_enthalpies", 1225),
        ("INT21_37", "int21", 6125),
        ("INT21_H", "int21_enthalpies", 6125),
        ("INT22_37", "int22", 9216),
        ("INT22_H", "int22_enthalpies", 9216),
        ("HAIRPIN_37", "hairpin", 31),
        ("HAIRPIN_H", "hairpin_enthalpies", 31),
        ("BULGE_37", "bulge", 31),
        ("BULGE_H", "bulge_enthalpies", 31),
        ("INTERNAL_37", "internal", 31),
        ("INTERNAL_H", "internal_enthalpies", 31),
        ("ML_PARAMS", "ML_params", 6),
        ("NINIO_PARAMS", "NINIO", 3),
        ("MISC_PARAMS", "Misc", 4),
    ]

    for rust_name, sec_name, expected_len in int_sections:
        vals = to_i32_list(sec[sec_name])
        assert len(vals) == expected_len, f"{sec_name}: got {len(vals)}, expected {expected_len}"
        parts.append(fmt_array(rust_name, vals))
        parts.append("")

    parts.append(fmt_special_loops("TRILOOPS", sec["Triloops"]))
    parts.append("")
    parts.append(fmt_special_loops("TETRALOOPS", sec["Tetraloops"]))
    parts.append("")
    parts.append(fmt_special_loops("HEXALOOPS", sec["Hexaloops"]))
    parts.append("")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(parts))
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
