"""Deterministically generate `open_problems/thermorna_web/src/data/verifiedData.ts`
directly from locked ThermoRNA JSON/CSV results and live Rust Turner-2004 partition-function profiles.

100% non-pathogen 4-preset web suite:
  - hEPO (UniProt P01588, 579 nt)
  - eGFP (PERSIST-seq ModernaRef eGFP, 852 nt)
  - Firefly_Luciferase (UniProt P08659, 1,650 nt)
  - Human_CFTR (UniProt P13569, 4,440 nt)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import thermorna_rs

from thermorna.data import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
WEB_OUT = PROJECT_ROOT.parent / "thermorna_web" / "src" / "data" / "verifiedData.ts"


def _design_category(label: str) -> str:
    if label.startswith("ThermoRNA-Pareto"):
        return "pareto"
    if label == "CAI-Optimal":
        return "cai"
    if label.startswith("CAI-Optimal"):
        return "cai_safe"
    if label.startswith("MFE-Only"):
        return "mfe"
    if label.startswith("ModernaRef"):
        return "moderna"
    return "lattice"


def _quantize_1000(arr: np.ndarray) -> List[int]:
    return [int(round(float(x) * 1000.0)) for x in arr]


def _bin_series(arr: np.ndarray, n_bins: int = 120) -> List[int]:
    n = len(arr)
    edges = np.linspace(0, n, n_bins + 1)
    out = []
    for b in range(n_bins):
        i0 = int(round(edges[b]))
        i1 = max(i0 + 1, int(round(edges[b + 1])))
        out.append(int(round(float(np.mean(arr[i0:i1])) * 1000.0)))
    return out


def _build_preset_entry(
    target_id: str,
    name: str,
    full_name: str,
    short_name: str,
    uniprot: str,
    flagship_label: str,
    balanced_label: str,
    high_cai_label: str,
    moderna_note: str | None,
    tinfo: Dict,
) -> Dict:
    designs_raw = tinfo["designs"]
    by_label = {d["label"]: d for d in designs_raw}
    flag_d = by_label[flagship_label]
    cai_d = by_label["CAI-Optimal"]
    bal_d = by_label[balanced_label]
    hc_d = by_label[high_cai_label]

    seq_flag = flag_d["sequence"]
    seq_cai = cai_d["sequence"]

    # Exact 120-nt 5'-window MFE for clean SVG stem-loop engraving
    pf_120_mfe = thermorna_rs.fold_partition_py(seq_flag[:120], 37.0, 0, 1e-4, True)
    mfe_struct_120 = str(pf_120_mfe["mfe_structure"])

    # Full-CDS exact Rust banded (W=150) partition functions at 24C, 37C, 50C
    pf24 = thermorna_rs.fold_partition_py(seq_flag, 24.0, 150, 1e-3, False)
    pf37 = thermorna_rs.fold_partition_py(seq_flag, 37.0, 150, 1e-3, False)
    pf50 = thermorna_rs.fold_partition_py(seq_flag, 50.0, 150, 1e-3, False)
    pf_cai_37 = thermorna_rs.fold_partition_py(seq_cai, 37.0, 150, 1e-3, False)

    # Extract mechanistic hydrolysis profile via batch extractor (single seq)
    mt = thermorna_rs.extract_batch_multitemp_py([seq_flag], 150, 1e-3, 4)[0]
    hyd37_full = np.asarray(mt["hyd_37"], dtype=np.float64)

    p24 = np.asarray(pf24["p_unpaired"], dtype=np.float64)
    p37 = np.asarray(pf37["p_unpaired"], dtype=np.float64)
    p50 = np.asarray(pf50["p_unpaired"], dtype=np.float64)
    cai_p37 = np.asarray(pf_cai_37["p_unpaired"], dtype=np.float64)

    p_deep = np.asarray(pf37["p_paired_deep"], dtype=np.float64)
    p_close = np.asarray(pf37["p_paired_closing"], dtype=np.float64)
    p_hp = np.asarray(pf37["p_hp"], dtype=np.float64)
    p_int = np.asarray(pf37["p_int"], dtype=np.float64)
    p_bulge = np.asarray(pf37["p_bulge"], dtype=np.float64)
    p_ml = np.asarray(pf37["p_ml"], dtype=np.float64)
    p_ext = np.asarray(pf37["p_ext"], dtype=np.float64)

    # Choose an informative defaultFocusNt (1-indexed within 1..120, peak thermal melting delta in CDS body 37..115 or max hyd37)
    delta_body = p50[36:115] - p24[36:115]
    default_focus = 37 + int(np.argmax(delta_body))
    if target_id == "hEPO":
        default_focus = 31

    designs_out = []
    for d in designs_raw:
        designs_out.append(
            {
                "label": d["label"],
                "category": _design_category(d["label"]),
                "lengthNt": int(d["length_nt"]),
                "cai": float(d["cai"]),
                "mfeDg37": float(d["mfe_dg_37"]),
                "ensembleDg37": float(d["ensemble_dg_37"]),
                "ensembleDg50": float(d["ensemble_dg_50"]),
                "aup37": float(d["aup_37"]),
                "aup50": float(d["aup_50"]),
                "hydPerNt37": float(d["hyd_per_nt_37"]),
                "hydPerNt50": float(d["hyd_per_nt_50"]),
                "relHalfLife37": float(d["rel_half_life_37_vs_cai"]),
                "relHalfLife50": float(d["rel_half_life_50_vs_cai"]),
                "dg5pInit": float(d["dg_5p_init"]),
                "aup5pInit": float(d["aup_5p_init"]),
                "gcPct": float(d["gc_pct"]),
                "uPct": float(d["u_pct"]),
                "upaCount": int(d["upa_count"]),
                "maxHomopolymer": int(d["max_homopolymer"]),
                "isPareto3Obj": bool(d["is_pareto_3obj"]),
            }
        )

    return {
        "id": target_id,
        "name": name,
        "fullName": full_name,
        "shortName": short_name,
        "uniprot": uniprot,
        "lengthNt": int(tinfo["cds_len_nt"]),
        "proteinLenAa": int(tinfo["protein_len_aa"]),
        "flagshipLabel": flagship_label,
        "balancedLabel": balanced_label,
        "highCaiLabel": high_cai_label,
        "modernaNote": moderna_note,
        "defaultFocusNt": int(default_focus),
        "flagshipSequence": seq_flag,
        "caiSequence": seq_cai,
        "balancedSequence": bal_d["sequence"],
        "highCaiSequence": hc_d["sequence"],
        "designs": designs_out,
        "window120": {
            "mfeStructure": mfe_struct_120,
            "p24": _quantize_1000(p24[:120]),
            "p37": _quantize_1000(p37[:120]),
            "p50": _quantize_1000(p50[:120]),
            "caiP37": _quantize_1000(cai_p37[:120]),
            "pDeep": _quantize_1000(p_deep[:120]),
            "pClose": _quantize_1000(p_close[:120]),
            "pHp": _quantize_1000(p_hp[:120]),
            "pInt": _quantize_1000(p_int[:120]),
            "pBulge": _quantize_1000(p_bulge[:120]),
            "pMl": _quantize_1000(p_ml[:120]),
            "pExt": _quantize_1000(p_ext[:120]),
            "hyd37": [round(float(x), 3) for x in hyd37_full[:120]],
        },
        "fullStrandBinned": {
            "bins": 120,
            "p24": _bin_series(p24, 120),
            "p37": _bin_series(p37, 120),
            "p50": _bin_series(p50, 120),
            "caiP37": _bin_series(cai_p37, 120),
            "pDeep": _bin_series(p_deep, 120),
            "pClose": _bin_series(p_close, 120),
            "pHp": _bin_series(p_hp, 120),
            "pInt": _bin_series(p_int, 120),
            "pBulge": _bin_series(p_bulge, 120),
            "pMl": _bin_series(p_ml, 120),
            "pExt": _bin_series(p_ext, 120),
        },
    }


def main() -> None:
    pareto = json.loads((RESULTS_DIR / "pareto_therapeutic_designs.json").read_text())
    ood = json.loads((RESULTS_DIR / "ood_benchmarks.json").read_text())
    zs = json.loads((RESULTS_DIR / "cross_dataset_zero_shot.json").read_text())
    vp = json.loads((RESULTS_DIR / "vienna_parity_benchmark.json").read_text())

    # Pick best feasible Pareto design for Human_CFTR dynamically (ColdChain or UltraStable)
    cftr_designs = pareto["targets"]["Human_CFTR"]["designs"]
    cftr_feasible = [d for d in cftr_designs if d["label"].startswith("ThermoRNA-Pareto") and d["is_pareto_3obj"]]
    cftr_best = max(cftr_feasible, key=lambda d: d["rel_half_life_50_vs_cai"])["label"]

    egfp_designs = pareto["targets"]["eGFP"]["designs"]
    egfp_flag = next(d for d in egfp_designs if d["label"] == "ThermoRNA-Pareto-UltraStable")
    egfp_mod = next(d for d in egfp_designs if d["label"].startswith("ModernaRef"))
    vs_mod = egfp_flag["rel_half_life_50_vs_cai"] / egfp_mod["rel_half_life_50_vs_cai"]

    specs = [
        ("hEPO", "Human EPO (hEPO)", "Human Erythropoietin (hEPO)", "hEPO", "P01588",
         "ThermoRNA-Pareto-ColdChain", "ThermoRNA-Pareto-Balanced", "ThermoRNA-Pareto-HighCAI", None),
        ("eGFP", "Enhanced GFP (eGFP)", "Enhanced GFP (PERSIST-seq ModernaRef eGFP)", "eGFP", "PERSIST-seq",
         "ThermoRNA-Pareto-UltraStable", "ThermoRNA-Pareto-Balanced", "ThermoRNA-Pareto-HighCAI",
         f"({vs_mod:.2f}× vs. ModernaRef)"),
        ("Firefly_Luciferase", "Firefly Luciferase", "Firefly Luciferase (Photinus pyralis)", "Luciferase", "P08659",
         "ThermoRNA-Pareto-ColdChain", "ThermoRNA-Pareto-Balanced", "ThermoRNA-Pareto-HighCAI", None),
        ("Human_CFTR", "Human CFTR", "Human CFTR (Cystic Fibrosis Transmembrane Conductance Regulator)", "CFTR", "P13569",
         cftr_best, "ThermoRNA-Pareto-Balanced", "ThermoRNA-Pareto-HighCAI", None),
    ]

    presets = []
    for sp in specs:
        tid = sp[0]
        presets.append(_build_preset_entry(*sp, pareto["targets"][tid]))

    m107 = ood["openvaccine_107_cluster_ood_test"]
    m130 = ood["openvaccine_130_private_test_91nt"]
    pers = zs["persist_233_zero_shot"]["in_solution_kdeg_pcr_sup"]

    benchmarks = {
        "ood107": [
            {
                "label": "ThermoRNA Hybrid",
                "mcrmse": round(m107["ThermoRNA-Hybrid (Multi-Temp)"]["mcrmse"], 4),
                "mcrmse130": round(m130["ThermoRNA-Hybrid (Multi-Temp)"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["ThermoRNA-Hybrid (Multi-Temp)"]["mcrmse_ci95"]],
                "tone": "pine",
                "highlight": True,
            },
            {
                "label": "ThermoRNA Physics",
                "mcrmse": round(m107["ThermoRNA-Physics (HistGBDT)"]["mcrmse"], 4),
                "mcrmse130": round(m130["ThermoRNA-Physics (HistGBDT)"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["ThermoRNA-Physics (HistGBDT)"]["mcrmse_ci95"]],
                "tone": "pineSoft",
                "highlight": True,
            },
            {
                "label": "ThermoRNA Linear",
                "mcrmse": round(m107["ThermoRNA-Physics (Ridge)"]["mcrmse"], 4),
                "mcrmse130": round(m130["ThermoRNA-Physics (Ridge)"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["ThermoRNA-Physics (Ridge)"]["mcrmse_ci95"]],
                "tone": "ink",
                "highlight": False,
            },
            {
                "label": "Sequence-only AI",
                "mcrmse": round(m107["Seq-Only Neural (Conv+Trans)"]["mcrmse"], 4),
                "mcrmse130": round(m130["Seq-Only Neural (Conv+Trans)"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["Seq-Only Neural (Conv+Trans)"]["mcrmse_ci95"]],
                "tone": "cobalt",
                "highlight": False,
            },
            {
                "label": "DegScore 2.1",
                "mcrmse": round(m107["DegScore-2.1 (Published)"]["mcrmse"], 4),
                "mcrmse130": round(m130["DegScore-2.1 (Published)"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["DegScore-2.1 (Published)"]["mcrmse_ci95"]],
                "tone": "muted",
                "highlight": False,
            },
            {
                "label": "ViennaRNA",
                "mcrmse": round(m107["ViennaRNA-AUP"]["mcrmse"], 4),
                "mcrmse130": round(m130["ViennaRNA-AUP"]["mcrmse"], 4),
                "ci95": [round(x, 4) for x in m107["ViennaRNA-AUP"]["mcrmse_ci95"]],
                "tone": "terracottaMuted",
                "highlight": False,
            },
        ],
        "persistSeq": [
            {
                "label": "ThermoRNA Physics",
                "pearsonR": round(pers["ThermoRNA-Physics Ridge SUP (Zero-Shot)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["ThermoRNA-Physics Ridge SUP (Zero-Shot)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "pine",
                "highlight": True,
            },
            {
                "label": "ThermoRNA Hybrid",
                "pearsonR": round(pers["ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "pineSoft",
                "highlight": True,
            },
            {
                "label": "OpenVaccine #1 (Nullrecurrent)",
                "pearsonR": round(pers["Nullrecurrent SUP (Kaggle #1, Published)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["Nullrecurrent SUP (Kaggle #1, Published)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "cobalt",
                "highlight": False,
            },
            {
                "label": "OpenVaccine #2 (Kazuki2)",
                "pearsonR": round(pers["Kazuki2 SUP (Kaggle #2, Published)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["Kazuki2 SUP (Kaggle #2, Published)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "muted",
                "highlight": False,
            },
            {
                "label": "DegScore 2.1",
                "pearsonR": round(pers["DegScore 2.1 SUP (Published)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["DegScore 2.1 SUP (Published)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "muted",
                "highlight": False,
            },
            {
                "label": "ViennaRNA",
                "pearsonR": round(pers["ViennaRNA SUP (Published)"]["vs_kdeg_in_solution"]["pearson_r"], 4),
                "spearmanRho": round(pers["ViennaRNA SUP (Published)"]["vs_kdeg_in_solution"]["spearman_rho"], 4),
                "tone": "terracottaMuted",
                "highlight": False,
            },
        ],
        "viennaParity": {
            "r37": round(vp["temperatures"]["37C"]["p_unpaired_mean_pearson_r"], 4),
            "r24": round(vp["temperatures"]["24C"]["p_unpaired_mean_pearson_r"], 4),
            "r50": round(vp["temperatures"]["50C"]["p_unpaired_mean_pearson_r"], 4),
            "maxConservationErr": vp["temperatures"]["50C"]["max_7state_conservation_error"],
        },
    }

    header = """// Verified experimental benchmark numbers & exact Turner-2004 Rust partition-function profiles
// Extracted directly from results/{ood_benchmarks.json, cross_dataset_zero_shot.json,
// vienna_parity_benchmark.json, pareto_therapeutic_summary.csv, pareto_therapeutic_designs.json}.

export type TargetId = 'hEPO' | 'eGFP' | 'Firefly_Luciferase' | 'Human_CFTR';

export type DesignCategory = 'pareto' | 'cai' | 'cai_safe' | 'mfe' | 'moderna' | 'lattice';

export interface TherapeuticDesignPoint {
  label: string;
  category: DesignCategory;
  lengthNt: number;
  cai: number;
  mfeDg37: number;
  ensembleDg37: number;
  ensembleDg50: number;
  aup37: number;
  aup50: number;
  hydPerNt37: number;
  hydPerNt50: number;
  relHalfLife37: number;
  relHalfLife50: number;
  dg5pInit: number;
  aup5pInit: number;
  gcPct: number;
  uPct: number;
  upaCount: number;
  maxHomopolymer: number;
  isPareto3Obj: boolean;
}

export interface QuantizedProfile120 {
  mfeStructure: string;
  p24: number[];
  p37: number[];
  p50: number[];
  caiP37: number[];
  pDeep: number[];
  pClose: number[];
  pHp: number[];
  pInt: number[];
  pBulge: number[];
  pMl: number[];
  pExt: number[];
  hyd37: number[];
}

export interface BinnedStrandProfile {
  bins: number;
  p24: number[];
  p37: number[];
  p50: number[];
  caiP37: number[];
  pDeep: number[];
  pClose: number[];
  pHp: number[];
  pInt: number[];
  pBulge: number[];
  pMl: number[];
  pExt: number[];
}

export interface TherapeuticPreset {
  id: TargetId;
  name: string;
  fullName: string;
  shortName: string;
  uniprot: string;
  lengthNt: number;
  proteinLenAa: number;
  flagshipLabel: string;
  balancedLabel: string;
  highCaiLabel: string;
  modernaNote: string | null;
  defaultFocusNt: number;
  flagshipSequence: string;
  caiSequence: string;
  balancedSequence: string;
  highCaiSequence: string;
  designs: TherapeuticDesignPoint[];
  window120: QuantizedProfile120;
  fullStrandBinned: BinnedStrandProfile;
}

export interface OodBenchmarkRow {
  label: string;
  mcrmse: number;
  mcrmse130: number;
  ci95: [number, number];
  tone: 'pine' | 'pineSoft' | 'ink' | 'cobalt' | 'muted' | 'terracottaMuted';
  highlight: boolean;
}

export interface PersistBenchmarkRow {
  label: string;
  pearsonR: number;
  spearmanRho: number;
  tone: 'pine' | 'pineSoft' | 'cobalt' | 'muted' | 'terracottaMuted';
  highlight: boolean;
}

export interface GlossaryItem {
  term: string;
  definition: string;
}

export const THERAPEUTIC_PRESETS: TherapeuticPreset[] = """

    footer = """

export const PRESET_BY_ID: Record<TargetId, TherapeuticPreset> = THERAPEUTIC_PRESETS.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<TargetId, TherapeuticPreset>,
);

export const GLOSSARY_ITEMS: GlossaryItem[] = [
  {
    term: 'Exposed loop risk (AUP)',
    definition:
      'Average unpaired probability across the mRNA strand. Bases sitting loose in single-stranded loops are free to bend into the 180° geometry where water and Mg²⁺ snap the RNA backbone.',
  },
  {
    term: 'Stem-loop shielding',
    definition:
      'Pairing complementary bases (especially strong G–C rungs) locks the RNA sugar-phosphate backbone into a rigid A-form helix, suppressing spontaneous chemical cleavage relative to exposed single-stranded loops.',
  },
  {
    term: "5' start gate (5'-AUG window)",
    definition:
      'The first ~30–45 bases surrounding the AUG start signal. Keeping this gate weakly folded (less negative ΔG) facilitates ribosome recruitment and initiation.',
  },
  {
    term: 'Trade-off (Pareto) codon frontier',
    definition:
      'Because multiple three-letter RNA codons encode the exact same amino acid, ThermoRNA trades off modeled 50°C stability against human codon readability (CAI) without changing a single amino acid of the protein.',
  },
  {
    term: '7-state Boltzmann decomposition',
    definition:
      "Exact partition-function probability that each base sits in a deep stem, stem edge, hairpin loop, internal loop, bulge, multiloop junction, or open 5'/3' tail — summing strictly to 1.000 at every temperature.",
  },
  {
    term: 'Homopolymer guardrail (≤ 4 nt)',
    definition:
      'Limits runs of identical letters (such as AAAAA or CCCCC) to at most four nucleotides in a row so DNA templates synthesize cleanly and RNA polymerases do not slip during manufacturing.',
  },
  {
    term: 'Codon Adaptation Index (CAI) & MFE',
    definition:
      'CAI measures how closely an mRNA uses preferred human codons (1.00 = maximal). MFE (Minimum Free Energy) is the single tightest folded state — optimizing MFE alone often locks the 5′-AUG start gate shut.',
  },
];
"""

    content = (
        header
        + json.dumps(presets, indent=2)
        + ";\n\nexport const BENCHMARKS: {\n  ood107: OodBenchmarkRow[];\n  persistSeq: PersistBenchmarkRow[];\n  viennaParity: {\n    r37: number;\n    r24: number;\n    r50: number;\n    maxConservationErr: number;\n  };\n} = "
        + json.dumps(benchmarks, indent=2)
        + ";"
        + footer
    )
    WEB_OUT.write_text(content)
    print(f"Wrote {WEB_OUT} ({len(content):,} bytes) with presets: {[p['id'] for p in presets]}")


if __name__ == "__main__":
    main()
