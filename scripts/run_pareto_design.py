"""Therapeutic mRNA Pareto Codon Design Benchmark Suite (`ThermoRNA-Pareto`).

Compares 10 design strategies across 5 real non-pathogen clinical & benchmark therapeutic proteins:
  1. hEPO (Human Erythropoietin, UniProt P01588, 193 aa / 579 nt)
  2. eGFP (PERSIST-seq ModernaRef eGFP, 284 aa / 852 nt; includes wet-lab ModernaRef CDS!)
  3. hFIX (Human Coagulation Factor IX, UniProt P00740, 461 aa / 1,383 nt)
  4. Firefly Luciferase (UniProt P08659, 550 aa / 1,650 nt)
  5. Human CFTR (UniProt P13569, 1,480 aa / 4,440 nt; multi-kilobase scaling benchmark)

Evaluates EVERY designed mRNA with:
  - Strict lossless amino-acid translation verification (`translate(cds) == protein`)
  - Exact Rust Turner-2004 multi-temperature (37C & 50C) 7-state Boltzmann hydrolysis & AUP
  - Exact 5'-AUG initiation window accessibility (`dG_5p_init`, `AUP_5p_init`)
  - Independent ViennaRNA 2.8.0 MFE + official Stanford DegScore 2.1 cross-validation!
  - Manufacturability & innate immunity (GC%, U%, UpA count, max homopolymer, local 36-nt stalling guard)
  - Exact manufacturability-feasible (`max_homopolymer <= 4`) 3-objective Pareto non-dominance.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import RNA
import thermorna_rs

from thermorna.data import PROJECT_ROOT, load_therapeutic_proteins, translate_rna
from thermorna.features import assign_bprna_loop_types, encode_degscore_window, load_degscore21_coeffs


def independent_vienna_degscore(seq: str, deg_coeffs: np.ndarray) -> Dict[str, float]:
    """Independent cross-check using ViennaRNA 2.8.0 MFE + official Stanford DegScore 2.1
    (Wayment-Steele et al., NAR 2021; exact intercept=1.122, k_deg_m=0.00217096, k_deg_b=0.05220887).
    """
    md = RNA.md()
    md.temperature = 37.0
    md.dangles = 2
    fc = RNA.fold_compound(seq, md)
    ss, mfe_dg = fc.mfe()
    loops = assign_bprna_loop_types(ss)
    X_deg = encode_degscore_window(seq, loops, window=12)
    deg_per_nt = X_deg @ deg_coeffs + 1.122
    deg_sum = float(np.sum(deg_per_nt))
    est_k_deg = 0.002170959651184987 * deg_sum + 0.05220886935630193
    est_hl_hrs = float(np.log(2.0) / max(est_k_deg, 1e-6))
    return {
        "vienna_mfe_dg_37": round(float(mfe_dg), 2),
        "degscore21_sum": round(deg_sum, 3),
        "degscore21_per_nt": round(float(np.mean(deg_per_nt)), 5),
        "degscore21_est_half_life_hrs": round(est_hl_hrs, 4),
    }


def compute_pareto_flags(rows: List[Dict], max_hp_feasible: int = 4) -> List[bool]:
    """Check 3-objective Pareto non-dominance strictly over manufacturable (`max_homopolymer <= 4`) designs:
      maximize (1) 50C relative chemical half-life (1 / hyd_per_nt_50)
      maximize (2) Human CAI
      maximize (3) 5'-initiation accessibility (dg_5p_init, higher = more open!)
    Any design violating `max_homopolymer <= max_hp_feasible` is marked infeasible (`False`)
    and excluded from dominating feasible candidates.
    """
    n = len(rows)
    feasible = [int(r["max_homopolymer"]) <= max_hp_feasible for r in rows]
    objs = np.array(
        [
            [
                1.0 / max(r["hyd_per_nt_50"], 1e-6),
                r["cai"],
                r["dg_5p_init"],
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    is_pareto = [False] * n
    for i in range(n):
        if not feasible[i]:
            continue
        dominated = False
        for j in range(n):
            if i == j or not feasible[j]:
                continue
            if np.all(objs[j] >= objs[i] - 1e-9) and np.any(objs[j] > objs[i] + 1e-9):
                dominated = True
                break
        is_pareto[i] = not dominated
    return is_pareto


def main() -> None:
    t0_all = time.perf_counter()
    print("=== ThermoRNA Multi-Objective Pareto Therapeutic mRNA Design Suite ===")
    prots = load_therapeutic_proteins()
    deg_coeffs = load_degscore21_coeffs()

    target_keys = ["hEPO", "eGFP", "hFIX", "Firefly_Luciferase", "Human_CFTR"]
    all_results = {"targets": {}, "summary_rows": []}
    summary_rows = []

    for key in target_keys:
        info = prots[key]
        protein = info["protein"]
        n_aa = len(protein)
        max_span = 150
        n_rounds = 4 if n_aa <= 300 else (3 if n_aa <= 600 else 2)

        t0 = time.perf_counter()
        suite = thermorna_rs.run_pareto_design_suite_py(protein, max_span, n_rounds)
        dt_design = time.perf_counter() - t0

        # If eGFP has a real PERSIST-seq ModernaRef CDS, evaluate it side-by-side!
        if "reference_cds" in info:
            ref_cds = info["reference_cds"][: 3 * n_aa]
            if translate_rna(ref_cds) == protein:
                ref_sc = thermorna_rs.score_mrna_candidate_py(
                    "ModernaRef-CDS (PERSIST-seq)", ref_cds, protein, max_span
                )
                suite = [ref_sc] + suite

        # Find CAI-Optimal baseline for fold-change normalization
        cai_base = next(r for r in suite if r["label"] == "CAI-Optimal")
        base_hyd37 = float(cai_base["hyd_per_nt_37"])
        base_hyd50 = float(cai_base["hyd_per_nt_50"])
        base_vienna = independent_vienna_degscore(cai_base["sequence"], deg_coeffs)
        base_deg = base_vienna["degscore21_per_nt"]

        enriched = []
        for rec in suite:
            seq = rec["sequence"]
            # Zero-trust lossless translation check
            assert translate_rna(seq) == protein, f"TRANSLATION MISMATCH on {key} / {rec['label']}"
            vcheck = independent_vienna_degscore(seq, deg_coeffs)
            row = {
                "target": key,
                "label": rec["label"],
                "length_nt": int(rec["length"]),
                "cai": round(float(rec["cai"]), 4),
                "mfe_dg_37": round(float(rec["mfe_dg_37"]), 2),
                "vienna_mfe_dg_37": vcheck["vienna_mfe_dg_37"],
                "ensemble_dg_37": round(float(rec["ensemble_dg_37"]), 2),
                "ensemble_dg_50": round(float(rec["ensemble_dg_50"]), 2),
                "aup_37": round(float(rec["aup_37"]), 4),
                "aup_50": round(float(rec["aup_50"]), 4),
                "hyd_per_nt_37": round(float(rec["hyd_per_nt_37"]), 5),
                "hyd_per_nt_50": round(float(rec["hyd_per_nt_50"]), 5),
                "rel_half_life_37_vs_cai": round(base_hyd37 / float(rec["hyd_per_nt_37"]), 3),
                "rel_half_life_50_vs_cai": round(base_hyd50 / float(rec["hyd_per_nt_50"]), 3),
                "degscore21_per_nt": vcheck["degscore21_per_nt"],
                "degscore21_est_half_life_hrs": vcheck["degscore21_est_half_life_hrs"],
                "rel_degscore_hl_vs_cai": round(vcheck["degscore21_est_half_life_hrs"] / max(base_vienna["degscore21_est_half_life_hrs"], 1e-6), 3),
                "dg_5p_init": round(float(rec["dg_5p_init"]), 2),
                "aup_5p_init": round(float(rec["aup_5p_init"]), 4),
                "min_local_36nt_dg": round(float(rec["min_local_36nt_dg"]), 2),
                "gc_pct": round(100.0 * float(rec["gc_frac"]), 2),
                "u_pct": round(100.0 * float(rec["u_frac"]), 2),
                "upa_count": int(rec["upa_count"]),
                "max_homopolymer": int(rec["max_homopolymer"]),
                "conservation_err": float(f"{rec['max_conservation_error']:.3e}"),
                "sequence": seq,
            }
            enriched.append(row)

        pareto_flags = compute_pareto_flags(enriched)
        for row, pf in zip(enriched, pareto_flags):
            row["is_pareto_3obj"] = bool(pf)

        all_results["targets"][key] = {
            "name": info["name"],
            "source": info["source"],
            "protein_len_aa": n_aa,
            "cds_len_nt": 3 * n_aa,
            "rust_suite_runtime_sec": round(dt_design, 3),
            "designs": enriched,
        }

        print(f"\n--- {key} ({n_aa} aa / {3*n_aa} nt) | Rust Pareto Suite: {dt_design:.2f}s ---")
        print(
            f"{'Design':32s} | {'t1/2(37C)':>9s} | {'t1/2(50C)':>9s} | {'Deg2.1HL':>8s} | "
            f"{'AUP37':>6s} | {'AUP50':>6s} | {'CAI':>6s} | {'dG_5p':>6s} | {'U%':>5s} | {'UpA':>3s} | {'HP':>2s} | {'Par':>3s}"
        )
        for r in enriched:
            print(
                f"{r['label']:32s} | {r['rel_half_life_37_vs_cai']:8.2f}x | {r['rel_half_life_50_vs_cai']:8.2f}x | "
                f"{r['rel_degscore_hl_vs_cai']:7.2f}x | {r['aup_37']:6.3f} | {r['aup_50']:6.3f} | "
                f"{r['cai']:6.3f} | {r['dg_5p_init']:6.2f} | {r['u_pct']:5.1f} | {r['upa_count']:3d} | "
                f"{r['max_homopolymer']:2d} | {'YES' if r['is_pareto_3obj'] else 'no':>3s}"
            )
            row_no_seq = {k: v for k, v in r.items() if k != "sequence"}
            summary_rows.append(row_no_seq)

    all_results["total_runtime_sec"] = round(time.perf_counter() - t0_all, 2)
    all_results["summary_rows"] = summary_rows

    out_json = PROJECT_ROOT / "results" / "pareto_therapeutic_designs.json"
    out_csv = PROJECT_ROOT / "results" / "pareto_therapeutic_summary.csv"
    out_json.write_text(json.dumps(all_results, indent=2))
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\nSaved full therapeutic Pareto benchmarks to {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
