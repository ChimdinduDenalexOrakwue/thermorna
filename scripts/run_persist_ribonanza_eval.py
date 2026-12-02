"""Zero-Shot Cross-Dataset Validation on Real Full-Length mRNAs (PERSIST-seq 233x / 193x RT-PCR)
and Stanford Ribonanza 2A3/DMS Chemical Mapping (1,000 paired RFAM/OpenKnot/RNAmake RNAs).

Models trained strictly on OpenVaccine-107 (train split only, 107 nt) are evaluated ZERO-SHOT
with zero fine-tuning on:
  1. PERSIST-seq / OpenVaccine 233x Full-Length mRNA In-Solution Degradation Benchmark
     (`collated_predictions_all_models_233x.csv`, n=193 `single_exp_fit_ok=1`, 504-1,588 nt):
     - Exact RT-PCR amplicon slice `[RT_PCR_start_pos : RT_PCR_end_pos]` matching Wayment-Steele
       et al. (Nature Machine Intelligence 2022, Fig. 5) & Leppek et al. (Nature Comm 2022).
     - Head-to-head vs published ViennaRNA, EternaFold, DegScore 2.1, Nullrecurrent (Kaggle #1),
       and Kazuki2 (Kaggle #2) on BOTH whole-amplicon `k_deg_per_hour` (SUP) and length-normalized
       `k_deg_normalize` (AUP), plus constant-length `NLuc Eterna` CDS variants (n=69).
     - Plus `persist_constructs.tsv` (n=209) 5'-AUG initiation accessibility vs wet-lab `ribosome_load`.
  2. Stanford Ribonanza (1,000 distinct sequences = 2,000 2A3_MaP + DMS_MaP chemical probing profiles):
     - Evaluating exact Rust 24C/37C Turner-2004 p_unpaired, ThermoRNA-Physics, and ThermoRNA-Hybrid
       against ViennaRNA 37C p_unpaired with 5,000-bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_SRC = _SCRIPT_ROOT / "src"
if (_LOCAL_SRC / "thermorna").is_dir() and str(_LOCAL_SRC) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SRC))

import numpy as np
import pandas as pd
import thermorna_rs
import torch
from scipy.stats import spearmanr

from thermorna.data import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    load_persist_233,
    load_ribonanza_subset,
)
from thermorna.features import (
    build_biophysical_node_features,
    build_pair_tensors,
    build_physics_ridge_window_features,
    compute_vienna_mfe_and_aup,
    extract_rust_multitemp_dataset,
)
from thermorna.metrics import bootstrap_corr_1d, paired_bootstrap_delta_corr_1d
from thermorna.models import ThermoRNAHybridNet

torch.set_num_threads(4)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_torch_checkpoint(path: Path) -> Dict:
    """Safely load a PyTorch checkpoint under weights_only=True with numpy array globals allowlisted."""
    safe_objs = [
        np.ndarray,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    ]
    core_mod = getattr(np, "_core", None) or getattr(np, "core", None)
    multiarray = getattr(core_mod, "multiarray", None) if core_mod is not None else None
    reconstruct = getattr(multiarray, "_reconstruct", None) if multiarray is not None else None
    if reconstruct is not None:
        safe_objs.append(reconstruct)
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe_objs):
            return torch.load(path, map_location="cpu", weights_only=True)
    return torch.load(path, map_location="cpu", weights_only=False)


def load_hybrid_ensemble(ckpt_dir: Path, device: torch.device) -> List[tuple]:
    ckpts = sorted(ckpt_dir.glob("thermorna_hybrid_seed*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No ThermoRNA-Hybrid checkpoints found in {ckpt_dir}")
    models = []
    for p in ckpts:
        d = load_torch_checkpoint(p)
        m = ThermoRNAHybridNet(
            in_dim=int(d["in_dim"]),
            d_model=144,
            n_layers=int(d.get("n_layers", 4)),
            n_heads=6,
            pair_dim=int(d["pair_dim"]),
            out_dim=5,
            dropout=0.15,
        ).to(device)
        m.load_state_dict(d["state_dict"])
        m.eval()
        models.append((m, d["mean"], d["std"]))
    return models


def predict_hybrid_single_seq(
    models: List[tuple],
    seq: str,
    thermo: np.ndarray,
    bpp_24: list,
    bpp_37: list,
    bpp_50: list,
    device: torch.device,
    max_chunk: int = 450,
    stride: int = 300,
) -> np.ndarray:
    """Length-equivariant inference for ThermoRNA-Hybrid on arbitrary-length RNAs (100 to 2000+ nt)."""
    L = len(seq)
    node_full = build_biophysical_node_features(seq, thermo)

    def _run_window(s0: int, s1: int) -> np.ndarray:
        wlen = s1 - s0
        sub_node = node_full[s0:s1]
        sub_b24 = [(i - s0, j - s0, p) for (i, j, p) in bpp_24 if s0 <= i < s1 and s0 <= j < s1]
        sub_b37 = [(i - s0, j - s0, p) for (i, j, p) in bpp_37 if s0 <= i < s1 and s0 <= j < s1]
        sub_b50 = [(i - s0, j - s0, p) for (i, j, p) in bpp_50 if s0 <= i < s1 and s0 <= j < s1]
        bpp, pf = build_pair_tensors(wlen, sub_b24, sub_b37, sub_b50)
        bt = torch.from_numpy(bpp[None]).to(device)
        pt = torch.from_numpy(pf[None]).to(device)
        acc = np.zeros((wlen, 5), dtype=np.float64)
        with torch.no_grad():
            for m, mean, std in models:
                xn = ((sub_node - mean[None, :]) / std[None, :]).astype(np.float32)
                xt = torch.from_numpy(xn[None]).to(device)
                out = m(xt, bt, pt)[0].cpu().numpy()
                acc += out / len(models)
        return acc.astype(np.float32)

    if L <= max_chunk:
        return _run_window(0, L)

    pred_sum = np.zeros((L, 5), dtype=np.float64)
    wt_sum = np.zeros((L, 1), dtype=np.float64)
    starts = list(range(0, max(1, L - max_chunk + 1), stride))
    if starts[-1] + max_chunk < L:
        starts.append(L - max_chunk)
    for s0 in starts:
        s1 = min(L, s0 + max_chunk)
        w = s1 - s0
        out = _run_window(s0, s1)
        wgt = np.ones(w, dtype=np.float64)
        edge = min(40, w // 4)
        if s0 > 0:
            wgt[:edge] = np.linspace(0.1, 1.0, edge)
        if s1 < L:
            wgt[-edge:] = np.linspace(1.0, 0.1, edge)
        pred_sum[s0:s1] += out * wgt[:, None]
        wt_sum[s0:s1] += wgt[:, None]
    return (pred_sum / np.maximum(wt_sum, 1e-8)).astype(np.float32)


def compute_persist_paired_bootstrap_comparisons(
    y_kdeg: np.ndarray,
    mask_nluc: np.ndarray,
    sup_ridge: np.ndarray,
    sup_hyb_50: np.ndarray,
    aup_hyb_ph10: np.ndarray,
    aup_hyb_50: np.ndarray,
    df_pcr: pd.DataFrame,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict:
    """Compute exact two-sided paired bootstrap comparisons (12 pairs) for PERSIST-seq top models."""
    sup_nullrec = df_pcr["SUP nullrecurrent PCR"].values
    sup_kazuki = df_pcr["SUP kazuki2 PCR"].values
    sup_deg21 = df_pcr["SUP DegScore2.1 PCR"].values
    sup_vienna = df_pcr["SUP Vienna PCR"].values

    aup_deg21 = df_pcr["AUP DegScore2.1 PCR"].values
    aup_kazuki = df_pcr["AUP kazuki2 PCR"].values
    aup_nullrec = df_pcr["AUP nullrecurrent PCR"].values

    return {
        "whole_amplicon_n193_paired_bootstrap": {
            "ridge_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_ridge, sup_nullrec, n_boot=n_boot, seed=seed
            ),
            "ridge_vs_kazuki2": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_ridge, sup_kazuki, n_boot=n_boot, seed=seed
            ),
            "ridge_vs_degscore21": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_ridge, sup_deg21, n_boot=n_boot, seed=seed
            ),
            "ridge_vs_vienna": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_ridge, sup_vienna, n_boot=n_boot, seed=seed
            ),
            "hybrid_50C_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_hyb_50, sup_nullrec, n_boot=n_boot, seed=seed
            ),
            "hybrid_50C_vs_vienna": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_hyb_50, sup_vienna, n_boot=n_boot, seed=seed
            ),
            "ridge_vs_hybrid_50C": paired_bootstrap_delta_corr_1d(
                y_kdeg, sup_ridge, sup_hyb_50, n_boot=n_boot, seed=seed
            ),
        },
        "nluc_cds_n69_paired_bootstrap": {
            "hybrid_pH10_vs_degscore21": paired_bootstrap_delta_corr_1d(
                y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_deg21[mask_nluc], n_boot=n_boot, seed=seed
            ),
            "hybrid_pH10_vs_kazuki2": paired_bootstrap_delta_corr_1d(
                y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_kazuki[mask_nluc], n_boot=n_boot, seed=seed
            ),
            "hybrid_pH10_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(
                y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_nullrec[mask_nluc], n_boot=n_boot, seed=seed
            ),
            "hybrid_50C_vs_degscore21": paired_bootstrap_delta_corr_1d(
                y_kdeg[mask_nluc], aup_hyb_50[mask_nluc], aup_deg21[mask_nluc], n_boot=n_boot, seed=seed
            ),
            "hybrid_50C_vs_kazuki2": paired_bootstrap_delta_corr_1d(
                y_kdeg[mask_nluc], aup_hyb_50[mask_nluc], aup_kazuki[mask_nluc], n_boot=n_boot, seed=seed
            ),
        },
    }


def evaluate_persist_233(models: List[tuple], ridge_state: dict, device: torch.device) -> Dict:
    print("\n=== Benchmark C: PERSIST-seq Full-Length Therapeutic mRNAs (n=193 RT-PCR, Zero-Shot) ===")
    df_pcr = pd.read_csv(RAW_DATA_DIR / "collated_predictions_all_models_233x.csv")
    df_pcr["RNA_sequence"] = df_pcr["RNA_sequence"].astype(str).str.upper().str.replace("T", "U")
    seqs = df_pcr["RNA_sequence"].tolist()
    n = len(seqs)
    print(f"Loaded {n} full-length mRNAs with RT-PCR degradation rates (lengths {df_pcr['length'].min()}-{df_pcr['length'].max()} nt)")

    t0 = time.perf_counter()
    rust_193 = extract_rust_multitemp_dataset(seqs, max_span=200, bpp_cutoff=1e-3, num_threads=4)
    t_rust = time.perf_counter() - t0
    print(
        f"Rust 4-thread 3-temp banded (W=200) PF across {n} full-length mRNAs: {t_rust:.2f}s "
        f"[max_cons_err={rust_193['max_conservation_error']:.2e}]"
    )

    mean_r = ridge_state["mean"]
    std_r = ridge_state["std"]
    w_r = ridge_state["weights"]
    b_r = ridge_state["intercepts"]

    sup_rust_37 = np.zeros(n)
    aup_rust_37 = np.zeros(n)
    sup_mech_24 = np.zeros(n)
    aup_mech_24 = np.zeros(n)
    sup_ridge_pH10 = np.zeros(n)
    aup_ridge_pH10 = np.zeros(n)
    sup_hybrid_pH10 = np.zeros(n)
    aup_hybrid_pH10 = np.zeros(n)
    sup_hybrid_50C = np.zeros(n)
    aup_hybrid_50C = np.zeros(n)

    t0 = time.perf_counter()
    for i, row in df_pcr.iterrows():
        seq = row["RNA_sequence"]
        L = len(seq)
        p0 = max(0, int(row["RT_PCR_start_pos"]))
        p1 = min(L, int(row["RT_PCR_end_pos"]))
        th = rust_193["thermo"][i]

        # Exact PCR amplicon slice matching the wet-lab RT-PCR assay!
        punp37_pcr = th[p0:p1, 12]
        sup_rust_37[i] = float(punp37_pcr.sum())
        aup_rust_37[i] = float(punp37_pcr.mean())

        hyd24_pcr = rust_193["hyd_24"][i][p0:p1]
        sup_mech_24[i] = float(hyd24_pcr.sum())
        aup_mech_24[i] = float(hyd24_pcr.mean())

        xr = build_physics_ridge_window_features(seq, th, window=4)
        xr_s = (xr - mean_r[None, :]) / std_r[None, :]
        # Index 1 = deg_Mg_pH10 (true Mg2+ + pH 10 assay matching PERSIST-seq in-solution conditions!)
        pred_r = np.clip(xr_s @ w_r[1] + b_r[1], 0.0, None)[p0:p1]
        sup_ridge_pH10[i] = float(pred_r.sum())
        aup_ridge_pH10[i] = float(pred_r.mean())

        pred_h = predict_hybrid_single_seq(
            models,
            seq,
            th,
            rust_193["bpp_24"][i],
            rust_193["bpp_37"][i],
            rust_193["bpp_50"][i],
            device,
        )
        ph10_pcr = np.clip(pred_h[p0:p1, 1], 0.0, None)
        p50c_pcr = np.clip(pred_h[p0:p1, 2], 0.0, None)
        sup_hybrid_pH10[i] = float(ph10_pcr.sum())
        aup_hybrid_pH10[i] = float(ph10_pcr.mean())
        sup_hybrid_50C[i] = float(p50c_pcr.sum())
        aup_hybrid_50C[i] = float(p50c_pcr.mean())
    print(f"ThermoRNA Physics + Hybrid zero-shot inference on {n} mRNAs done in {time.perf_counter()-t0:.2f}s")

    y_kdeg = df_pcr["k_deg_per_hour"].values.astype(np.float64)
    y_knorm = df_pcr["k_deg_normalize"].values.astype(np.float64)

    sup_candidates = {
        "ViennaRNA SUP (Published)": df_pcr["SUP Vienna PCR"].values,
        "EternaFold SUP (Published)": df_pcr["SUP EternaFold PCR"].values,
        "DegScore 2.1 SUP (Published)": df_pcr["SUP DegScore2.1 PCR"].values,
        "Nullrecurrent SUP (Kaggle #1, Published)": df_pcr["SUP nullrecurrent PCR"].values,
        "Kazuki2 SUP (Kaggle #2, Published)": df_pcr["SUP kazuki2 PCR"].values,
        "ThermoRNA-Rust 37C SUP (0-Param, W=200)": sup_rust_37,
        "ThermoRNA-Mechanistic SUP (Fixed A Priori, Zero-Training)": sup_mech_24,
        "ThermoRNA-Physics Ridge SUP (Zero-Shot)": sup_ridge_pH10,
        "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_pH10)": sup_hybrid_pH10,
        "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)": sup_hybrid_50C,
    }

    aup_candidates = {
        "ViennaRNA AUP (Published)": df_pcr["AUP Vienna PCR"].values,
        "EternaFold AUP (Published)": df_pcr["AUP EternaFold PCR"].values,
        "DegScore 2.1 AUP (Published)": df_pcr["AUP DegScore2.1 PCR"].values,
        "Nullrecurrent AUP (Kaggle #1, Published)": df_pcr["AUP nullrecurrent PCR"].values,
        "Kazuki2 AUP (Kaggle #2, Published)": df_pcr["AUP kazuki2 PCR"].values,
        "ThermoRNA-Rust 37C AUP (0-Param, W=200)": aup_rust_37,
        "ThermoRNA-Mechanistic AUP (Fixed A Priori, Zero-Training)": aup_mech_24,
        "ThermoRNA-Physics Ridge AUP (Zero-Shot)": aup_ridge_pH10,
        "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_pH10)": aup_hybrid_pH10,
        "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_50C)": aup_hybrid_50C,
    }

    sol_results = {}
    print("\n--- PERSIST-seq Whole-Amplicon In-Solution k_deg_per_hour (n=193, RT-PCR Amplicon) ---")
    for name, vals in sup_candidates.items():
        bk = bootstrap_corr_1d(y_kdeg, vals, n_boot=5000, seed=42)
        sol_results[name] = {"vs_kdeg_in_solution": bk}
        print(
            f"  {name:45s} | Spearman={bk['spearman_rho']:.4f} [{bk['spearman_ci95'][0]:.4f}, {bk['spearman_ci95'][1]:.4f}] "
            f"| Pearson={bk['pearson_r']:.4f} [{bk['pearson_ci95'][0]:.4f}, {bk['pearson_ci95'][1]:.4f}]"
        )

    norm_results = {}
    print("\n--- PERSIST-seq Length-Normalized k_deg_normalize (n=193, Pure Structure Stability) ---")
    for name, vals in aup_candidates.items():
        bn = bootstrap_corr_1d(y_knorm, vals, n_boot=5000, seed=42)
        norm_results[name] = bn
        print(
            f"  {name:45s} | Spearman={bn['spearman_rho']:.4f} [{bn['spearman_ci95'][0]:.4f}, {bn['spearman_ci95'][1]:.4f}] "
            f"| Pearson={bn['pearson_r']:.4f} [{bn['pearson_ci95'][0]:.4f}, {bn['pearson_ci95'][1]:.4f}]"
        )

    # Constant-length NLuc Eterna synonymous CDS variants (n=69)
    mask_nluc = (df_pcr["Expt type"] == "NLuc Eterna").values
    nluc_results = {}
    print(f"\n--- PERSIST-seq Constant-Length NLuc Eterna CDS Variants (n={mask_nluc.sum()}) ---")
    for name, vals in aup_candidates.items():
        bn = bootstrap_corr_1d(y_kdeg[mask_nluc], vals[mask_nluc], n_boot=5000, seed=42)
        nluc_results[name] = bn
        print(
            f"  {name:45s} | Spearman={bn['spearman_rho']:.4f} [{bn['spearman_ci95'][0]:.4f}, {bn['spearman_ci95'][1]:.4f}] "
            f"| Pearson={bn['pearson_r']:.4f}"
        )

    # Translation Initiation Physics Validation on persist_constructs.tsv (n=233)
    pc = load_persist_233()
    dg_5p_list = []
    valid_5p = []
    for _, row in pc.iterrows():
        full_seq = str(row["RNA.sequence"])
        cds_seq = str(row["CDS.sequence"]).upper().replace("T", "U")
        pos = full_seq.find(cds_seq[:18])
        if pos >= 0:
            w0 = max(0, pos - 15)
            w1 = min(len(full_seq), pos + 30)
            res_w = thermorna_rs.fold_partition_py(full_seq[w0:w1], 37.0, 0, 1e-3, False)
            dg_5p_list.append(float(res_w["ensemble_dg"]))
            valid_5p.append(True)
        else:
            dg_5p_list.append(np.nan)
            valid_5p.append(False)

    dg_5p = np.asarray(dg_5p_list, dtype=np.float64)
    valid_5p_arr = np.asarray(valid_5p, dtype=bool) & pc["ribosome_load"].notna().values
    cds_mask = valid_5p_arr & pc["group"].isin(["CDS (Nluc) variants", "CDS (eGFP) variants", "CDS (MEV) variants"]).values
    ribo_all = pc["ribosome_load"].values.astype(np.float64)
    trans_validation = {
        "all_constructs_dg5p_vs_ribosome_load": bootstrap_corr_1d(ribo_all[valid_5p_arr], dg_5p[valid_5p_arr], n_boot=5000, seed=42),
        "cds_variants_dg5p_vs_ribosome_load": bootstrap_corr_1d(ribo_all[cds_mask], dg_5p[cds_mask], n_boot=5000, seed=42),
    }
    print("\n--- PERSIST-seq Translation Initiation Physics (5'-AUG dG_ens vs Wet-Lab Ribosome Load) ---")
    for k, v in trans_validation.items():
        print(f"  {k:44s} (n={v['n']:3d}): Spearman={v['spearman_rho']:+.4f} [{v['spearman_ci95'][0]:+.4f}, {v['spearman_ci95'][1]:+.4f}]")

    # Two-sided 5,000-resample paired bootstrap comparisons across top PERSIST-seq & NLuc models (12 pairs)
    paired_comparisons = compute_persist_paired_bootstrap_comparisons(
        y_kdeg=y_kdeg,
        mask_nluc=mask_nluc,
        sup_ridge=sup_ridge_pH10,
        sup_hyb_50=sup_hybrid_50C,
        aup_hyb_ph10=aup_hybrid_pH10,
        aup_hyb_50=aup_hybrid_50C,
        df_pcr=df_pcr,
        n_boot=5000,
        seed=42,
    )
    print("\n--- PERSIST-seq Two-Sided Paired Bootstrap Comparisons (12 pairs, n_boot=5000, seed=42) ---")
    for grp, comps in paired_comparisons.items():
        print(f"  [{grp}]")
        for cname, cv in comps.items():
            print(
                f"    {cname:30s}: d_r={cv['delta_pearson_r']:+.4f} "
                f"[{cv['delta_pearson_ci95'][0]:+.4f}, {cv['delta_pearson_ci95'][1]:+.4f}] "
                f"(p={cv['p_value_two_sided_pearson']:.4f}) | "
                f"d_rho={cv['delta_spearman_rho']:+.4f} "
                f"[{cv['delta_spearman_ci95'][0]:+.4f}, {cv['delta_spearman_ci95'][1]:+.4f}] "
                f"(p={cv['p_value_two_sided_spearman']:.4f})"
            )

    return {
        "n_total_pcr": int(n),
        "n_nluc_eterna": int(mask_nluc.sum()),
        "rust_banded_193_sec": round(t_rust, 3),
        "max_conservation_error": float(f"{rust_193['max_conservation_error']:.3e}"),
        "in_solution_kdeg_pcr_sup": sol_results,
        "in_solution_kdeg_norm_pcr_aup": norm_results,
        "in_solution_nluc_cds_only": nluc_results,
        "translation_5p_initiation_validation": trans_validation,
        "paired_bootstrap_comparisons": paired_comparisons,
    }


def evaluate_ribonanza_ood(models: List[tuple], ridge_state: dict, device: torch.device) -> Dict:
    print("\n=== Benchmark D: Stanford Ribonanza 2A3 & DMS Chemical Mapping (1,000 Paired RNAs, Zero-Shot) ===")
    df = load_ribonanza_subset()
    df_2a3 = df[df["experiment_type"] == "2A3_MaP"].reset_index(drop=True)
    df_dms = df[df["experiment_type"] == "DMS_MaP"].reset_index(drop=True)
    if not (df_2a3["sequence_id"].values == df_dms["sequence_id"].values).all():
        raise ValueError("Ribonanza 2A3_MaP and DMS_MaP sequence_id ordering mismatch")
    seqs = df_2a3["sequence"].tolist()
    n = len(seqs)
    rcols = [c for c in df.columns if c.startswith("reactivity_0")]

    t0 = time.perf_counter()
    rust_rib = extract_rust_multitemp_dataset(seqs, max_span=0, bpp_cutoff=1e-3, num_threads=4)
    t_rust = time.perf_counter() - t0
    print(
        f"Rust 4-thread 3-temp exact global PF on {n} Ribonanza RNAs (len 115-206): {t_rust:.2f}s "
        f"[max_cons_err={rust_rib['max_conservation_error']:.2e}]"
    )

    _, vienna_punp = compute_vienna_mfe_and_aup(seqs, temp_c=37.0, num_workers=4)

    mean_r = ridge_state["mean"]
    std_r = ridge_state["std"]
    w_r = ridge_state["weights"]
    b_r = ridge_state["intercepts"]

    method_names = [
        "ViennaRNA-37C p_unp",
        "ThermoRNA-Rust 37C p_unp",
        "ThermoRNA-Rust 24C p_unp",
        "ThermoRNA-Physics Ridge (Zero-Shot)",
        "ThermoRNA-Hybrid (Zero-Shot)",
    ]
    sp_2a3 = {m: [] for m in method_names}
    sp_dms_ac = {m: [] for m in method_names}

    mat_2a3 = df_2a3[rcols].to_numpy(dtype=np.float64)
    mat_dms = df_dms[rcols].to_numpy(dtype=np.float64)

    for i, seq in enumerate(seqs):
        L = len(seq)
        th = rust_rib["thermo"][i]
        p_v37 = vienna_punp[i]
        p_r37 = th[:, 12]  # 37C p_unpaired
        p_r24 = th[:, 0]   # 24C p_unpaired

        xr = build_physics_ridge_window_features(seq, th, window=4)
        xr_s = (xr - mean_r[None, :]) / std_r[None, :]
        p_ridge = xr_s @ w_r[0] + b_r[0]

        pred_h = predict_hybrid_single_seq(
            models,
            seq,
            th,
            rust_rib["bpp_24"][i],
            rust_rib["bpp_37"][i],
            rust_rib["bpp_50"][i],
            device,
        )
        p_hyb = pred_h[:, 0]

        preds_map = {
            "ViennaRNA-37C p_unp": p_v37,
            "ThermoRNA-Rust 37C p_unp": p_r37,
            "ThermoRNA-Rust 24C p_unp": p_r24,
            "ThermoRNA-Physics Ridge (Zero-Shot)": p_ridge,
            "ThermoRNA-Hybrid (Zero-Shot)": p_hyb,
        }

        y2a3 = mat_2a3[i, :L]
        m2a3 = np.isfinite(y2a3)
        ydms = mat_dms[i, :L]
        ac_mask = np.array([c in ("A", "C") for c in seq], dtype=bool)
        mdms = np.isfinite(ydms) & ac_mask

        if m2a3.sum() >= 20 and np.std(y2a3[m2a3]) > 1e-6:
            for nm, pvec in preds_map.items():
                sp_2a3[nm].append(float(spearmanr(y2a3[m2a3], pvec[m2a3])[0]))
        if mdms.sum() >= 15 and np.std(ydms[mdms]) > 1e-6:
            for nm, pvec in preds_map.items():
                sp_dms_ac[nm].append(float(spearmanr(ydms[mdms], pvec[mdms])[0]))

    def _boot_mean(arr_list: List[float], n_boot: int = 5000, seed: int = 42) -> Dict[str, float]:
        arr = np.asarray(arr_list, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        means = arr[idx].mean(axis=1)
        return {
            "n_seqs": int(len(arr)),
            "mean_spearman": float(arr.mean()),
            "median_spearman": float(np.median(arr)),
            "mean_ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        }

    out_2a3 = {}
    out_dms = {}
    print("\n--- Ribonanza 2A3_MaP (All bases, Zero-Shot from OpenVaccine-107) ---")
    for nm in method_names:
        out_2a3[nm] = _boot_mean(sp_2a3[nm])
        r = out_2a3[nm]
        print(f"  {nm:38s} | mean Spearman={r['mean_spearman']:.4f} [{r['mean_ci95'][0]:.4f}, {r['mean_ci95'][1]:.4f}] | median={r['median_spearman']:.4f}")
    print("\n--- Ribonanza DMS_MaP (A/C bases, Zero-Shot from OpenVaccine-107) ---")
    for nm in method_names:
        out_dms[nm] = _boot_mean(sp_dms_ac[nm])
        r = out_dms[nm]
        print(f"  {nm:38s} | mean Spearman={r['mean_spearman']:.4f} [{r['mean_ci95'][0]:.4f}, {r['mean_ci95'][1]:.4f}] | median={r['median_spearman']:.4f}")

    return {
        "n_paired_sequences": int(n),
        "n_unique_dataset_families": int(df_2a3["dataset_name"].nunique()),
        "rust_global_pf_sec": round(t_rust, 3),
        "max_conservation_error": float(f"{rust_rib['max_conservation_error']:.3e}"),
        "2A3_MaP_zero_shot": out_2a3,
        "DMS_MaP_AC_zero_shot": out_dms,
    }


def main() -> None:
    device = get_device()
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    models = load_hybrid_ensemble(ckpt_dir, device)
    ridge_npz = np.load(ckpt_dir / "thermorna_physics_ridge.npz")
    ridge_state = {k: ridge_npz[k] for k in ridge_npz.files}

    persist_res = evaluate_persist_233(models, ridge_state, device)
    ribonanza_res = evaluate_ribonanza_ood(models, ridge_state, device)

    combined = {
        "persist_233_zero_shot": persist_res,
        "ribonanza_1000_zero_shot": ribonanza_res,
    }
    out_path = PROJECT_ROOT / "results" / "cross_dataset_zero_shot.json"
    out_path.write_text(json.dumps(combined, indent=2))
    print(f"\nSaved cross-dataset zero-shot validation to {out_path}")


if __name__ == "__main__":
    main()
