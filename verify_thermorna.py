#!/usr/bin/env python3
"""Standalone Reproducibility Verification Suite for ThermoRNA.

Explicitly distinguishes LIVE RECOMPUTED checks from ARCHIVED JSON checks:
  1. [LIVE RECOMPUTED] Primary public experimental dataset SHA-256 integrity (13 non-pathogen files).
  2. [LIVE RECOMPUTED] Sequence-cluster OOD anti-leakage audit (train: 1,112 RNAs / 89 clusters vs.
     test: 238 RNAs / 89 clusters; max ID < 0.50, 0 shared 18-mers).
  3. [LIVE RECOMPUTED] Pure-Rust Turner-2004 partition function parity vs. ViennaRNA 2.8.0 (24/37/50 C)
     and exact 7-state Boltzmann loop conservation (< 1e-11) on short and full-length benign
     non-CoV2 reporter/therapeutic mRNAs (1,215 nt human-HBB/eGFP reporter `130006D1` carrying
     an engineered F30-Pepper aptamer tag & 4,440 nt Human CFTR).
  4. [LIVE RECOMPUTED] SHA-256 verification (with automatic GitHub Release download if missing locally)
     and live re-inference of ALL 9 neural checkpoints (flagship 1.39M Hybrid + capacity-matched 1.03M
     Multi-Temp & 1.03M 37C-Only 1-Temp GCN) + ThermoRNA-Physics Ridge on OpenVaccine-107 (n=238), plus
     live 5,000-bootstrap 95% CIs and exact two-sided paired bootstrap p-values on 107-Cluster & 130-LenOOD
     (baseline prediction arrays verified by SHA-256 in `ood_predictions.npz`).
  5. [ARCHIVED JSON VERIFIED] Cross-dataset zero-shot summary checks on PERSIST-seq (n=193 RT-PCR
     amplicon degradation rate + paired bootstrap uncertainty) and Ribonanza (n=1,000); re-run live via
     `scripts/run_persist_ribonanza_eval.py`.
  6. [LIVE RECOMPUTED] 100% non-pathogen therapeutic Pareto codon designs (hEPO, eGFP, hFIX, Firefly
     Luciferase, Human CFTR): exact synonymous translation, strict HP <= 4 feasibility, zero-pathogen
     guard, and live Rust multi-temperature re-scoring.
  7. [LIVE RECOMPUTED] Zero-PII and zero hardcoded user-path hygiene scan.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

def _resolve_thread_cap(env_var: str, fallback_var: str | None = None, default: int = 2) -> int:
    raw = os.environ.get(env_var)
    if raw is None and fallback_var is not None:
        raw = os.environ.get(fallback_var)
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


_OMP_THREADS = _resolve_thread_cap("OMP_NUM_THREADS", default=2)
_RAYON_THREADS = _resolve_thread_cap("RAYON_NUM_THREADS", fallback_var="OMP_NUM_THREADS", default=2)

os.environ.setdefault("OMP_NUM_THREADS", str(_OMP_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_OMP_THREADS))
os.environ.setdefault("RAYON_NUM_THREADS", str(_RAYON_THREADS))

_SCRIPT_ROOT = Path(__file__).resolve().parent
_LOCAL_SRC = _SCRIPT_ROOT / "src"
if (_LOCAL_SRC / "thermorna").is_dir() and str(_LOCAL_SRC) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SRC))

import numpy as np
import pandas as pd
import RNA
import thermorna_rs
import torch

from thermorna.data import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TARGETS_3,
    TARGETS_5,
    load_openvaccine_107,
    load_persist_233,
    load_therapeutic_proteins,
    sha256_file,
    translate_rna,
)
from thermorna.features import (
    build_biophysical_node_features,
    build_pair_tensors,
    build_physics_ridge_window_features,
    encode_sequence_chemistry,
    extract_rust_multitemp_dataset,
)
from thermorna.metrics import bootstrap_sequence_metrics, paired_bootstrap_delta_mcrmse
from thermorna.models import ThermoRNAHybridNet
from thermorna.validation import (
    TOTAL_EXPECTED_PAIRED_COMPARISONS,
    validate_cross_dataset_zero_shot,
)

torch.set_num_threads(_OMP_THREADS)

# Non-CoV2 cellular-UTR eGFP reporter construct (130006D1; human HBB UTRs + eGFP CDS +
# engineered F30-Pepper aptamer tag whose F30 three-way junction derives from a phage pRNA scaffold)
BENIGN_PERSIST_FIXTURE_ID = "130006D1"
BENIGN_PERSIST_FIXTURE_NAME = "humanHBB_ModernaRef_egfp_lowstructure_HBB_F30Pepper"
BENIGN_PERSIST_FIXTURE_GROUP = "CDS (eGFP) variants"
BENIGN_PERSIST_FIXTURE_LEN = 1215


def check_step(name: str, mode: str, ok: bool, detail: str) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] [{mode}] {name}: {detail}")
    if not ok:
        sys.exit(1)


def ensure_release_asset(asset_name: str, manifest: Dict, allow_download: bool) -> Path:
    meta = manifest["assets"][asset_name]
    dest = PROJECT_ROOT / "results" / meta["local_relpath"]
    expected_sha = meta["sha256"]
    if not dest.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"Missing release asset {dest}. Re-run without --no-download or fetch from {meta['url']}"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Downloading {asset_name} from {meta['url']} ...")
        urllib.request.urlretrieve(meta["url"], dest)
    got_sha = sha256_file(dest)
    if got_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {asset_name}: expected {expected_sha}, got {got_sha}"
        )
    return dest


def build_single_temp_37c_tensors(
    seqs: List[str], rust_out: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nodes, bpps, pairs = [], [], []
    for i, (seq, th) in enumerate(zip(seqs, rust_out["thermo"])):
        one_hot, dinuc = encode_sequence_chemistry(seq)
        n = len(seq)
        th37 = th[:, 12:24]
        key37 = th37[:, :6]
        inter37 = (one_hot[:, :, None] * key37[:, None, :]).reshape(n, 24)
        node = np.concatenate([one_hot, dinuc, th37, inter37], axis=1).astype(np.float32)

        bpp = np.zeros((1, n, n), dtype=np.float32)
        for u, v, p in rust_out["bpp_37"][i]:
            if u < n and v < n:
                bpp[0, u, v] = p
                bpp[0, v, u] = p
        p37 = bpp[0]
        stack_nbr = np.zeros((n, n), dtype=np.float32)
        stack_nbr[1:, :-1] += p37[:-1, 1:]
        stack_nbr[:-1, 1:] += p37[1:, :-1]
        idx = np.arange(n, dtype=np.float32)
        dist = idx[None, :] - idx[:, None]
        pf = np.zeros((n, n, 4), dtype=np.float32)
        pf[:, :, 0] = p37
        pf[:, :, 1] = np.clip(stack_nbr, 0.0, 2.0) * 0.5
        pf[:, :, 2] = np.clip(dist / 32.0, -1.0, 1.0)
        pf[:, :, 3] = np.exp(-np.abs(dist) / 8.0)

        nodes.append(node)
        bpps.append(bpp)
        pairs.append(pf)
    return np.stack(nodes, axis=0), np.stack(bpps, axis=0), np.stack(pairs, axis=0)


def load_torch_checkpoint(cp: Path) -> Dict:
    """Safely load a SHA-256-verified PyTorch checkpoint under weights_only=True."""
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
            return torch.load(cp, map_location="cpu", weights_only=True)
    return torch.load(cp, map_location="cpu", weights_only=False)


def infer_hybrid_ensemble(
    ckpt_paths: List[Path],
    node_te: np.ndarray,
    bpp_te: np.ndarray,
    pair_te: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    n_seq = node_te.shape[0]
    acc = np.zeros((n_seq, 68, 5), dtype=np.float64)
    for cp in ckpt_paths:
        d = load_torch_checkpoint(cp)
        model = ThermoRNAHybridNet(
            in_dim=int(d["in_dim"]),
            d_model=int(d.get("d_model", 144)),
            n_layers=int(d.get("n_layers", 4)),
            n_heads=int(d.get("n_heads", 6)),
            pair_dim=int(d["pair_dim"]),
            out_dim=5,
            dropout=0.15,
            n_temps=int(d.get("n_temps", 3)),
        ).to(device)
        model.load_state_dict(d["state_dict"])
        model.eval()
        xn = ((node_te - d["mean"][None, None, :]) / d["std"][None, None, :]).astype(np.float32)
        outs = []
        with torch.no_grad():
            for s0 in range(0, n_seq, 32):
                xb = torch.from_numpy(xn[s0 : s0 + 32]).to(device)
                bb = torch.from_numpy(bpp_te[s0 : s0 + 32]).to(device)
                pb = torch.from_numpy(pair_te[s0 : s0 + 32]).to(device)
                outs.append(model(xb, bb, pb)[:, :68, :].cpu().numpy())
        acc += np.concatenate(outs, axis=0) / len(ckpt_paths)
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="ThermoRNA standalone reproducibility verifier")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of auto-downloading missing checkpoints from GitHub Release v0.1.0-checkpoints",
    )
    args = parser.parse_args()
    allow_download = not args.no_download

    t0 = time.perf_counter()
    print("=== ThermoRNA Standalone Reproducibility Verifier ===\n")

    # 1. Primary dataset SHA-256 integrity
    manifest = json.loads((SPLITS_DIR / "dataset_manifest.json").read_text())
    n_hashed = 0
    dataset_errors: List[str] = []
    for fname, meta in manifest["provenance_sha256"].items():
        p = RAW_DATA_DIR / fname
        if not p.exists():
            dataset_errors.append(f"Missing {fname}")
            continue
        got_sha = sha256_file(p)
        if got_sha != meta["sha256"]:
            dataset_errors.append(f"Hash mismatch on {fname} (got {got_sha[:12]} != {meta['sha256'][:12]})")
            continue
        n_hashed += 1
    n_expected_files = len(manifest["provenance_sha256"])
    check_step(
        "1. Primary Dataset Integrity",
        "LIVE RECOMPUTED",
        len(dataset_errors) == 0 and n_hashed == n_expected_files,
        (
            f"{n_hashed}/{n_expected_files} SHA-256 checksums verified (real experimental + UniProt non-pathogen data)"
            if not dataset_errors
            else f"{n_hashed}/{n_expected_files} verified; errors: {'; '.join(dataset_errors[:3])}"
        ),
    )

    # 2. Independent anti-leakage verification directly on CSV split file
    split_df = pd.read_csv(SPLITS_DIR / "openvaccine_107_cluster_splits.csv")
    tr_sub = split_df.loc[split_df["ood_split"] == "train"]
    te_sub = split_df.loc[split_df["ood_split"] == "test"]
    tr_cores = tr_sub["variable_core"].tolist()
    te_cores = te_sub["variable_core"].tolist()
    n_tr_clusters = int(tr_sub["cluster_id"].nunique())
    n_te_clusters = int(te_sub["cluster_id"].nunique())
    mat_tr = np.array([[ord(c) for c in s] for s in tr_cores], dtype=np.uint8)
    mat_te = np.array([[ord(c) for c in s] for s in te_cores], dtype=np.uint8)
    max_id = max(float((mat_tr == row).mean(axis=1).max()) for row in mat_te)
    tr_k18 = {s[i : i + 18] for s in tr_cores for i in range(len(s) - 17)}
    shared_18 = sum(1 for s in te_cores if any(s[i : i + 18] in tr_k18 for i in range(len(s) - 17)))
    check_step(
        "2. Strict OOD Anti-Leakage",
        "LIVE RECOMPUTED",
        max_id < 0.50 and shared_18 == 0 and len(te_cores) == 238 and n_te_clusters == 89,
        f"train({len(tr_cores)} RNAs / {n_tr_clusters} clusters) vs test({len(te_cores)} RNAs / {n_te_clusters} clusters): "
        f"max_id={max_id:.4f} (<0.50), shared_18mers={shared_18}",
    )

    # 3. Live Rust Turner-2004 parity vs ViennaRNA 2.8.0 & 7-state conservation
    df_107 = load_openvaccine_107(sn_filter_only=True)
    probe_seqs = df_107["sequence"].iloc[:20].tolist()
    max_cons_err = 0.0
    corrs, maes = [], []
    max_ens_diff = 0.0
    for temp_c in (24.0, 37.0, 50.0):
        for s in probe_seqs:
            md = RNA.md()
            md.temperature = temp_c
            md.dangles = 2
            fc = RNA.fold_compound(s, md)
            _, mfe_v = fc.mfe()
            fc.exp_params_rescale(mfe_v)
            _, ens_v = fc.pf()
            bpp_v = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
            p_unp_v = 1.0 - (bpp_v + bpp_v.T).sum(axis=1)

            rr = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-4, True)
            max_cons_err = max(max_cons_err, float(rr["max_conservation_error"]))
            max_ens_diff = max(max_ens_diff, abs(float(rr["ensemble_dg"]) - ens_v))
            p_unp_r = np.asarray(rr["p_unpaired"], dtype=np.float64)
            maes.append(float(np.mean(np.abs(p_unp_r - p_unp_v))))
            corrs.append(float(np.corrcoef(p_unp_r, p_unp_v)[0, 1]))

    pc = load_persist_233()
    egfp_rows = pc[pc["SequenceID"].astype(str) == BENIGN_PERSIST_FIXTURE_ID]
    if len(egfp_rows) != 1:
        check_step(
            "3. Rust Turner-2004 Parity & Conservation",
            "LIVE RECOMPUTED",
            False,
            f"Expected exactly 1 PERSIST-seq row for {BENIGN_PERSIST_FIXTURE_ID}, found {len(egfp_rows)}",
        )
    egfp_row = egfp_rows.iloc[0]
    egfp_name = str(egfp_row["Human.readable.name"])
    egfp_group = str(egfp_row["group"])
    long_seq = str(egfp_row["RNA.sequence"])
    long_fixture_ok = (
        egfp_name == BENIGN_PERSIST_FIXTURE_NAME
        and egfp_group == BENIGN_PERSIST_FIXTURE_GROUP
        and "cov" not in egfp_name.lower()
        and len(long_seq) == BENIGN_PERSIST_FIXTURE_LEN
    )
    rr_long = thermorna_rs.fold_partition_py(long_seq, 37.0, 180, 1e-3, False)
    max_cons_err = max(max_cons_err, float(rr_long["max_conservation_error"]))

    prots = load_therapeutic_proteins()
    cftr_cds = thermorna_rs.design_cai_optimal_py(prots["Human_CFTR"]["protein"])
    rr_cftr = thermorna_rs.fold_partition_py(cftr_cds, 37.0, 150, 1e-3, False)
    max_cons_err = max(max_cons_err, float(rr_cftr["max_conservation_error"]))

    mean_r = float(np.mean(corrs))
    mean_mae = float(np.mean(maes))
    check_step(
        "3. Rust Turner-2004 Parity & Conservation",
        "LIVE RECOMPUTED",
        (
            mean_r > 0.999
            and mean_mae < 0.002
            and max_cons_err < 1e-11
            and max_ens_diff < 0.25
            and long_fixture_ok
            and np.isfinite(rr_long["ensemble_dg"])
            and rr_long["ensemble_dg"] < -100.0
            and np.isfinite(rr_cftr["ensemble_dg"])
        ),
        f"mean p_unp Pearson r={mean_r:.6f} (MAE={mean_mae:.6f}), max dG_ens diff={max_ens_diff:.4f} kcal/mol, "
        f"eGFP({BENIGN_PERSIST_FIXTURE_ID}, {len(long_seq)} nt) dG_ens={rr_long['ensemble_dg']:.1f}, "
        f"CFTR({len(cftr_cds)} nt) dG_ens={rr_cftr['ensemble_dg']:.1f}, max 7-state cons err={max_cons_err:.2e}",
    )

    # 4. SHA-256-verified checkpoint download/check, live re-inference & two-sided 5,000-bootstrap
    ckpt_manifest = json.loads((PROJECT_ROOT / "results" / "checkpoints" / "checkpoint_manifest.json").read_text())
    flag_ckpts = [
        ensure_release_asset(f"thermorna_hybrid_seed{s}.pt", ckpt_manifest, allow_download)
        for s in (42, 43, 44)
    ]
    m1m_mt_ckpts = [
        ensure_release_asset(f"thermorna_hybrid_matched1m_mt_seed{s}.pt", ckpt_manifest, allow_download)
        for s in (42, 43, 44)
    ]
    m1m_37_ckpts = [
        ensure_release_asset(f"thermorna_hybrid_matched1m_37c_seed{s}.pt", ckpt_manifest, allow_download)
        for s in (42, 43, 44)
    ]
    ridge_path = ensure_release_asset("thermorna_physics_ridge.npz", ckpt_manifest, allow_download)
    ood_npz_path = ensure_release_asset("ood_predictions.npz", ckpt_manifest, allow_download)

    ood_json = json.loads((PROJECT_ROOT / "results" / "ood_benchmarks.json").read_text())
    ood_npz = np.load(ood_npz_path)
    idx_te = np.where(split_df["ood_split"].values == "test")[0]
    seqs_te = df_107["sequence"].iloc[idx_te].tolist()
    y_te = ood_npz["y_107_test"]

    rust_te = extract_rust_multitemp_dataset(seqs_te, max_span=0, bpp_cutoff=1e-3, num_threads=_RAYON_THREADS)
    ridge_npz = np.load(ridge_path)
    X_phys_te = np.stack(
        [build_physics_ridge_window_features(s, th, window=4)[:68] for s, th in zip(seqs_te, rust_te["thermo"])],
        axis=0,
    )
    X_phys_s = (X_phys_te - ridge_npz["mean"][None, None, :]) / ridge_npz["std"][None, None, :]
    pred_ridge_live = np.einsum("nld,kd->nlk", X_phys_s, ridge_npz["weights"]) + ridge_npz["intercepts"][None, None, :]
    ridge_diff = float(np.max(np.abs(pred_ridge_live - ood_npz["pred107_thermorna_physics_ridge"])))

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    node_te = np.stack([build_biophysical_node_features(s, th) for s, th in zip(seqs_te, rust_te["thermo"])], axis=0)
    bpp_list, pair_list = [], []
    for i in range(len(seqs_te)):
        b, pf = build_pair_tensors(107, rust_te["bpp_24"][i], rust_te["bpp_37"][i], rust_te["bpp_50"][i])
        bpp_list.append(b)
        pair_list.append(pf)
    bpp_te, pair_te = np.stack(bpp_list, axis=0), np.stack(pair_list, axis=0)

    pred_hyb_live = infer_hybrid_ensemble(flag_ckpts, node_te, bpp_te, pair_te, device)
    hyb_diff = float(np.max(np.abs(pred_hyb_live - ood_npz["pred107_thermorna_hybrid_multi_temp"])))

    pred_m1m_mt_live = infer_hybrid_ensemble(m1m_mt_ckpts, node_te, bpp_te, pair_te, device)
    m1m_mt_diff = float(np.max(np.abs(pred_m1m_mt_live - ood_npz["pred107_thermorna_hybrid_matched1m_mt"])))

    n107_1t, b107_1t, p107_1t = build_single_temp_37c_tensors(seqs_te, rust_te)
    pred_m1m_37_live = infer_hybrid_ensemble(m1m_37_ckpts, n107_1t, b107_1t, p107_1t, device)
    m1m_37_diff = float(np.max(np.abs(pred_m1m_37_live - ood_npz["pred107_thermorna_hybrid_matched1m_37c"])))

    live_boot_107 = bootstrap_sequence_metrics(y_te, pred_hyb_live.astype(np.float32), TARGETS_5, n_boot=5000, seed=42)
    rep_107 = ood_json["openvaccine_107_cluster_ood_test"]["ThermoRNA-Hybrid (Multi-Temp)"]["mcrmse"]
    delta_vs_deg = paired_bootstrap_delta_mcrmse(
        y_te,
        pred_hyb_live.astype(np.float32),
        ood_npz["pred107_degscore_refit_mfe_ridge"],
        n_boot=5000,
        seed=42,
    )
    delta_m1m_mt_37 = paired_bootstrap_delta_mcrmse(
        y_te,
        pred_m1m_mt_live.astype(np.float32),
        pred_m1m_37_live.astype(np.float32),
        n_boot=5000,
        seed=42,
    )

    y_130 = ood_npz["y_130_91"]
    p130_hyb = ood_npz["pred130_thermorna_hybrid_multi_temp"]
    boot_130 = bootstrap_sequence_metrics(y_130, p130_hyb, TARGETS_3, n_boot=5000, seed=42)
    rep_130 = ood_json["openvaccine_130_private_test_91nt"]["ThermoRNA-Hybrid (Multi-Temp)"]["mcrmse"]

    check_step(
        "4. Live Checkpoint Re-Inference & Two-Sided 5000-Bootstrap",
        "LIVE RECOMPUTED (107 live from 9 .pt + Ridge; 130 bootstrap from SHA-256 ood_predictions.npz)",
        (
            ridge_diff < 1e-3
            and hyb_diff < 2e-3
            and m1m_mt_diff < 2e-3
            and m1m_37_diff < 2e-3
            and abs(live_boot_107["mcrmse"] - rep_107) < 1e-4
            and abs(boot_130["mcrmse"] - rep_130) < 1e-4
        ),
        f"all 11/11 release assets SHA-256 verified; ridge_diff={ridge_diff:.2e}, hyb139_diff={hyb_diff:.2e}, "
        f"m1m_mt_diff={m1m_mt_diff:.2e}, m1m_37_diff={m1m_37_diff:.2e}; 107-OOD MCRMSE={live_boot_107['mcrmse']:.4f} "
        f"(Delta vs DegScore-Refit={delta_vs_deg['delta_mcrmse']:+.4f}, two-sided p={delta_vs_deg['p_value_two_sided']:.4f}); "
        f"1.03M MT vs 37C Delta={delta_m1m_mt_37['delta_mcrmse']:+.5f} (two-sided p={delta_m1m_mt_37['p_value_two_sided']:.4f}); "
        f"130-LenOOD MCRMSE={boot_130['mcrmse']:.4f}",
    )

    # 5. Cross-dataset zero-shot verification (checked against archived JSON; live script: run_persist_ribonanza_eval.py)
    cross_path = PROJECT_ROOT / "results" / "cross_dataset_zero_shot.json"
    if not cross_path.exists():
        check_step(
            "5. Cross-Dataset Zero-Shot Summary",
            "ARCHIVED JSON VERIFIED (re-run live via scripts/run_persist_ribonanza_eval.py)",
            False,
            f"FAIL: missing {cross_path}",
        )
    try:
        cross_json = json.loads(cross_path.read_text())
    except Exception as exc:
        check_step(
            "5. Cross-Dataset Zero-Shot Summary",
            "ARCHIVED JSON VERIFIED (re-run live via scripts/run_persist_ribonanza_eval.py)",
            False,
            f"FAIL: unreadable JSON in {cross_path.name}: {exc}",
        )

    cross_ok, cross_errors, cross_summary = validate_cross_dataset_zero_shot(cross_json)
    n_valid_pairs = cross_summary["n_valid_pairs"]
    paired_errors = cross_summary["paired_errors"]
    if cross_summary["paired_valid"]:
        paired_status = f"PASS: paired bootstrap CIs verified ({n_valid_pairs}/{TOTAL_EXPECTED_PAIRED_COMPARISONS} pairs)"
    elif any("missing" in err and "paired_bootstrap_comparisons" in err for err in paired_errors):
        paired_status = "FAIL: paired_bootstrap_comparisons missing"
    else:
        err_preview = "; ".join(paired_errors[:3])
        if len(paired_errors) > 3:
            err_preview += f"; ... (+{len(paired_errors) - 3} more)"
        paired_status = (
            f"FAIL: paired_bootstrap_comparisons invalid "
            f"({n_valid_pairs}/{TOTAL_EXPECTED_PAIRED_COMPARISONS} valid pairs; {err_preview})"
        )

    def _fmt_num(val: object) -> str:
        return f"{val:.4f}" if isinstance(val, float) else "MISSING"

    non_paired_errors = [e for e in cross_errors if e not in paired_errors]
    extra_err_note = f"; metric errors: {'; '.join(non_paired_errors[:3])}" if non_paired_errors else ""
    check_step(
        "5. Cross-Dataset Zero-Shot Summary",
        "ARCHIVED JSON VERIFIED (re-run live via scripts/run_persist_ribonanza_eval.py)",
        cross_ok,
        f"PERSIST-seq(n=193 amplicon k_deg) Ridge r={_fmt_num(cross_summary['p_ridge_r'])}/"
        f"rho={_fmt_num(cross_summary['p_ridge_rho'])}, "
        f"Hybrid-50C r={_fmt_num(cross_summary['p_hyb50_r'])}/"
        f"rho={_fmt_num(cross_summary['p_hyb50_rho'])} ({paired_status}); "
        f"Ribonanza 2A3 Hybrid={_fmt_num(cross_summary['r_2a3_rho'])}, "
        f"DMS Rust-37C={_fmt_num(cross_summary['r_dms_rust37'])}{extra_err_note}",
    )

    # 6. Therapeutic Pareto Codon Designs: 100% non-pathogen, synonymous translation & live Rust re-scoring
    pareto_json = json.loads((PROJECT_ROOT / "results" / "pareto_therapeutic_designs.json").read_text())
    expected_targets = {"hEPO", "eGFP", "hFIX", "Firefly_Luciferase", "Human_CFTR"}
    actual_targets = set(pareto_json["targets"].keys())
    pareto_errors: List[str] = []
    if actual_targets != expected_targets:
        pareto_errors.append(f"Unexpected targets: {sorted(actual_targets)}")
    n_designs_checked = 0
    max_score_diff = 0.0
    for key, tinfo in pareto_json["targets"].items():
        if key not in prots:
            pareto_errors.append(f"Unknown therapeutic protein key {key}")
            continue
        prot = prots[key]["protein"]
        for d in tinfo["designs"]:
            seq = d["sequence"]
            if translate_rna(seq) != prot:
                pareto_errors.append(f"Synonymous translation failed on {key}/{d['label']}")
            n_designs_checked += 1
            if d["label"].startswith("ThermoRNA-Pareto") and d["max_homopolymer"] > 4:
                pareto_errors.append(f"Homopolymer violation on {key}/{d['label']}: {d['max_homopolymer']}")
            if d["is_pareto_3obj"] and d["max_homopolymer"] > 4:
                pareto_errors.append(f"Infeasible HP>4 marked Pareto on {key}/{d['label']}")
        d_cai = next((x for x in tinfo["designs"] if x["label"] == "CAI-Optimal"), None)
        d_open = next((x for x in tinfo["designs"] if x["label"] == "CAI-Optimal (HP<=4, 5'-Open)"), None)
        if d_cai is None or d_open is None:
            pareto_errors.append(f"Missing CAI baseline(s) on {key}")
        else:
            if d_cai["sequence"] == d_open["sequence"]:
                pareto_errors.append(f"Degenerate CAI baseline on {key}")
            if d_open["max_homopolymer"] > 4:
                pareto_errors.append(f"HP>4 on CAI-Open baseline for {key}: {d_open['max_homopolymer']}")
        for lbl in ("CAI-Optimal", "ThermoRNA-Pareto-Balanced"):
            d = next((x for x in tinfo["designs"] if x["label"] == lbl), None)
            if d is None:
                pareto_errors.append(f"Missing {lbl} on {key}")
                continue
            live = thermorna_rs.score_mrna_candidate_py(lbl, d["sequence"], prot, 150)
            max_score_diff = max(max_score_diff, abs(float(live["hyd_per_nt_50"]) - float(d["hyd_per_nt_50"])))
            if float(live["max_conservation_error"]) >= 1e-11:
                pareto_errors.append(
                    f"Conservation error >= 1e-11 on {key}/{lbl}: {float(live['max_conservation_error']):.2e}"
                )
    check_step(
        "6. Non-Pathogen Therapeutic Pareto Designs (5 Proteins)",
        "LIVE RECOMPUTED",
        len(pareto_errors) == 0 and n_designs_checked == 51 and max_score_diff < 1e-4,
        (
            f"{n_designs_checked}/51 designs across {sorted(actual_targets)} 100% synonymous, "
            f"strict HP<=4 Pareto feasible, live re-score diff={max_score_diff:.2e}"
            if not pareto_errors
            else f"FAIL: {'; '.join(pareto_errors[:3])}"
        ),
    )

    # 7. Zero-PII and zero hardcoded user-path hygiene scan
    pat_user = re.compile("/" + "Users/|/" + r"home/[a-zA-Z0-9_-]+/")
    pat_email = re.compile(r"[a-zA-Z0-9._%+-]+@(?!example\.com|users\.noreply\.github\.com)[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    offenders = []
    scan_roots = [
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "rust" / "src",
        PROJECT_ROOT / "tests",
        PROJECT_ROOT / "results",
    ]
    scan_files = [PROJECT_ROOT / "README.md", PROJECT_ROOT / "pyproject.toml", PROJECT_ROOT / "verify_thermorna.py"]
    for d in scan_roots:
        if d.exists():
            for ext in ("*.py", "*.rs", "*.json", "*.csv", "*.md", "*.toml"):
                scan_files.extend(d.rglob(ext))
    for f in scan_files:
        if not f.exists():
            continue
        txt = f.read_text(errors="ignore")
        if pat_user.search(txt) or pat_email.search(txt):
            offenders.append(str(f.relative_to(PROJECT_ROOT)))
    check_step(
        "7. Zero-PII & Path Hygiene",
        "LIVE RECOMPUTED",
        len(offenders) == 0,
        f"Scanned {len(scan_files)} files; offenders={offenders}",
    )

    print(f"\nALL 7/7 VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
