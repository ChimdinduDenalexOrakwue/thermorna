"""True Capacity-Matched (~1.05M and ~1.39M) Multi-Temperature & Physics Ablation Suite
+ Two-Sided Paired Bootstrap Refresh for OOD & PERSIST-seq Benchmarks.

Eliminates the 1.05M vs 1.39M parameter-count confound by comparing:
  1. ~1.05M Capacity-Matched Cohort:
     - Seq-Only Neural (d=144, h=6): 1,045,589 params (existing locked 3-seed baseline)
     - ThermoRNA-Hybrid 37C-Only (1-temp GCN, in_dim=72, pair_dim=4, d=132, h=4): 1,026,081 params
     - ThermoRNA-Hybrid Multi-Temp (3-temp GCN, in_dim=100, pair_dim=7, d=124, h=4): 1,033,697 params
  2. ~1.39M Capacity-Matched Cohort:
     - Seq-Only Neural (d=168, h=6): 1,419,437 params (matched upward to 1.39M flagship)
     - ThermoRNA-Hybrid 37C-Only (3-slot duplicated 37C, d=144, h=6): 1,389,005 params (existing)
     - ThermoRNA-Hybrid Multi-Temp (Flagship, d=144, h=6): 1,389,005 params (existing)

Also refreshes all paired bootstrap tests in `results/ood_benchmarks.json` with exact two-sided
p-values and adds paired bootstrap uncertainty for top-model PERSIST-seq comparisons in
`results/cross_dataset_zero_shot.json`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch

from thermorna.data import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_DIR,
    TARGETS_3,
    TARGETS_5,
    load_openvaccine_107,
    load_openvaccine_130,
)
from thermorna.features import (
    build_biophysical_node_features,
    build_pair_tensors,
    build_physics_ridge_window_features,
    encode_sequence_chemistry,
    extract_rust_multitemp_dataset,
)
from thermorna.metrics import (
    bootstrap_sequence_metrics,
    mcrmse_from_arrays,
    paired_bootstrap_delta_corr_1d,
    paired_bootstrap_delta_mcrmse,
)
from thermorna.models import SeqOnlyBiGRUTransformer, ThermoRNAHybridNet

torch.set_num_threads(4)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stack_targets(df: pd.DataFrame, target_cols: List[str], seq_scored: int) -> np.ndarray:
    n = len(df)
    k = len(target_cols)
    arr = np.zeros((n, seq_scored, k), dtype=np.float32)
    for t_idx, col in enumerate(target_cols):
        for i, vals in enumerate(df[col].tolist()):
            arr[i, :, t_idx] = np.asarray(vals[:seq_scored], dtype=np.float32)
    return arr


def build_single_temp_37c_features(
    seq: str, thermo: np.ndarray, bpp_37: List[Tuple[int, int, float]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build genuine single-temperature (37C-only) node (L, 72), BPP (1, L, L), and pair (L, L, 4) tensors.

    Zero 24C/50C channels and zero duplicated temperature slots:
      - node 0..35  : nucleotide one-hot (4) + 3'/5' dinucleotide one-hot (32)
      - node 36..47 : 12 exact Rust 37C 7-state Boltzmann loop channels (`thermo[:, 12:24]`)
      - node 48..71 : 4 bases x 6 unpaired/loop states at 37C (`p_unp37, ext37, hp37, bulge37, int37, ml37`)
      - bpp         : (1, L, L) symmetric P_ij(37C)
      - pair_feat   : (L, L, 4) = [P37, stack_nbr(P37), signed_dist/32, exp(-|dist|/8)]
    """
    one_hot, dinuc = encode_sequence_chemistry(seq)
    n = len(seq)
    th37 = thermo[:, 12:24]  # (L, 12)
    key37 = th37[:, :6]  # p_unp, ext, hp, bulge, int, ml at 37C
    inter37 = (one_hot[:, :, None] * key37[:, None, :]).reshape(n, 24)
    node = np.concatenate([one_hot, dinuc, th37, inter37], axis=1).astype(np.float32)

    bpp = np.zeros((1, n, n), dtype=np.float32)
    for i, j, p in bpp_37:
        if i < n and j < n:
            bpp[0, i, j] = p
            bpp[0, j, i] = p

    p37 = bpp[0]
    stack_nbr = np.zeros((n, n), dtype=np.float32)
    stack_nbr[1:, :-1] += p37[:-1, 1:]
    stack_nbr[:-1, 1:] += p37[1:, :-1]

    idx = np.arange(n, dtype=np.float32)
    dist = idx[None, :] - idx[:, None]
    pair_feat = np.zeros((n, n, 4), dtype=np.float32)
    pair_feat[:, :, 0] = p37
    pair_feat[:, :, 1] = np.clip(stack_nbr, 0.0, 2.0) * 0.5
    pair_feat[:, :, 2] = np.clip(dist / 32.0, -1.0, 1.0)
    pair_feat[:, :, 3] = np.exp(-np.abs(dist) / 8.0)
    return node, bpp, pair_feat


def mcrmse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    col_mse = torch.mean((pred - target) ** 2, dim=(0, 1))
    return torch.mean(torch.sqrt(col_mse + 1e-8))


def train_model_ensemble(
    model_type: str,
    d_model: int,
    n_heads: int,
    n_temps: int,
    X_tr: np.ndarray,
    bpp_tr: np.ndarray | None,
    pair_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    bpp_va: np.ndarray | None,
    pair_va: np.ndarray | None,
    y_va: np.ndarray,
    eval_inputs: List[Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]],
    seeds: List[int] = [42, 43, 44],
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    ckpt_prefix: Path | None = None,
) -> Tuple[List[np.ndarray], Dict]:
    device = get_device()
    n_tr = X_tr.shape[0]
    scored_tr = y_tr.shape[1]

    mean = np.zeros(X_tr.shape[-1], dtype=np.float32)
    std = np.ones(X_tr.shape[-1], dtype=np.float32)
    if X_tr.shape[-1] > 36:
        mean[36:] = X_tr[:, :, 36:].mean(axis=(0, 1))
        s = X_tr[:, :, 36:].std(axis=(0, 1))
        std[36:] = np.where(s < 1e-6, 1.0, s)

    def norm_x(arr: np.ndarray) -> np.ndarray:
        return ((arr - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    X_tr_n = norm_x(X_tr)
    X_va_n = norm_x(X_va)
    eval_n = [(norm_x(xe), be, pe) for (xe, be, pe) in eval_inputs]

    ens_preds = [
        np.zeros((xe.shape[0], xe.shape[1], y_tr.shape[-1]), dtype=np.float32)
        for (xe, _, _) in eval_inputs
    ]
    seed_val_scores = []
    n_params = 0

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if model_type == "seq_only":
            model = SeqOnlyBiGRUTransformer(
                in_dim=X_tr_n.shape[-1],
                d_model=d_model,
                n_layers=4,
                n_heads=n_heads,
                out_dim=5,
                dropout=0.15,
            ).to(device)
        elif model_type == "hybrid":
            model = ThermoRNAHybridNet(
                in_dim=X_tr_n.shape[-1],
                d_model=d_model,
                n_layers=4,
                n_heads=n_heads,
                pair_dim=pair_tr.shape[-1],
                out_dim=5,
                dropout=0.15,
                n_temps=n_temps,
            ).to(device)
        else:
            raise ValueError(model_type)

        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

        best_val = 1e9
        best_state = None
        patience = 7
        bad = 0

        for _ in range(epochs):
            model.train()
            perm = np.random.permutation(n_tr)
            for s0 in range(0, n_tr, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb = torch.from_numpy(X_tr_n[idx]).to(device)
                yb = torch.from_numpy(y_tr[idx]).to(device)
                opt.zero_grad(set_to_none=True)
                if model_type == "hybrid":
                    bb = torch.from_numpy(bpp_tr[idx]).to(device)
                    pb = torch.from_numpy(pair_tr[idx]).to(device)
                    out = model(xb, bb, pb)[:, :scored_tr, :]
                else:
                    out = model(xb)[:, :scored_tr, :]
                loss = mcrmse_loss(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            va_preds = []
            with torch.no_grad():
                for s0 in range(0, X_va_n.shape[0], batch_size):
                    xb = torch.from_numpy(X_va_n[s0 : s0 + batch_size]).to(device)
                    if model_type == "hybrid":
                        bb = torch.from_numpy(bpp_va[s0 : s0 + batch_size]).to(device)
                        pb = torch.from_numpy(pair_va[s0 : s0 + batch_size]).to(device)
                        out = model(xb, bb, pb)[:, :scored_tr, :]
                    else:
                        out = model(xb)[:, :scored_tr, :]
                    va_preds.append(out.cpu().numpy())
            va_pred = np.concatenate(va_preds, axis=0)
            val_mc, _ = mcrmse_from_arrays(y_va, va_pred)
            if val_mc < best_val:
                best_val = val_mc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        assert best_state is not None
        seed_val_scores.append(best_val)
        model.load_state_dict(best_state)
        model.eval()
        if ckpt_prefix is not None:
            ckpt_prefix.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": best_state,
                    "mean": mean,
                    "std": std,
                    "in_dim": int(X_tr_n.shape[-1]),
                    "d_model": int(d_model),
                    "n_layers": 4,
                    "n_heads": int(n_heads),
                    "n_temps": int(n_temps),
                    "pair_dim": int(pair_tr.shape[-1]) if pair_tr is not None else 0,
                    "val_mcrmse": float(best_val),
                    "n_params": n_params,
                },
                f"{ckpt_prefix}_seed{seed}.pt",
            )

        with torch.no_grad():
            for e_idx, (xe, be, pe) in enumerate(eval_n):
                ep_list = []
                for s0 in range(0, xe.shape[0], batch_size):
                    xb = torch.from_numpy(xe[s0 : s0 + batch_size]).to(device)
                    if model_type == "hybrid":
                        bb = torch.from_numpy(be[s0 : s0 + batch_size]).to(device)
                        pb = torch.from_numpy(pe[s0 : s0 + batch_size]).to(device)
                        out = model(xb, bb, pb)
                    else:
                        out = model(xb)
                    ep_list.append(out.cpu().numpy())
                ens_preds[e_idx] += np.concatenate(ep_list, axis=0) / len(seeds)

    return ens_preds, {
        "n_params": n_params,
        "d_model": int(d_model),
        "n_layers": 4,
        "n_heads": int(n_heads),
        "n_temps": int(n_temps),
        "seed_val_mcrmse": [round(s, 5) for s in seed_val_scores],
        "device": str(device),
    }


def compute_persist_paired_uncertainty(device: torch.device) -> Dict:
    """Compute exact two-sided paired bootstrap uncertainty for PERSIST-seq top-model comparisons."""
    from run_persist_ribonanza_eval import load_hybrid_ensemble, predict_hybrid_single_seq

    df_pcr = pd.read_csv(RAW_DATA_DIR / "collated_predictions_all_models_233x.csv")
    df_pcr["RNA_sequence"] = df_pcr["RNA_sequence"].astype(str).str.upper().str.replace("T", "U")
    seqs = df_pcr["RNA_sequence"].tolist()
    n = len(seqs)

    rust_193 = extract_rust_multitemp_dataset(seqs, max_span=200, bpp_cutoff=1e-3, num_threads=4)
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"
    models = load_hybrid_ensemble(ckpt_dir, device)
    ridge_npz = np.load(ckpt_dir / "thermorna_physics_ridge.npz")
    mean_r, std_r, w_r, b_r = ridge_npz["mean"], ridge_npz["std"], ridge_npz["weights"], ridge_npz["intercepts"]

    sup_ridge = np.zeros(n)
    sup_hyb_50 = np.zeros(n)
    sup_hyb_ph10 = np.zeros(n)
    aup_hyb_ph10 = np.zeros(n)
    aup_hyb_50 = np.zeros(n)

    for i, row in df_pcr.iterrows():
        seq = row["RNA_sequence"]
        L = len(seq)
        p0 = max(0, int(row["RT_PCR_start_pos"]))
        p1 = min(L, int(row["RT_PCR_end_pos"]))
        th = rust_193["thermo"][i]

        xr = build_physics_ridge_window_features(seq, th, window=4)
        xr_s = (xr - mean_r[None, :]) / std_r[None, :]
        pred_r = np.clip(xr_s @ w_r[1] + b_r[1], 0.0, None)[p0:p1]
        sup_ridge[i] = float(pred_r.sum())

        pred_h = predict_hybrid_single_seq(
            models, seq, th, rust_193["bpp_24"][i], rust_193["bpp_37"][i], rust_193["bpp_50"][i], device
        )
        ph10_pcr = np.clip(pred_h[p0:p1, 1], 0.0, None)
        p50c_pcr = np.clip(pred_h[p0:p1, 2], 0.0, None)
        sup_hyb_ph10[i] = float(ph10_pcr.sum())
        sup_hyb_50[i] = float(p50c_pcr.sum())
        aup_hyb_ph10[i] = float(ph10_pcr.mean())
        aup_hyb_50[i] = float(p50c_pcr.mean())

    y_kdeg = df_pcr["k_deg_per_hour"].values.astype(np.float64)
    mask_nluc = (df_pcr["Expt type"] == "NLuc Eterna").values

    sup_nullrec = df_pcr["SUP nullrecurrent PCR"].values
    sup_kazuki = df_pcr["SUP kazuki2 PCR"].values
    sup_deg21 = df_pcr["SUP DegScore2.1 PCR"].values
    sup_vienna = df_pcr["SUP Vienna PCR"].values

    aup_deg21 = df_pcr["AUP DegScore2.1 PCR"].values
    aup_kazuki = df_pcr["AUP kazuki2 PCR"].values
    aup_nullrec = df_pcr["AUP nullrecurrent PCR"].values

    return {
        "whole_amplicon_n193_paired_bootstrap": {
            "ridge_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(y_kdeg, sup_ridge, sup_nullrec, n_boot=5000, seed=42),
            "ridge_vs_kazuki2": paired_bootstrap_delta_corr_1d(y_kdeg, sup_ridge, sup_kazuki, n_boot=5000, seed=42),
            "ridge_vs_degscore21": paired_bootstrap_delta_corr_1d(y_kdeg, sup_ridge, sup_deg21, n_boot=5000, seed=42),
            "ridge_vs_vienna": paired_bootstrap_delta_corr_1d(y_kdeg, sup_ridge, sup_vienna, n_boot=5000, seed=42),
            "hybrid_50C_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(y_kdeg, sup_hyb_50, sup_nullrec, n_boot=5000, seed=42),
            "hybrid_50C_vs_vienna": paired_bootstrap_delta_corr_1d(y_kdeg, sup_hyb_50, sup_vienna, n_boot=5000, seed=42),
            "ridge_vs_hybrid_50C": paired_bootstrap_delta_corr_1d(y_kdeg, sup_ridge, sup_hyb_50, n_boot=5000, seed=42),
        },
        "nluc_cds_n69_paired_bootstrap": {
            "hybrid_pH10_vs_degscore21": paired_bootstrap_delta_corr_1d(y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_deg21[mask_nluc], n_boot=5000, seed=42),
            "hybrid_pH10_vs_kazuki2": paired_bootstrap_delta_corr_1d(y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_kazuki[mask_nluc], n_boot=5000, seed=42),
            "hybrid_pH10_vs_nullrecurrent": paired_bootstrap_delta_corr_1d(y_kdeg[mask_nluc], aup_hyb_ph10[mask_nluc], aup_nullrec[mask_nluc], n_boot=5000, seed=42),
            "hybrid_50C_vs_degscore21": paired_bootstrap_delta_corr_1d(y_kdeg[mask_nluc], aup_hyb_50[mask_nluc], aup_deg21[mask_nluc], n_boot=5000, seed=42),
            "hybrid_50C_vs_kazuki2": paired_bootstrap_delta_corr_1d(y_kdeg[mask_nluc], aup_hyb_50[mask_nluc], aup_kazuki[mask_nluc], n_boot=5000, seed=42),
        },
    }


def main() -> None:
    t0_all = time.perf_counter()
    device = get_device()
    print(f"=== Capacity-Matched (~1.05M & ~1.39M) Multi-Temp Ablation + Two-Sided Stats ({device}) ===")

    df_107 = load_openvaccine_107(sn_filter_only=True)
    split_df = pd.read_csv(SPLITS_DIR / "openvaccine_107_cluster_splits.csv")
    assert (df_107["ID"].values == split_df["ID"].values).all()
    df_107["ood_split"] = split_df["ood_split"].values

    df_130 = load_openvaccine_130(private_test_only=True)
    meta_130 = pd.read_csv(SPLITS_DIR / "openvaccine_130_ood_meta.csv")
    assert (df_130["ID"].values == meta_130["ID"].values).all()
    zero_ov_130 = meta_130["strict_zero_20mer_overlap"].values.astype(bool)

    idx_tr = np.where(df_107["ood_split"] == "train")[0]
    idx_va = np.where(df_107["ood_split"] == "val")[0]
    idx_te = np.where(df_107["ood_split"] == "test")[0]

    y_107 = stack_targets(df_107, TARGETS_5, seq_scored=68)
    y_tr, y_va, y_te = y_107[idx_tr], y_107[idx_va], y_107[idx_te]
    y_130_91 = stack_targets(df_130, TARGETS_3, seq_scored=91)
    y_130_102 = stack_targets(df_130, TARGETS_3, seq_scored=102)

    seqs_107 = df_107["sequence"].tolist()
    seqs_130 = df_130["sequence"].tolist()

    t0 = time.perf_counter()
    rust_107 = extract_rust_multitemp_dataset(seqs_107, max_span=0, bpp_cutoff=1e-3, num_threads=4)
    rust_130 = extract_rust_multitemp_dataset(seqs_130, max_span=0, bpp_cutoff=1e-3, num_threads=4)
    print(f"Rust 3-temp extraction done in {time.perf_counter() - t0:.2f}s")

    # Build Multi-Temp tensors (in_dim=100, bpp=3, pair=7)
    bio_node_107 = np.stack([build_biophysical_node_features(s, th) for s, th in zip(seqs_107, rust_107["thermo"])], axis=0)
    bio_node_130 = np.stack([build_biophysical_node_features(s, th) for s, th in zip(seqs_130, rust_130["thermo"])], axis=0)
    bpp_107_l, pair_107_l = [], []
    for i in range(len(seqs_107)):
        b, pf = build_pair_tensors(107, rust_107["bpp_24"][i], rust_107["bpp_37"][i], rust_107["bpp_50"][i])
        bpp_107_l.append(b)
        pair_107_l.append(pf)
    bpp_107, pair_107 = np.stack(bpp_107_l, axis=0), np.stack(pair_107_l, axis=0)

    bpp_130_l, pair_130_l = [], []
    for i in range(len(seqs_130)):
        b, pf = build_pair_tensors(130, rust_130["bpp_24"][i], rust_130["bpp_37"][i], rust_130["bpp_50"][i])
        bpp_130_l.append(b)
        pair_130_l.append(pf)
    bpp_130, pair_130 = np.stack(bpp_130_l, axis=0), np.stack(pair_130_l, axis=0)

    # Build genuine 37C-only tensors (in_dim=72, bpp=1, pair=4)
    n107_1t_l, b107_1t_l, p107_1t_l = [], [], []
    for i, (s, th) in enumerate(zip(seqs_107, rust_107["thermo"])):
        nd, bp, pf = build_single_temp_37c_features(s, th, rust_107["bpp_37"][i])
        n107_1t_l.append(nd)
        b107_1t_l.append(bp)
        p107_1t_l.append(pf)
    n107_1t = np.stack(n107_1t_l, axis=0)
    b107_1t = np.stack(b107_1t_l, axis=0)
    p107_1t = np.stack(p107_1t_l, axis=0)

    n130_1t_l, b130_1t_l, p130_1t_l = [], [], []
    for i, (s, th) in enumerate(zip(seqs_130, rust_130["thermo"])):
        nd, bp, pf = build_single_temp_37c_features(s, th, rust_130["bpp_37"][i])
        n130_1t_l.append(nd)
        b130_1t_l.append(bp)
        p130_1t_l.append(pf)
    n130_1t = np.stack(n130_1t_l, axis=0)
    b130_1t = np.stack(b130_1t_l, axis=0)
    p130_1t = np.stack(p130_1t_l, axis=0)

    # Sequence-only tensors (in_dim=36)
    seq_node_107 = np.stack([np.concatenate(encode_sequence_chemistry(s), axis=1) for s in seqs_107], axis=0)
    seq_node_130 = np.stack([np.concatenate(encode_sequence_chemistry(s), axis=1) for s in seqs_130], axis=0)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints"

    # 1. Capacity-matched Multi-Temp (~1.03M, d=124, h=4, n_temps=3 -> 1,033,697 params)
    t0 = time.perf_counter()
    (mt1m_107_full, mt1m_130_full), mt1m_meta = train_model_ensemble(
        model_type="hybrid",
        d_model=124,
        n_heads=4,
        n_temps=3,
        X_tr=bio_node_107[idx_tr],
        bpp_tr=bpp_107[idx_tr],
        pair_tr=pair_107[idx_tr],
        y_tr=y_tr,
        X_va=bio_node_107[idx_va],
        bpp_va=bpp_107[idx_va],
        pair_va=pair_107[idx_va],
        y_va=y_va,
        eval_inputs=[
            (bio_node_107[idx_te], bpp_107[idx_te], pair_107[idx_te]),
            (bio_node_130, bpp_130, pair_130),
        ],
        ckpt_prefix=ckpt_dir / "thermorna_hybrid_matched1m_mt",
    )
    print(f"Capacity-matched Multi-Temp ({mt1m_meta['n_params']:,} params) done in {time.perf_counter()-t0:.1f}s: {mt1m_meta}")

    # 2. Capacity-matched genuine 37C-Only (~1.03M, d=132, h=4, n_temps=1 -> 1,026,081 params)
    t0 = time.perf_counter()
    (t37_1m_107_full, t37_1m_130_full), t37_1m_meta = train_model_ensemble(
        model_type="hybrid",
        d_model=132,
        n_heads=4,
        n_temps=1,
        X_tr=n107_1t[idx_tr],
        bpp_tr=b107_1t[idx_tr],
        pair_tr=p107_1t[idx_tr],
        y_tr=y_tr,
        X_va=n107_1t[idx_va],
        bpp_va=b107_1t[idx_va],
        pair_va=p107_1t[idx_va],
        y_va=y_va,
        eval_inputs=[
            (n107_1t[idx_te], b107_1t[idx_te], p107_1t[idx_te]),
            (n130_1t, b130_1t, p130_1t),
        ],
        ckpt_prefix=ckpt_dir / "thermorna_hybrid_matched1m_37c",
    )
    print(f"Capacity-matched 37C-Only ({t37_1m_meta['n_params']:,} params) done in {time.perf_counter()-t0:.1f}s: {t37_1m_meta}")

    # 3. Capacity-matched upward Seq-Only (~1.42M, d=168, h=6 -> 1,419,437 params) vs 1.39M flagship
    t0 = time.perf_counter()
    (seq14_107_full, seq14_130_full), seq14_meta = train_model_ensemble(
        model_type="seq_only",
        d_model=168,
        n_heads=6,
        n_temps=0,
        X_tr=seq_node_107[idx_tr],
        bpp_tr=None,
        pair_tr=None,
        y_tr=y_tr,
        X_va=seq_node_107[idx_va],
        bpp_va=None,
        pair_va=None,
        y_va=y_va,
        eval_inputs=[
            (seq_node_107[idx_te], None, None),
            (seq_node_130, None, None),
        ],
        ckpt_prefix=None,
    )
    print(f"Capacity-matched Seq-Only 1.42M ({seq14_meta['n_params']:,} params) done in {time.perf_counter()-t0:.1f}s: {seq14_meta}")

    # Load existing locked predictions and OOD JSON
    ood_json_path = PROJECT_ROOT / "results" / "ood_benchmarks.json"
    ood_npz_path = PROJECT_ROOT / "results" / "ood_predictions.npz"
    ood_json = json.loads(ood_json_path.read_text())
    existing_npz = dict(np.load(ood_npz_path))

    # Extract slices
    mt1m_107 = mt1m_107_full[:, :68, :]
    mt1m_130_91 = mt1m_130_full[:, :91, :3]
    mt1m_130_102 = mt1m_130_full[:, :102, :3]

    t37_1m_107 = t37_1m_107_full[:, :68, :]
    t37_1m_130_91 = t37_1m_130_full[:, :91, :3]
    t37_1m_130_102 = t37_1m_130_full[:, :102, :3]

    seq14_107 = seq14_107_full[:, :68, :]
    seq14_130_91 = seq14_130_full[:, :91, :3]
    seq14_130_102 = seq14_130_full[:, :102, :3]

    seq10_107 = existing_npz["pred107_seq_only_neural_conv_trans"]
    seq10_130_91 = existing_npz["pred130_seq_only_neural_conv_trans"]
    flag_107 = existing_npz["pred107_thermorna_hybrid_multi_temp"]
    flag_130_91 = existing_npz["pred130_thermorna_hybrid_multi_temp"]

    # Evaluate capacity-matched models with 5,000-bootstrap 95% CIs
    cm_models = {
        "Seq-Only Neural (1.05M, d=144)": (seq10_107, seq10_130_91, None, {"n_params": 1045589, "d_model": 144, "n_layers": 4, "n_heads": 6, "n_temps": 0}),
        "ThermoRNA-Hybrid 37C-Only (1.03M, 1-Temp GCN, d=132)": (t37_1m_107, t37_1m_130_91, t37_1m_130_102, t37_1m_meta),
        "ThermoRNA-Hybrid Multi-Temp (1.03M, 3-Temp GCN, d=124)": (mt1m_107, mt1m_130_91, mt1m_130_102, mt1m_meta),
        "Seq-Only Neural (1.42M, d=168)": (seq14_107, seq14_130_91, seq14_130_102, seq14_meta),
        "ThermoRNA-Hybrid Multi-Temp (1.39M Flagship, d=144)": (flag_107, flag_130_91, None, {"n_params": 1389005, "d_model": 144, "n_layers": 4, "n_heads": 6, "n_temps": 3}),
    }

    cm_report: Dict[str, object] = {
        "runtime_sec": round(time.perf_counter() - t0_all, 2),
        "models": {},
        "paired_two_sided_bootstrap": {},
    }

    for name, (p107, p130_91, p130_102, meta) in cm_models.items():
        m107 = bootstrap_sequence_metrics(y_te, p107, TARGETS_5, n_boot=5000, seed=42)
        m130_91 = bootstrap_sequence_metrics(y_130_91, p130_91, TARGETS_3, n_boot=5000, seed=42)
        m130_z = bootstrap_sequence_metrics(y_130_91[zero_ov_130], p130_91[zero_ov_130], TARGETS_3, n_boot=5000, seed=42)
        rec = {
            "meta": meta,
            "openvaccine_107_cluster_ood": m107,
            "openvaccine_130_private_test_91nt": m130_91,
            "openvaccine_130_strict_zero20mer_91nt": m130_z,
        }
        if p130_102 is not None:
            rec["openvaccine_130_private_test_102nt"] = bootstrap_sequence_metrics(y_130_102, p130_102, TARGETS_3, n_boot=5000, seed=42)
        cm_report["models"][name] = rec
        print(
            f"  {name:54s} | params={meta['n_params']:9,d} | 107={m107['mcrmse']:.4f} {m107['mcrmse_ci95']} "
            f"| 130={m130_91['mcrmse']:.4f} {m130_91['mcrmse_ci95']}"
        )

    # Exact two-sided paired bootstrap comparisons for capacity-matched cohorts
    cm_pairs = {
        "matched1m_mt_vs_37c_107": paired_bootstrap_delta_mcrmse(y_te, mt1m_107, t37_1m_107, n_boot=5000, seed=42),
        "matched1m_mt_vs_37c_130": paired_bootstrap_delta_mcrmse(y_130_91, mt1m_130_91, t37_1m_130_91, n_boot=5000, seed=42),
        "matched1m_mt_vs_seq10_107": paired_bootstrap_delta_mcrmse(y_te, mt1m_107, seq10_107, n_boot=5000, seed=42),
        "matched1m_mt_vs_seq10_130": paired_bootstrap_delta_mcrmse(y_130_91, mt1m_130_91, seq10_130_91, n_boot=5000, seed=42),
        "matched1m_37c_vs_seq10_107": paired_bootstrap_delta_mcrmse(y_te, t37_1m_107, seq10_107, n_boot=5000, seed=42),
        "matched1m_37c_vs_seq10_130": paired_bootstrap_delta_mcrmse(y_130_91, t37_1m_130_91, seq10_130_91, n_boot=5000, seed=42),
        "flagship139m_vs_seq142m_107": paired_bootstrap_delta_mcrmse(y_te, flag_107, seq14_107, n_boot=5000, seed=42),
        "flagship139m_vs_seq142m_130": paired_bootstrap_delta_mcrmse(y_130_91, flag_130_91, seq14_130_91, n_boot=5000, seed=42),
        "flagship139m_vs_matched1m_mt_107": paired_bootstrap_delta_mcrmse(y_te, flag_107, mt1m_107, n_boot=5000, seed=42),
        "flagship139m_vs_matched1m_mt_130": paired_bootstrap_delta_mcrmse(y_130_91, flag_130_91, mt1m_130_91, n_boot=5000, seed=42),
    }
    cm_report["paired_two_sided_bootstrap"] = cm_pairs
    print("\n=== Capacity-Matched Two-Sided Paired Bootstrap Comparisons ===")
    for k, v in cm_pairs.items():
        print(f"  {k:34s}: delta={v['delta_mcrmse']:+.5f} [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}] p_2s={v['p_value_two_sided']:.4f}")

    # Refresh ALL paired_bootstrap_vs_baselines in ood_benchmarks.json with exact two-sided p-values
    name_to_key = {
        "ViennaRNA-AUP": "viennarna_aup",
        "DegScore-2.1 (Published)": "degscore_21_published",
        "DegScore-Refit (MFE Ridge)": "degscore_refit_mfe_ridge",
        "ThermoRNA-Physics (Ridge)": "thermorna_physics_ridge",
        "ThermoRNA-Physics (HistGBDT)": "thermorna_physics_histgbdt",
        "Seq-Only Neural (Conv+Trans)": "seq_only_neural_conv_trans",
        "ThermoRNA-Hybrid (37C-Only Ablation)": "thermorna_hybrid_37c_only_ablation",
    }
    refreshed_107 = {}
    refreshed_130 = {}
    for bname, bkey in name_to_key.items():
        refreshed_107[bname] = paired_bootstrap_delta_mcrmse(
            y_te, flag_107, existing_npz[f"pred107_{bkey}"], n_boot=5000, seed=42
        )
        refreshed_130[bname] = paired_bootstrap_delta_mcrmse(
            y_130_91, flag_130_91, existing_npz[f"pred130_{bkey}"], n_boot=5000, seed=42
        )
    ood_json["paired_bootstrap_vs_baselines"] = {
        "107_cluster_ood": refreshed_107,
        "130_length_round_ood": refreshed_130,
        "physics_ridge_vs_degscore_refit_107": paired_bootstrap_delta_mcrmse(
            y_te,
            existing_npz["pred107_thermorna_physics_ridge"],
            existing_npz["pred107_degscore_refit_mfe_ridge"],
            n_boot=5000,
            seed=42,
        ),
        "physics_ridge_vs_degscore_refit_130": paired_bootstrap_delta_mcrmse(
            y_130_91,
            existing_npz["pred130_thermorna_physics_ridge"],
            existing_npz["pred130_degscore_refit_mfe_ridge"],
            n_boot=5000,
            seed=42,
        ),
    }
    ood_json["capacity_matched_ablation"] = cm_report
    ood_json_path.write_text(json.dumps(ood_json, indent=2))
    (PROJECT_ROOT / "results" / "capacity_matched_ablation.json").write_text(json.dumps(cm_report, indent=2))

    # Append capacity-matched prediction arrays into ood_predictions.npz
    existing_npz["pred107_thermorna_hybrid_matched1m_mt"] = mt1m_107
    existing_npz["pred130_thermorna_hybrid_matched1m_mt"] = mt1m_130_91
    existing_npz["pred107_thermorna_hybrid_matched1m_37c"] = t37_1m_107
    existing_npz["pred130_thermorna_hybrid_matched1m_37c"] = t37_1m_130_91
    existing_npz["pred107_seq_only_neural_142m"] = seq14_107
    existing_npz["pred130_seq_only_neural_142m"] = seq14_130_91
    np.savez_compressed(ood_npz_path, **existing_npz)

    # Also compute exact paired bootstrap comparisons for PERSIST-seq top models!
    print("\n=== Computing PERSIST-seq Paired Bootstrap Top-Model Comparisons ===")
    persist_paired = compute_persist_paired_uncertainty(device)
    cross_path = PROJECT_ROOT / "results" / "cross_dataset_zero_shot.json"
    cross_json = json.loads(cross_path.read_text())
    cross_json["persist_233_zero_shot"]["paired_bootstrap_comparisons"] = persist_paired
    cross_path.write_text(json.dumps(cross_json, indent=2))
    for grp, comps in persist_paired.items():
        print(f"  [{grp}]")
        for cname, cv in comps.items():
            print(
                f"    {cname:30s}: d_r={cv['delta_pearson_r']:+.4f} [{cv['delta_pearson_ci95'][0]:+.4f}, {cv['delta_pearson_ci95'][1]:+.4f}] (p={cv['p_value_two_sided_pearson']:.4f}) | "
                f"d_rho={cv['delta_spearman_rho']:+.4f} [{cv['delta_spearman_ci95'][0]:+.4f}, {cv['delta_spearman_ci95'][1]:+.4f}] (p={cv['p_value_two_sided_spearman']:.4f})"
            )

    print(f"\nCompleted capacity-matched ablation + two-sided stats in {time.perf_counter()-t0_all:.1f}s.")


if __name__ == "__main__":
    main()
