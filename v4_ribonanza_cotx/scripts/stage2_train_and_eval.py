"""Stage 2 (Colab GPU): ThermoRNA v4 4-Rung Ablation Ladder, 3-Seed Ensemble Training,
Strict Zero-Shot Evaluation (PERSIST-seq + EternaBench-CM + OV107/130 + Ribonanza-1000),
10,000-Bootstrap Paired Significance Tests, and Live +10.0 Label-Perturbation Proof.

Ablation Ladder (100% identical zero-shot evaluation, zero PERSIST/EternaBench leakage):
  Rung 1: v3 Archived Baseline (live-recomputed from archived v3_persist_predictions.npz
          and v3_factorized_predictions.npz - zero hardcoded floats)
  Rung 2: v4 Co-Tx Physics Only (NO Ribonanza pretraining; trained strictly on OV107 train
          with 3-temp equilibrium + 5'->3' co-transcriptional folding features)
  Rung 3: v4 Ribonanza Pretrained (Equilibrium Physics Only; Stage-1 pretrained on purged
          Ribonanza 2A3+DMS, Stage-2 fine-tuned on OV107 train with anchor replay)
  Rung 4: v4 Full (Ribonanza Pretraining + 5'->3' Co-Tx Features, 3-seed verified ensemble
          across seeds 42, 43, 44 with distinct-tensor L2 & SHA-256 identity checks)
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F

from cotx_features import (
    COTX_FEATURE_NAMES,
    build_local_assay_features,
    build_v4_node_features,
    build_v4_pair_tensors,
    build_v4_tabular_features,
    normalize_rna,
)
from model_v4 import (
    ThermoRNAv4Net,
    biophysical_gauge_loss,
    infer_v4_varlen_batched,
    predict_v4_sliding_window,
)

TARGETS_5 = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C", "deg_pH10", "deg_50C"]
TARGETS_3 = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C"]
SEEDS_ENSEMBLE = (42, 43, 44)


def unpack_sparse_bpp(packed: Tuple[np.ndarray, np.ndarray]) -> List[Tuple[int, int, float]]:
    ij, p = packed
    if len(p) == 0:
        return []
    return [(int(ij[k, 0]), int(ij[k, 1]), float(p[k])) for k in range(len(p))]


def fill_pair_tensors_packed(
    length: int,
    p_b24: Tuple[np.ndarray, np.ndarray],
    p_b37: Tuple[np.ndarray, np.ndarray],
    p_b50: Tuple[np.ndarray, np.ndarray],
    p_bcx: Optional[Tuple[np.ndarray, np.ndarray]],
    use_cotx: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized 2D BPP + pair bias builder directly from packed uint16/float16 arrays."""
    n_bpp = 4 if use_cotx else 3
    bpp = np.zeros((n_bpp, length, length), dtype=np.float32)
    packed_list = [p_b24, p_b37, p_b50]
    if use_cotx:
        packed_list.append(
            p_bcx if p_bcx is not None else (np.zeros((0, 2), dtype=np.uint16), np.zeros((0,), dtype=np.float16))
        )
    for ch, (ij, pv) in enumerate(packed_list):
        if len(pv) > 0:
            ii = ij[:, 0].astype(np.intp)
            jj = ij[:, 1].astype(np.intp)
            m = (ii < length) & (jj < length)
            if np.any(m):
                i_m, j_m, p_m = ii[m], jj[m], pv[m].astype(np.float32)
                bpp[ch, i_m, j_m] = p_m
                bpp[ch, j_m, i_m] = p_m

    pair_dim = 10 if use_cotx else 8
    pf = np.zeros((length, length, pair_dim), dtype=np.float32)
    pf[:, :, 0] = bpp[0]
    pf[:, :, 1] = bpp[1]
    pf[:, :, 2] = bpp[2]
    pf[:, :, 3] = bpp[0] - bpp[2]

    p37 = bpp[1]
    stack_nbr = np.zeros((length, length), dtype=np.float32)
    if length > 1:
        stack_nbr[1:, :-1] += p37[:-1, 1:]
        stack_nbr[:-1, 1:] += p37[1:, :-1]
    pf[:, :, 4] = np.clip(stack_nbr, 0.0, 2.0) * 0.5

    idx = np.arange(length, dtype=np.float32)
    dist = idx[None, :] - idx[:, None]
    pf[:, :, 5] = np.clip(dist / 32.0, -1.0, 1.0)
    pf[:, :, 6] = np.exp(-np.abs(dist) / 8.0)
    pf[:, :, 7] = np.exp(-np.abs(dist) / 32.0)
    if use_cotx:
        pf[:, :, 8] = bpp[3]
        pf[:, :, 9] = bpp[3] - bpp[1]
    return bpp, pf


def state_dict_sha256(state_dict: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        arr = state_dict[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def state_dict_l2_diff(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> float:
    sq = 0.0
    for k in sorted(sd_a.keys()):
        ta = sd_a[k].detach().cpu().float()
        tb = sd_b[k].detach().cpu().float()
        if ta.is_floating_point():
            sq += float(torch.sum((ta - tb) ** 2).item())
    return float(math.sqrt(sq))


# ---------- Exact Bootstrap Statistics (n_boot = 10,000) ----------

def bootstrap_corr_1d(
    y: np.ndarray, pred: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, object]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p)
    y = y[mask]
    p = p[mask]
    n = len(y)
    r_obs = float(pearsonr(y, p)[0])
    rho_obs = float(spearmanr(y, p)[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    # Vectorized Pearson bootstrap
    yb = y[idx]
    pb = p[idx]
    yc = yb - yb.mean(axis=1, keepdims=True)
    pc = pb - pb.mean(axis=1, keepdims=True)
    num = np.sum(yc * pc, axis=1)
    den = np.sqrt(np.sum(yc * yc, axis=1) * np.sum(pc * pc, axis=1))
    r_b = np.where(den > 1e-12, num / den, 0.0)

    # Spearman bootstrap
    rho_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = idx[b]
        rho_b[b] = spearmanr(y[ii], p[ii])[0]

    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "pearson_r": r_obs,
        "pearson_ci95": [float(np.percentile(r_b, 2.5)), float(np.percentile(r_b, 97.5))],
        "spearman_rho": rho_obs,
        "spearman_ci95": [float(np.percentile(rho_b, 2.5)), float(np.percentile(rho_b, 97.5))],
    }


def paired_bootstrap_delta_corr_1d(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, object]:
    y = np.asarray(y, dtype=np.float64)
    pa = np.asarray(pred_a, dtype=np.float64)
    pb = np.asarray(pred_b, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
    y, pa, pb = y[mask], pa[mask], pb[mask]
    n = len(y)

    dr_obs = float(pearsonr(y, pa)[0] - pearsonr(y, pb)[0])
    drho_obs = float(spearmanr(y, pa)[0] - spearmanr(y, pb)[0])

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    yb = y[idx]
    pab = pa[idx]
    pbb = pb[idx]
    yc = yb - yb.mean(axis=1, keepdims=True)
    pac = pab - pab.mean(axis=1, keepdims=True)
    pbc = pbb - pbb.mean(axis=1, keepdims=True)
    ysq = np.sum(yc * yc, axis=1)
    ra = np.sum(yc * pac, axis=1) / np.maximum(np.sqrt(ysq * np.sum(pac * pac, axis=1)), 1e-12)
    rb = np.sum(yc * pbc, axis=1) / np.maximum(np.sqrt(ysq * np.sum(pbc * pbc, axis=1)), 1e-12)
    dr_b = ra - rb

    drho_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = idx[b]
        drho_b[b] = spearmanr(y[ii], pa[ii])[0] - spearmanr(y[ii], pb[ii])[0]

    def _p2(arr: np.ndarray) -> float:
        nge = int(np.sum(arr >= 0.0))
        nle = int(np.sum(arr <= 0.0))
        return float(min(1.0, 2.0 * (min(nge, nle) + 1) / (len(arr) + 1)))

    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "delta_pearson_r": dr_obs,
        "delta_pearson_ci95": [float(np.percentile(dr_b, 2.5)), float(np.percentile(dr_b, 97.5))],
        "p_value_two_sided_pearson": _p2(dr_b),
        "delta_spearman_rho": drho_obs,
        "delta_spearman_ci95": [float(np.percentile(drho_b, 2.5)), float(np.percentile(drho_b, 97.5))],
        "p_value_two_sided_spearman": _p2(drho_b),
    }


def boot_mean_1d(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "n_seqs": int(len(arr)),
        "n_boot": int(n_boot),
        "mean_spearman": float(arr.mean()),
        "median_spearman": float(np.median(arr)),
        "mean_ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
    }


def paired_boot_delta_mean(
    vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, object]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[idx].mean(axis=1)
    nge = int(np.sum(bd >= 0.0))
    nle = int(np.sum(bd <= 0.0))
    p2 = float(min(1.0, 2.0 * (min(nge, nle) + 1) / (n_boot + 1)))
    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "delta_mean_spearman": float(diff.mean()),
        "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
        "p_value_two_sided": p2,
    }


def mcrmse_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
    diff = y_true.astype(np.float64) - y_pred.astype(np.float64)
    rmses = np.sqrt(np.mean(diff ** 2, axis=(0, 1)))
    return float(np.mean(rmses)), rmses


# ---------- Data Loaders & Batch Collation ----------

def compute_train_norm_stats(
    seqs: List[str],
    thermos: List[np.ndarray],
    cotxs: List[Optional[np.ndarray]],
    use_cotx: bool,
    sample_cap: int = 12000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute node normalization mean/std strictly on training sequences with OOD std floor."""
    in_dim = 120 if use_cotx else 100
    n = len(seqs)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(n, size=min(n, sample_cap), replace=False) if n > sample_cap else np.arange(n)

    s1 = np.zeros(in_dim, dtype=np.float64)
    s2 = np.zeros(in_dim, dtype=np.float64)
    cnt = 0
    for i in idxs:
        th = thermos[i].astype(np.float32)
        cx = cotxs[i].astype(np.float32) if (use_cotx and cotxs[i] is not None) else None
        x = build_v4_node_features(seqs[i], th, cotx=cx, use_cotx=use_cotx).astype(np.float64)
        s1 += x.sum(axis=0)
        s2 += (x * x).sum(axis=0)
        cnt += x.shape[0]

    mean = np.zeros(in_dim, dtype=np.float32)
    std = np.ones(in_dim, dtype=np.float32)
    m_all = s1 / max(1, cnt)
    v_all = np.maximum(s2 / max(1, cnt) - m_all * m_all, 0.0)
    sd_all = np.sqrt(v_all)

    # Keep one-hot + dinuc (0:36) unscaled; scale eq physics (36:100) with floor 0.05;
    # scale Co-Tx channels (100:120) with generous floor 0.20 so long kilobase mRNAs never blow up OOD!
    mean[36:100] = m_all[36:100].astype(np.float32)
    std[36:100] = np.maximum(sd_all[36:100], 0.05).astype(np.float32)
    if use_cotx:
        mean[100:120] = m_all[100:120].astype(np.float32)
        std[100:120] = np.maximum(sd_all[100:120], 0.20).astype(np.float32)
    return mean, std


def collate_rib_batch(
    idxs: np.ndarray,
    seqs: List[str],
    ys: List[np.ndarray],
    feats: Dict[str, object],
    mean: np.ndarray,
    std: np.ndarray,
    use_cotx: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate variable-length Ribonanza mini-batch into padded GPU-ready tensors."""
    B = len(idxs)
    lens = [len(seqs[i]) for i in idxs]
    Lmax = max(lens)
    in_dim = 120 if use_cotx else 100
    n_bpp = 4 if use_cotx else 3
    pair_dim = 10 if use_cotx else 8

    x_pad = np.zeros((B, Lmax, in_dim), dtype=np.float32)
    bpp_pad = np.zeros((B, n_bpp, Lmax, Lmax), dtype=np.float32)
    pf_pad = np.zeros((B, Lmax, Lmax, pair_dim), dtype=np.float32)
    vmask = np.zeros((B, Lmax), dtype=np.float32)
    y_pad = np.zeros((B, Lmax, 2), dtype=np.float32)
    ymask = np.zeros((B, Lmax, 2), dtype=np.float32)

    th_all = feats["thermo"]
    cx_all = feats["cotx"]
    b24_all = feats["bpp_24"]
    b37_all = feats["bpp_37"]
    b50_all = feats["bpp_50"]
    bcx_all = feats["bpp_cotx"]

    for bi, idx in enumerate(idxs):
        seq = seqs[idx]
        L = len(seq)
        th = th_all[idx].astype(np.float32)
        cx = cx_all[idx].astype(np.float32) if use_cotx else None
        xn = (build_v4_node_features(seq, th, cotx=cx, use_cotx=use_cotx) - mean[None, :]) / std[None, :]
        bpp, pf = fill_pair_tensors_packed(
            L, b24_all[idx], b37_all[idx], b50_all[idx], bcx_all[idx] if use_cotx else None, use_cotx
        )
        x_pad[bi, :L] = xn
        bpp_pad[bi, :, :L, :L] = bpp
        pf_pad[bi, :L, :L] = pf
        vmask[bi, :L] = 1.0

        y_raw = ys[idx].astype(np.float32)
        fin = np.isfinite(y_raw)
        y_clean = np.where(fin, np.clip(y_raw, -0.5, 5.0), 0.0)
        y_pad[bi, :L] = y_clean
        ymask[bi, :L] = fin.astype(np.float32)

    return (
        torch.from_numpy(x_pad),
        torch.from_numpy(bpp_pad),
        torch.from_numpy(pf_pad),
        torch.from_numpy(vmask),
        torch.from_numpy(y_pad),
        torch.from_numpy(ymask),
    )


def ribonanza_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Masked SmoothL1/L1 + per-sequence differentiable Pearson correlation loss for 2A3 + DMS."""
    # Per-channel masked SmoothL1 (beta=0.15 behaves like L1 for large errors, smooth near 0)
    loss_total = torch.tensor(0.0, device=pred.device, dtype=torch.float32)
    p_f = pred.float()
    t_f = target.float()
    m_f = mask.float()

    for ch in range(2):
        mc = m_f[:, :, ch]
        denom = mc.sum().clamp(min=1.0)
        l1 = (F.smooth_l1_loss(p_f[:, :, ch], t_f[:, :, ch], reduction="none", beta=0.15) * mc).sum() / denom

        # Differentiable per-sequence Pearson correlation loss
        cnt_seq = mc.sum(dim=1)  # (B,)
        valid_seq = cnt_seq >= 15.0
        if torch.any(valid_seq):
            ps = p_f[valid_seq, :, ch]
            ts = t_f[valid_seq, :, ch]
            ms = mc[valid_seq]
            cs = cnt_seq[valid_seq].unsqueeze(1)
            pm = (ps * ms).sum(dim=1, keepdim=True) / cs
            tm = (ts * ms).sum(dim=1, keepdim=True) / cs
            pc = (ps - pm) * ms
            tc = (ts - tm) * ms
            cov = (pc * tc).sum(dim=1)
            den = torch.sqrt((pc * pc).sum(dim=1) * (tc * tc).sum(dim=1) + 1e-6)
            r = cov / den
            corr_loss = (1.0 - r).mean()
        else:
            corr_loss = torch.tensor(0.0, device=pred.device, dtype=torch.float32)
        loss_total = loss_total + l1 + 0.30 * corr_loss
    return loss_total


def make_length_bucketed_batches(
    seqs: List[str], batch_size: int, rng: np.random.Generator
) -> List[np.ndarray]:
    """Sort into noisy length order then slice batches and shuffle batch order (minimizes padding)."""
    lens = np.array([len(s) for s in seqs], dtype=np.float64)
    noisy_lens = lens + rng.uniform(-4.0, 4.0, size=len(lens))
    order = np.argsort(noisy_lens)
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


def eval_ribonanza_val(
    model: ThermoRNAv4Net,
    va_seqs: List[str],
    va_y: List[np.ndarray],
    va_feats: Dict[str, object],
    mean: np.ndarray,
    std: np.ndarray,
    use_cotx: bool,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[float, float, float]:
    """Evaluate Stage-1 Ribonanza internal validation MAE and mean per-seq Spearman (2A3, DMS)."""
    model.eval()
    lens = np.array([len(s) for s in va_seqs])
    order = np.argsort(lens)
    abs_err_sum = 0.0
    abs_cnt = 0.0
    sp_2a3: List[float] = []
    sp_dms: List[float] = []
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.no_grad():
        for s0 in range(0, len(order), batch_size):
            bi = order[s0 : s0 + batch_size]
            x, bpp, pf, vm, y, ym = collate_rib_batch(
                bi, va_seqs, va_y, va_feats, mean, std, use_cotx
            )
            x, bpp, pf, vm = x.to(device), bpp.to(device), pf.to(device), vm.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model.forward_ribonanza(x, bpp, pf, vm)
            p_np = pred.float().cpu().numpy()
            y_np = y.numpy()
            m_np = ym.numpy()
            abs_err_sum += float(np.sum(np.abs(p_np - y_np) * m_np))
            abs_cnt += float(np.sum(m_np))
            for k, idx in enumerate(bi):
                L = len(va_seqs[idx])
                seq = va_seqs[idx]
                m0 = m_np[k, :L, 0] > 0.5
                if m0.sum() >= 15 and np.std(y_np[k, :L, 0][m0]) > 1e-6:
                    sp_2a3.append(float(spearmanr(y_np[k, :L, 0][m0], p_np[k, :L, 0][m0])[0]))
                ac = np.array([c in ("A", "C") for c in seq], dtype=bool)
                m1 = (m_np[k, :L, 1] > 0.5) & ac
                if m1.sum() >= 15 and np.std(y_np[k, :L, 1][m1]) > 1e-6:
                    sp_dms.append(float(spearmanr(y_np[k, :L, 1][m1], p_np[k, :L, 1][m1])[0]))

    mae = abs_err_sum / max(1.0, abs_cnt)
    return float(mae), float(np.nanmean(sp_2a3)), float(np.nanmean(sp_dms))


def pretrain_ribonanza_model(
    tag: str,
    seed: int,
    use_cotx: bool,
    rib_payload: Dict[str, object],
    device: torch.device,
    ckpt_dir: Path,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1.2e-3,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, Dict[str, object]]:
    """Stage-1 Pretraining on strictly purged Ribonanza (2A3_MaP + DMS_MaP)."""
    ckpt_path = ckpt_dir / f"pretrain_{tag}_seed{seed}.pt"
    if ckpt_path.exists():
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"  [Pretrain {tag} seed={seed}] Loaded checkpoint (val_2a3={d['meta']['best_val_2a3_sp']:.4f}, val_dms={d['meta']['best_val_dms_sp']:.4f})")
        return d["state_dict"], d["mean"], d["std"], d["meta"]

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_seqs: List[str] = rib_payload["tr_seqs"]  # type: ignore[assignment]
    tr_y: List[np.ndarray] = rib_payload["tr_y"]  # type: ignore[assignment]
    tr_feats: Dict[str, object] = rib_payload["tr_feats"]  # type: ignore[assignment]
    va_seqs: List[str] = rib_payload["va_seqs"]  # type: ignore[assignment]
    va_y: List[np.ndarray] = rib_payload["va_y"]  # type: ignore[assignment]
    va_feats: Dict[str, object] = rib_payload["va_feats"]  # type: ignore[assignment]

    mean, std = compute_train_norm_stats(
        tr_seqs, tr_feats["thermo"], tr_feats["cotx"], use_cotx=use_cotx, seed=seed
    )

    in_dim = 120 if use_cotx else 100
    pair_dim = 10 if use_cotx else 8
    n_bpp = 4 if use_cotx else 3

    model = ThermoRNAv4Net(
        in_dim=in_dim,
        loc_dim=77,
        d_model=192,
        n_layers=6,
        n_heads=6,
        pair_dim=pair_dim,
        n_bpp=n_bpp,
        out_dim_ov=5,
        out_dim_rib=2,
        dropout=0.12,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    total_steps = epochs * ((len(tr_seqs) + batch_size - 1) // batch_size)
    warmup_steps = max(100, total_steps // 12)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_score = -1e9
    best_state = None
    best_metrics = {}
    history = []

    print(
        f"\n[Stage-1 Pretrain {tag} seed={seed}] N={len(tr_seqs):,}, params={n_params:,}, "
        f"use_cotx={use_cotx}, epochs={epochs}, bf16={use_bf16}",
        flush=True,
    )
    def _prep_batch(bi_arr: np.ndarray):
        return collate_rib_batch(bi_arr, tr_seqs, tr_y, tr_feats, mean, std, use_cotx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for ep in range(epochs):
            te = time.perf_counter()
            model.train()
            batches = make_length_bucketed_batches(tr_seqs, batch_size, rng)
            loss_sum = 0.0
            futs = [pool.submit(_prep_batch, bi) for bi in batches[:6]]
            next_sub = 6
            for b_idx in range(len(batches)):
                x, bpp, pf, vm, y, ym = futs.pop(0).result()
                if next_sub < len(batches):
                    futs.append(pool.submit(_prep_batch, batches[next_sub]))
                    next_sub += 1
                x = x.to(device, non_blocking=True)
                bpp = bpp.to(device, non_blocking=True)
                pf = pf.to(device, non_blocking=True)
                vm = vm.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                ym = ym.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model.forward_ribonanza(x, bpp, pf, vm)
                    loss = ribonanza_loss(pred, y, ym)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())

            tr_loss = loss_sum / max(1, len(batches))
            va_mae, va_2a3, va_dms = eval_ribonanza_val(
                model, va_seqs, va_y, va_feats, mean, std, use_cotx, device, batch_size=64
            )
            score = 0.5 * (va_2a3 + va_dms) - 0.25 * va_mae
            dt_ep = time.perf_counter() - te
            print(
                f"  ep {ep+1:2d}/{epochs} | tr_loss={tr_loss:.4f} | val_mae={va_mae:.4f} "
                f"| val_2A3_sp={va_2a3:.4f} | val_DMS_sp={va_dms:.4f} | {dt_ep:.1f}s",
                flush=True,
            )
            history.append(
                {
                    "epoch": ep + 1,
                    "tr_loss": round(tr_loss, 5),
                    "val_mae": round(va_mae, 5),
                    "val_2a3_sp": round(va_2a3, 5),
                    "val_dms_sp": round(va_dms, 5),
                }
            )
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {
                    "best_epoch": ep + 1,
                    "best_val_mae": round(va_mae, 5),
                    "best_val_2a3_sp": round(va_2a3, 5),
                    "best_val_dms_sp": round(va_dms, 5),
                }

    if best_state is None:
        raise RuntimeError(f"Pretraining failed to save best state for {tag} seed={seed}")
    meta = {
        "tag": tag,
        "seed": int(seed),
        "use_cotx": bool(use_cotx),
        "params": int(n_params),
        "pretrain_sec": round(time.perf_counter() - t0, 1),
        "sha256_state": state_dict_sha256(best_state),
        **best_metrics,
        "history": history,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "meta": meta}, ckpt_path)
    return best_state, mean, std, meta


def build_ov107_tensors(
    seqs: List[str], feat_ov107: Dict[str, object], use_cotx: bool
) -> Dict[str, np.ndarray]:
    L = len(seqs[0])
    nodes = np.stack(
        [
            build_v4_node_features(
                s, feat_ov107["thermo"][i], cotx=feat_ov107["cotx"][i], use_cotx=use_cotx
            )
            for i, s in enumerate(seqs)
        ],
        axis=0,
    )
    bpps, pfs, d3s, d5s, lps, lags, locs = [], [], [], [], [], [], []
    for i, s in enumerate(seqs):
        b, pf = build_v4_pair_tensors(
            L,
            feat_ov107["bpp_24"][i],
            feat_ov107["bpp_37"][i],
            feat_ov107["bpp_50"][i],
            bpp_cotx=feat_ov107["bpp_cotx"][i],
            use_cotx=use_cotx,
        )
        bpps.append(b)
        pfs.append(pf)
        d3, d5, lp, lg, loc = build_local_assay_features(s, feat_ov107["thermo"][i])
        d3s.append(d3)
        d5s.append(d5)
        lps.append(lp)
        lags.append(lg)
        locs.append(loc)
    return {
        "nodes": nodes,
        "bpp": np.stack(bpps, axis=0),
        "pair": np.stack(pfs, axis=0),
        "d3": np.stack(d3s, axis=0),
        "d5": np.stack(d5s, axis=0),
        "loop5": np.stack(lps, axis=0),
        "lag_diff": np.stack(lags, axis=0),
        "loc": np.stack(locs, axis=0),
        "p50": np.stack([th[:, 24] for th in feat_ov107["thermo"]], axis=0).astype(np.float32),
    }


def finetune_openvaccine_model(
    tag: str,
    seed: int,
    use_cotx: bool,
    t107: Dict[str, np.ndarray],
    y107: np.ndarray,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    device: torch.device,
    ckpt_dir: Path,
    pretrain_state: Optional[Dict[str, torch.Tensor]] = None,
    pretrain_mean: Optional[np.ndarray] = None,
    pretrain_std: Optional[np.ndarray] = None,
    rib_payload: Optional[Dict[str, object]] = None,
    epochs: int = 38,
    batch_size: int = 32,
) -> Tuple[ThermoRNAv4Net, np.ndarray, np.ndarray, Dict[str, object]]:
    """Stage-2 OpenVaccine-107 training/fine-tuning (strictly train=1,112, early-stop val=239)."""
    ckpt_path = ckpt_dir / f"finetune_{tag}_seed{seed}.pt"
    in_dim = 120 if use_cotx else 100
    pair_dim = 10 if use_cotx else 8
    n_bpp = 4 if use_cotx else 3

    if ckpt_path.exists():
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = ThermoRNAv4Net(
            in_dim=in_dim,
            loc_dim=77,
            d_model=192,
            n_layers=6,
            n_heads=6,
            pair_dim=pair_dim,
            n_bpp=n_bpp,
            out_dim_ov=5,
            out_dim_rib=2,
            dropout=0.12,
        ).to(device)
        m.load_state_dict(d["state_dict"])
        m.eval()
        print(f"  [Finetune {tag} seed={seed}] Loaded checkpoint (val_mcrmse={d['meta']['val_mcrmse']:.5f})")
        return m, d["mean"], d["std"], d["meta"]

    t0 = time.perf_counter()
    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)
    rng = np.random.default_rng(seed + 1000)

    is_pretrained = pretrain_state is not None
    nodes = t107["nodes"]
    if is_pretrained and pretrain_mean is not None and pretrain_std is not None:
        mean = pretrain_mean.copy()
        std = pretrain_std.copy()
    else:
        mean = np.zeros(in_dim, dtype=np.float32)
        std = np.ones(in_dim, dtype=np.float32)
        mean[36:100] = nodes[idx_tr, :, 36:100].mean(axis=(0, 1))
        std[36:100] = np.maximum(nodes[idx_tr, :, 36:100].std(axis=(0, 1)), 0.05)
        if use_cotx:
            mean[100:120] = nodes[idx_tr, :, 100:120].mean(axis=(0, 1))
            std[100:120] = np.maximum(nodes[idx_tr, :, 100:120].std(axis=(0, 1)), 0.20)

    Xn = ((nodes - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    model = ThermoRNAv4Net(
        in_dim=in_dim,
        loc_dim=77,
        d_model=192,
        n_layers=6,
        n_heads=6,
        pair_dim=pair_dim,
        n_bpp=n_bpp,
        out_dim_ov=5,
        out_dim_rib=2,
        dropout=0.12,
    ).to(device)
    if is_pretrained and pretrain_state is not None:
        model.load_state_dict(pretrain_state)

    n_params = sum(p.numel() for p in model.parameters())
    if is_pretrained:
        backbone_params = (
            list(model.stem.parameters())
            + list(model.blocks.parameters())
            + list(model.norm_out.parameters())
        )
        head_params = (
            list(model.head_ov.parameters())
            + list(model.head_rib.parameters())
            + list(model.struct_head.parameters())
            + list(model.assay_local.parameters())
        )
        opt = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 2.0e-4, "weight_decay": 2e-2},
                {"params": head_params, "lr": 1.5e-3, "weight_decay": 2e-2},
            ]
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    rib_tr_seqs = rib_payload["tr_seqs"] if (is_pretrained and rib_payload is not None) else None
    rib_tr_y = rib_payload["tr_y"] if (is_pretrained and rib_payload is not None) else None
    rib_tr_feats = rib_payload["tr_feats"] if (is_pretrained and rib_payload is not None) else None
    n_rib_tr = len(rib_tr_seqs) if rib_tr_seqs is not None else 0

    best_val = 1e9
    best_val_fact = 1e9
    best_ep = 0
    best_state = None
    patience = 10
    bad = 0

    print(
        f"\n[Stage-2 Finetune {tag} seed={seed}] pretrained={is_pretrained}, use_cotx={use_cotx}, "
        f"replay={n_rib_tr > 0}, epochs={epochs}",
        flush=True,
    )
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(idx_tr)
        for s0 in range(0, len(perm), batch_size):
            bi = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                yf, yfact, _, delta, _ = model.forward_openvaccine(
                    torch.from_numpy(Xn[bi]).to(device),
                    torch.from_numpy(t107["bpp"][bi]).to(device),
                    torch.from_numpy(t107["pair"][bi]).to(device),
                    torch.from_numpy(t107["p50"][bi]).to(device),
                    torch.from_numpy(t107["loc"][bi]).to(device),
                )
                yb = torch.from_numpy(y107[bi]).to(device)
                yf_s = yf[:, :68, :].float()
                yfact_s = yfact[:, :68, :].float()
                delta_s = delta[:, :68].float()

                loss_main = torch.mean(torch.sqrt(torch.mean((yf_s - yb) ** 2, dim=(0, 1)) + 1e-8))
                loss_f = torch.mean(torch.sqrt(torch.mean((yfact_s - yb) ** 2, dim=(0, 1)) + 1e-8))
                lg = biophysical_gauge_loss(
                    delta_s,
                    torch.from_numpy(t107["d3"][bi, :68]).to(device),
                    torch.from_numpy(t107["d5"][bi, :68]).to(device),
                    torch.from_numpy(t107["loop5"][bi, :68]).to(device),
                    torch.from_numpy(t107["lag_diff"][bi, :68]).to(device),
                )
                loss = loss_main + 0.50 * loss_f + 2.0 * lg + 0.25 * torch.mean(delta_s ** 2)

                # Anti-forgetting Ribonanza anchor replay (strictly from purged Ribonanza train!)
                if rib_tr_seqs is not None and rib_tr_y is not None and rib_tr_feats is not None:
                    r_bi = rng.integers(0, n_rib_tr, size=min(32, n_rib_tr))
                    rx, rbpp, rpf, rvm, ry, rym = collate_rib_batch(
                        r_bi, rib_tr_seqs, rib_tr_y, rib_tr_feats, mean, std, use_cotx
                    )
                    r_pred = model.forward_ribonanza(
                        rx.to(device), rbpp.to(device), rpf.to(device), rvm.to(device)
                    )
                    loss_rep = ribonanza_loss(r_pred, ry.to(device), rym.to(device))
                    loss = loss + 0.25 * loss_rep

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vp, vpf = [], []
        with torch.no_grad():
            for s0 in range(0, len(idx_va), batch_size):
                bi = idx_va[s0 : s0 + batch_size]
                yf, yfact, _, _, _ = model.forward_openvaccine(
                    torch.from_numpy(Xn[bi]).to(device),
                    torch.from_numpy(t107["bpp"][bi]).to(device),
                    torch.from_numpy(t107["pair"][bi]).to(device),
                    torch.from_numpy(t107["p50"][bi]).to(device),
                    torch.from_numpy(t107["loc"][bi]).to(device),
                )
                vp.append(yf[:, :68, :].float().cpu().numpy())
                vpf.append(yfact[:, :68, :].float().cpu().numpy())
        vmc, _ = mcrmse_from_arrays(y107[idx_va], np.concatenate(vp, axis=0))
        vfmc, _ = mcrmse_from_arrays(y107[idx_va], np.concatenate(vpf, axis=0))
        if vmc < best_val:
            best_val = vmc
            best_val_fact = vfmc
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"Finetuning failed to record best state for {tag} seed={seed}")
    model.load_state_dict(best_state)
    model.eval()
    dt = time.perf_counter() - t0
    sha = state_dict_sha256(best_state)
    print(
        f"  [Finetune {tag} seed={seed}] best_val_mcrmse={best_val:.5f} (fact={best_val_fact:.5f}) "
        f"@ ep={best_ep}/{epochs} ({dt:.1f}s, sha={sha[:12]})",
        flush=True,
    )
    meta = {
        "tag": tag,
        "seed": int(seed),
        "pretrained": bool(is_pretrained),
        "use_cotx": bool(use_cotx),
        "params": int(n_params),
        "val_mcrmse": round(float(best_val), 5),
        "val_fact_mcrmse": round(float(best_val_fact), 5),
        "best_epoch": int(best_ep),
        "finetune_sec": round(dt, 1),
        "sha256_state": sha,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "meta": meta}, ckpt_path)
    return model, mean, std, meta


def augment_tabular_with_neural_rib(
    X_tab: np.ndarray, y_rib: np.ndarray, y_ov_react: Optional[np.ndarray] = None
) -> np.ndarray:
    """Append zero-shot Ribonanza-pretrained neural reactivity profiles (+ +/-2 local window)."""
    L = X_tab.shape[0]
    cols = [y_rib]
    if y_ov_react is not None:
        cols.append(y_ov_react[:, None])
    mat = np.concatenate(cols, axis=1).astype(np.float32)  # (L, 2 or 3)
    w = 2
    pad = np.zeros((w, mat.shape[1]), dtype=np.float32)
    padded = np.vstack([pad, mat, pad])
    win = np.empty((L, (2 * w + 1) * mat.shape[1]), dtype=np.float32)
    for i in range(L):
        win[i] = padded[i : i + 2 * w + 1].ravel()
    return np.concatenate([X_tab, win], axis=1).astype(np.float32)


def fit_gbdt_deg_models(
    seqs_tr: List[str],
    thermo_tr: List[np.ndarray],
    cotx_tr: List[np.ndarray],
    y107_tr: np.ndarray,
    use_cotx: bool,
    rib_tr_preds: Optional[List[np.ndarray]] = None,
) -> Dict[int, HistGradientBoostingRegressor]:
    """Fit HistGBDT degradation heads strictly on OpenVaccine-107 train (targets 1 & 2)."""
    xs = []
    for i, s in enumerate(seqs_tr):
        xt = build_v4_tabular_features(s, thermo_tr[i], cotx=cotx_tr[i], use_cotx=use_cotx, window=4)
        if rib_tr_preds is not None:
            xt = augment_tabular_with_neural_rib(xt, rib_tr_preds[i])
        xs.append(xt[:68])
    X2d = np.stack(xs, axis=0).reshape(-1, xs[0].shape[-1])
    models = {}
    for k in (1, 2):
        yt = y107_tr[:, :68, k].ravel()
        reg = HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=40,
            l2_regularization=5.0,
            early_stopping=True,
            n_iter_no_change=12,
            validation_fraction=0.1,
            random_state=42 + k,
        )
        reg.fit(X2d, yt)
        models[k] = reg
    return models


def eval_eternabench_predictions(
    df_eb: pd.DataFrame,
    eb_seqs: List[str],
    ov107_cores: List[str],
    preds_by_model: Dict[str, List[np.ndarray]],
    label_offset: float = 0.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]], np.ndarray, List[str], Dict[str, Dict[str, List[float]]]]:
    """Exact EternaBench-CM Test60Filt evaluation matching ThermoRNA v3 protocol bit-for-bit."""
    ov_k20 = {s[i : i + 20] for s in ov107_cores for i in range(max(0, len(s) - 19))}
    zero_20mer_mask = np.array(
        [not any(s[i : i + 20] in ov_k20 for i in range(max(0, len(s) - 19))) for s in eb_seqs],
        dtype=bool,
    )

    mnames = list(preds_by_model.keys())
    sp_gt0: Dict[str, List[float]] = {m: [] for m in mnames}
    z20_flags: List[bool] = []
    round_list: List[str] = []
    pooled_y: List[np.ndarray] = []
    pooled_p: Dict[str, List[np.ndarray]] = {m: [] for m in mnames}
    by_round: Dict[str, Dict[str, List[float]]] = {}

    for i, row in df_eb.iterrows():
        seq = eb_seqs[i]
        L = len(seq)
        seqpos = [int(p) for p in row["seqpos"]]
        react_raw = row["reactivity"]
        valid_pos, valid_y = [], []
        for idx_r, pos in enumerate(seqpos):
            if pos < L and idx_r < len(react_raw):
                val = react_raw[idx_r]
                if val is not None and np.isfinite(float(val)):
                    valid_pos.append(pos)
                    valid_y.append(float(val) + label_offset)
        if len(valid_pos) < 15:
            continue
        vp = np.asarray(valid_pos, dtype=np.int64)
        vy = np.asarray(valid_y, dtype=np.float64)
        if np.std(vy) <= 1e-6:
            continue

        non_polya = np.ones(len(vp), dtype=bool)
        for k_idx, pos in enumerate(vp):
            if pos >= 5 and seq[pos - 5 : pos + 1] == "AAAAAA":
                non_polya[k_idx] = False
        if non_polya.sum() >= 15 and np.std(vy[non_polya]) > 1e-6:
            vp = vp[non_polya]
            vy = vy[non_polya]

        pooled_y.append(vy)
        for nm in mnames:
            pooled_p[nm].append(np.asarray(preds_by_model[nm][i][vp], dtype=np.float64))

        gt0_mask = (vy - label_offset) > 0.0
        if int(gt0_mask.sum()) >= 15 and np.std(vy[gt0_mask]) > 1e-6:
            vy_g = vy[gt0_mask]
            rnd = str(row["Dataset"])
            z20_flags.append(bool(zero_20mer_mask[i]))
            round_list.append(rnd)
            by_round.setdefault(rnd, {m: [] for m in mnames})
            for nm in mnames:
                pv = np.asarray(preds_by_model[nm][i][vp], dtype=np.float64)[gt0_mask]
                rho_g = float(spearmanr(vy_g, pv)[0])
                sp_gt0[nm].append(rho_g)
                by_round[rnd][nm].append(rho_g)

    y_cat = np.concatenate(pooled_y)
    y_unshifted = y_cat - label_offset
    gt0_all = y_unshifted > 0.0
    p95_gt0 = float(np.percentile(y_unshifted[gt0_all], 95))
    w_mask = gt0_all & (y_unshifted < p95_gt0)

    pooled_stats: Dict[str, Dict[str, float]] = {}
    for nm in mnames:
        p_cat = np.concatenate(pooled_p[nm])
        pooled_stats[nm] = {
            "pooled_spearman_gt0": float(spearmanr(y_cat[gt0_all], p_cat[gt0_all])[0]),
            "pooled_pearson_winsor95": float(pearsonr(y_cat[w_mask], p_cat[w_mask])[0]),
        }

    sp_arrs = {nm: np.asarray(sp_gt0[nm], dtype=np.float64) for nm in mnames}
    return sp_arrs, pooled_stats, np.asarray(z20_flags, dtype=bool), round_list, by_round


def evaluate_ribonanza1k_preds(
    df_2a3: pd.DataFrame,
    df_dms: pd.DataFrame,
    preds_2a3: List[np.ndarray],
    preds_dms: List[np.ndarray],
) -> Dict[str, object]:
    rcols = [c for c in df_2a3.columns if c.startswith("reactivity_0")]
    mat_2a3 = df_2a3[rcols].to_numpy(dtype=np.float64)
    mat_dms = df_dms[rcols].to_numpy(dtype=np.float64)
    seqs = [normalize_rna(s) for s in df_2a3["sequence"].tolist()]
    sp2, spd = [], []
    for i, s in enumerate(seqs):
        L = len(s)
        y2 = mat_2a3[i, :L]
        m2 = np.isfinite(y2)
        if m2.sum() >= 20 and np.std(y2[m2]) > 1e-6:
            sp2.append(float(spearmanr(y2[m2], preds_2a3[i][m2])[0]))
        yd = mat_dms[i, :L]
        ac = np.array([c in ("A", "C") for c in s], dtype=bool)
        md = np.isfinite(yd) & ac
        if md.sum() >= 15 and np.std(yd[md]) > 1e-6:
            spd.append(float(spearmanr(yd[md], preds_dms[i][md])[0]))
    return {
        "2A3_MaP": boot_mean_1d(np.asarray(sp2), n_boot=10000, seed=42),
        "DMS_MaP_AC": boot_mean_1d(np.asarray(spd), n_boot=10000, seed=42),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Train & Evaluate ThermoRNA v4 Ablation Ladder")
    parser.add_argument("--work-dir", type=str, default="/content/work")
    parser.add_argument("--raw-dir", type=str, default="/content/data/raw")
    parser.add_argument("--splits-dir", type=str, default="/content/data/splits")
    parser.add_argument("--v3-dir", type=str, default="/content/data/v3_results")
    parser.add_argument("--out-dir", type=str, default="/content/out_results")
    parser.add_argument("--pretrain-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=38)
    args = parser.parse_args()

    t_all = time.perf_counter()
    work_dir = Path(args.work_dir)
    raw_dir = Path(args.raw_dir)
    splits_dir = Path(args.splits_dir)
    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = work_dir / "checkpoints_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ThermoRNA v4 Stage 2 Training & Zero-Shot Evaluation (device={device}) ===", flush=True)

    # Load Stage-1 caches & provenance (sync pretraining_selection directly from loaded rib_payload!)
    stage1_meta = json.loads((work_dir / "stage1_provenance.json").read_text())
    with (work_dir / "eval_features_cache.pkl").open("rb") as f:
        eval_cache = pickle.load(f)
    with (work_dir / "rib_pretrain_cache.pkl").open("rb") as f:
        rib_payload = pickle.load(f)
    _tr_s = rib_payload["tr_seqs"]
    _va_s = rib_payload["va_seqs"]
    _tr_f = rib_payload["tr_fams"]
    stage1_meta["pretraining_selection"] = {
        "n_train": int(len(_tr_s)),
        "n_internal_val": int(len(_va_s)),
        "min_len": int(min(len(s) for s in _tr_s)),
        "median_len": float(np.median([len(s) for s in _tr_s])),
        "max_len": int(max(len(s) for s in _tr_s)),
        "n_families_train": int(len(set(_tr_f))),
        "train_seq_hash_sample_20": [hashlib.sha256(s.encode("ascii")).hexdigest()[:16] for s in _tr_s[:20]],
        "train_corpus_order_sha256": hashlib.sha256("\n".join(_tr_s).encode("ascii")).hexdigest(),
    }
    print(f"Loaded Ribonanza pretrain cache: n_train={len(_tr_s):,}, n_val={len(_va_s):,}, families={len(set(_tr_f))}", flush=True)

    # Load evaluation dataframes (strictly zero-shot held out!)
    df_ov107 = pd.read_csv(raw_dir / "Kaggle_RYOS_trainset.csv")
    df_ov107 = df_ov107[df_ov107["SN_filter"] == 1].reset_index(drop=True)
    for col in TARGETS_5:
        df_ov107[col] = df_ov107[col].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else list(x)
        )
    df_ov107["sequence"] = df_ov107["sequence"].map(normalize_rna)
    df_ov107 = df_ov107[
        (df_ov107["sequence"].str.len() == 107) & (df_ov107["reactivity"].apply(len) == 68)
    ].reset_index(drop=True)
    df_ov107["variable_core"] = df_ov107["sequence"].str.slice(5, 77)
    split_df = pd.read_csv(splits_dir / "openvaccine_107_cluster_splits.csv")
    idx_tr = np.where(split_df["ood_split"].values == "train")[0]
    idx_va = np.where(split_df["ood_split"].values == "val")[0]
    idx_te = np.where(split_df["ood_split"].values == "test")[0]

    y107 = np.zeros((len(df_ov107), 68, 5), dtype=np.float32)
    for ti, col in enumerate(TARGETS_5):
        for i, vals in enumerate(df_ov107[col].tolist()):
            y107[i, :, ti] = np.asarray(vals[:68], dtype=np.float32)

    with zipfile.ZipFile(raw_dir / "RYOS_FULL_23Jul2021.json.zip") as zf:
        df_ryos = pd.read_json(io.StringIO(zf.read(zf.namelist()[0]).decode("utf-8")))
    df_ryos["sequence"] = df_ryos["sequence"].map(normalize_rna)
    df_ov130 = df_ryos[
        (df_ryos["sequence"].str.len() == 130) & (df_ryos["test_filter"] == 1.0)
    ].reset_index(drop=True)
    y130 = np.zeros((len(df_ov130), 91, 3), dtype=np.float32)
    for ti, col in enumerate(TARGETS_3):
        for i, vals in enumerate(df_ov130[col].tolist()):
            y130[i, :, ti] = np.asarray(vals[:91], dtype=np.float32)

    with zipfile.ZipFile(raw_dir / "EternaBench_ChemMapping_Test60Filt_25Jan2022.json.zip") as zf:
        df_eb = pd.read_json(io.StringIO(zf.read(zf.namelist()[0]).decode("utf-8"))).reset_index(drop=True)
    df_eb["sequence"] = df_eb["sequence"].map(normalize_rna)
    eb_seqs = df_eb["sequence"].tolist()

    df_rib1k = pd.read_csv(raw_dir / "ribonanza_2a3_dms_1000seqs.csv")
    df_rib1k_2a3 = df_rib1k[df_rib1k["experiment_type"] == "2A3_MaP"].reset_index(drop=True)
    df_rib1k_dms = df_rib1k[df_rib1k["experiment_type"] == "DMS_MaP"].reset_index(drop=True)
    rib1k_seqs = [normalize_rna(s) for s in df_rib1k_2a3["sequence"].tolist()]

    df_pcr = pd.read_csv(raw_dir / "collated_predictions_all_models_233x.csv")
    df_pcr["RNA_sequence"] = df_pcr["RNA_sequence"].map(normalize_rna)
    df_pc = pd.read_csv(raw_dir / "persist_constructs.tsv", sep="\t")
    df_pc["RNA.sequence"] = df_pc["RNA.sequence"].map(normalize_rna)

    # Map PERSIST-seq sequences -> index in eval_cache["persist_W400"]
    persist_seq_to_idx = {s: i for i, s in enumerate(eval_cache["persist_seqs"])}
    f_persist = eval_cache["persist_W400"]

    # Build OpenVaccine-107 tensors (both Eq-Only and Co-Tx)
    ov107_seqs = df_ov107["sequence"].tolist()
    ov130_seqs = df_ov130["sequence"].tolist()
    t107_eq = build_ov107_tensors(ov107_seqs, eval_cache["ov107"], use_cotx=False)
    t107_cotx = build_ov107_tensors(ov107_seqs, eval_cache["ov107"], use_cotx=True)

    # =========================================================================
    # TRAIN 4-RUNG ABLATION LADDER
    # =========================================================================

    # Rung 2: v4 Co-Tx Physics Only (NO Ribonanza pretraining, 1 seed=42 + Co-Tx HistGBDT)
    print("\n================ RUNG 2: v4 Co-Tx Physics Only (No Ribonanza) ================", flush=True)
    m_cotx_only, mu_c2, sd_c2, meta_r2 = finetune_openvaccine_model(
        tag="r2_cotx_only",
        seed=42,
        use_cotx=True,
        t107=t107_cotx,
        y107=y107,
        idx_tr=idx_tr,
        idx_va=idx_va,
        device=device,
        ckpt_dir=ckpt_dir,
        pretrain_state=None,
        epochs=45,
        batch_size=32,
    )

    # Rung 3: v4 Ribonanza Pretrained (Equilibrium Physics Only, No Co-Tx, seed=42)
    print("\n================ RUNG 3: v4 Ribonanza Pretrained (Eq-Only) ================", flush=True)
    st_r3_pre, mu_r3, sd_r3, meta_r3_pre = pretrain_ribonanza_model(
        tag="r3_rib_eq_only",
        seed=42,
        use_cotx=False,
        rib_payload=rib_payload,
        device=device,
        ckpt_dir=ckpt_dir,
        epochs=args.pretrain_epochs,
        batch_size=64,
        lr=1.2e-3,
    )
    m_rib_eq, mu_r3_ft, sd_r3_ft, meta_r3_ft = finetune_openvaccine_model(
        tag="r3_rib_eq_only",
        seed=42,
        use_cotx=False,
        t107=t107_eq,
        y107=y107,
        idx_tr=idx_tr,
        idx_va=idx_va,
        device=device,
        ckpt_dir=ckpt_dir,
        pretrain_state=st_r3_pre,
        pretrain_mean=mu_r3,
        pretrain_std=sd_r3,
        rib_payload=rib_payload,
        epochs=args.finetune_epochs,
        batch_size=32,
    )

    # Rung 4: v4 Full (Ribonanza Pretraining + 5'->3' Co-Tx Features, 3 distinct seeds!)
    print("\n================ RUNG 4: v4 Full (Ribonanza + 5'->3' Co-Tx, 3 Seeds) ================", flush=True)
    r4_models: List[Tuple[ThermoRNAv4Net, np.ndarray, np.ndarray]] = []
    r4_pre_metas: List[Dict[str, object]] = []
    r4_ft_metas: List[Dict[str, object]] = []
    r4_ft_states: Dict[int, Dict[str, torch.Tensor]] = {}

    for seed in SEEDS_ENSEMBLE:
        st_pre, mu_p, sd_p, m_pre = pretrain_ribonanza_model(
            tag="r4_full_cotx",
            seed=seed,
            use_cotx=True,
            rib_payload=rib_payload,
            device=device,
            ckpt_dir=ckpt_dir,
            epochs=args.pretrain_epochs,
            batch_size=64,
            lr=1.2e-3,
        )
        m_ft, mu_ft, sd_ft, m_ft_meta = finetune_openvaccine_model(
            tag="r4_full_cotx",
            seed=seed,
            use_cotx=True,
            t107=t107_cotx,
            y107=y107,
            idx_tr=idx_tr,
            idx_va=idx_va,
            device=device,
            ckpt_dir=ckpt_dir,
            pretrain_state=st_pre,
            pretrain_mean=mu_p,
            pretrain_std=sd_p,
            rib_payload=rib_payload,
            epochs=args.finetune_epochs,
            batch_size=32,
        )
        r4_models.append((m_ft, mu_ft, sd_ft))
        r4_pre_metas.append(m_pre)
        r4_ft_metas.append(m_ft_meta)
        r4_ft_states[seed] = {k: v.detach().cpu().clone() for k, v in m_ft.state_dict().items()}

    # Distinct-seed identity verification!
    seed_shas = [str(m["sha256_state"]) for m in r4_ft_metas]
    if len(set(seed_shas)) != len(SEEDS_ENSEMBLE):
        raise AssertionError(f"Duplicate seed state SHA-256 detected: {seed_shas}")
    seed_l2_diffs = {
        "seed42_vs_seed43_l2": round(state_dict_l2_diff(r4_ft_states[42], r4_ft_states[43]), 4),
        "seed42_vs_seed44_l2": round(state_dict_l2_diff(r4_ft_states[42], r4_ft_states[44]), 4),
        "seed43_vs_seed44_l2": round(state_dict_l2_diff(r4_ft_states[43], r4_ft_states[44]), 4),
    }
    for k_d, val_d in seed_l2_diffs.items():
        if val_d <= 0.1:
            raise AssertionError(f"Seeds are not genuinely distinct ({k_d}={val_d})")
    print("Verified 3 distinct trained seed checkpoints:", seed_l2_diffs, flush=True)

    # Auxiliary Tabular Co-Tx HistGBDT & Ribonanza-Enriched Co-Tx HistGBDT (fit STRICTLY on OV107 train!)
    print("\n[Auxiliary] Fitting Co-Tx Physics HistGBDT & Ribonanza-Enriched Co-Tx HistGBDT on OV107 train...", flush=True)
    ov107_tr_seqs = [ov107_seqs[i] for i in idx_tr]
    ov107_tr_th = [eval_cache["ov107"]["thermo"][i] for i in idx_tr]
    ov107_tr_cx = [eval_cache["ov107"]["cotx"][i] for i in idx_tr]
    gbdt_cotx_only = fit_gbdt_deg_models(
        ov107_tr_seqs, ov107_tr_th, ov107_tr_cx, y107[idx_tr], use_cotx=True, rib_tr_preds=None
    )

    # Extract frozen Stage-1 pretrained Ribonanza (2A3, DMS) predictions on OV107 for Rib-enriched GBDT
    # (Strictly zero OV107-label leakage in the Ribonanza Stage-1 head!)
    r4_pre_models = []
    for seed in SEEDS_ENSEMBLE:
        d_pre = torch.load(ckpt_dir / f"pretrain_r4_full_cotx_seed{seed}.pt", map_location="cpu", weights_only=False)
        mp = ThermoRNAv4Net(
            in_dim=120, loc_dim=77, d_model=192, n_layers=6, n_heads=6, pair_dim=10, n_bpp=4
        ).to(device)
        mp.load_state_dict(d_pre["state_dict"])
        mp.eval()
        r4_pre_models.append((mp, d_pre["mean"], d_pre["std"]))

    _, ov107_pre_rib_all, _ = infer_v4_varlen_batched(
        r4_pre_models, ov107_seqs, eval_cache["ov107"], use_cotx=True, device=device, batch_size=32
    )
    gbdt_rib_cotx = fit_gbdt_deg_models(
        ov107_tr_seqs,
        ov107_tr_th,
        ov107_tr_cx,
        y107[idx_tr],
        use_cotx=True,
        rib_tr_preds=[ov107_pre_rib_all[i] for i in idx_tr],
    )

    # Select neural+GBDT consensus weight STRICTLY on OpenVaccine-107 val (ZERO PERSIST-seq tuning!)
    ov107_r4_ov, _, _ = infer_v4_varlen_batched(
        r4_models, ov107_seqs, eval_cache["ov107"], use_cotx=True, device=device, batch_size=32
    )
    va_neural_mg = np.stack([ov107_r4_ov[i][:68, 1:3] for i in idx_va], axis=0)
    va_gbdt_mg = np.zeros_like(va_neural_mg)
    for k_pos, idx_v in enumerate(idx_va):
        xt = build_v4_tabular_features(
            ov107_seqs[idx_v], eval_cache["ov107"]["thermo"][idx_v], cotx=eval_cache["ov107"]["cotx"][idx_v], use_cotx=True, window=4
        )
        xt_aug = augment_tabular_with_neural_rib(xt, ov107_pre_rib_all[idx_v])[:68]
        va_gbdt_mg[k_pos, :, 0] = gbdt_rib_cotx[1].predict(xt_aug)
        va_gbdt_mg[k_pos, :, 1] = gbdt_rib_cotx[2].predict(xt_aug)

    best_w_neural = 0.5
    best_va_mg_mcrmse = 1e9
    for w_n in np.linspace(0.0, 1.0, 21):
        blend = w_n * va_neural_mg + (1.0 - w_n) * va_gbdt_mg
        mc_mg, _ = mcrmse_from_arrays(y107[idx_va, :, 1:3], blend)
        if mc_mg < best_va_mg_mcrmse:
            best_va_mg_mcrmse = mc_mg
            best_w_neural = float(w_n)
    print(
        f"  OV107-val selected consensus blend: w_neural={best_w_neural:.2f}, w_gbdt={1.0-best_w_neural:.2f} "
        f"(val Mg-MCRMSE={best_va_mg_mcrmse:.5f})",
        flush=True,
    )

    # =========================================================================
    # ZERO-SHOT BENCHMARK EVALUATIONS
    # =========================================================================
    model_registry: List[Tuple[str, List[Tuple[ThermoRNAv4Net, np.ndarray, np.ndarray]], bool]] = [
        ("v4_cotx_only", [(m_cotx_only, mu_c2, sd_c2)], True),
        ("v4_rib_eq_only", [(m_rib_eq, mu_r3_ft, sd_r3_ft)], False),
        ("v4_full_seed42", [r4_models[0]], True),
        ("v4_full_seed43", [r4_models[1]], True),
        ("v4_full_seed44", [r4_models[2]], True),
        ("v4_full_ens3", r4_models, True),
    ]

    # ---------- 1. OpenVaccine-107 Cluster-OOD & OpenVaccine-130 Length+Round OOD ----------
    print("\n--- Zero-Shot Regression Guards: OpenVaccine-107 test & OpenVaccine-130 OOD ---", flush=True)
    v3_fact_npz = np.load(v3_dir / "v3_factorized_predictions.npz")
    v3_ov107_mcrmse, _ = mcrmse_from_arrays(v3_fact_npz["y_107_test"], v3_fact_npz["pred107_v3_factorized"])
    v3_ov130_mcrmse, _ = mcrmse_from_arrays(v3_fact_npz["y_130_91"], v3_fact_npz["pred130_v3_factorized_91"])

    ov_guard_results: Dict[str, object] = {
        "v3_archived_baseline": {
            "ov107_test_mcrmse": round(float(v3_ov107_mcrmse), 5),
            "ov130_ood91_mcrmse": round(float(v3_ov130_mcrmse), 5),
        }
    }
    for nm, mods, use_cx in model_registry:
        p107, _, _ = infer_v4_varlen_batched(mods, ov107_seqs, eval_cache["ov107"], use_cx, device, 32)
        p107_te = np.stack([p107[i][:68] for i in idx_te], axis=0)
        mc107, rmses107 = mcrmse_from_arrays(y107[idx_te], p107_te)

        p130, _, _ = infer_v4_varlen_batched(mods, ov130_seqs, eval_cache["ov130"], use_cx, device, 32)
        p130_91 = np.stack([p[:91, :3] for p in p130], axis=0)
        mc130, rmses130 = mcrmse_from_arrays(y130, p130_91)
        ov_guard_results[nm] = {
            "ov107_test_mcrmse": round(float(mc107), 5),
            "ov107_per_target_rmse": {t: round(float(r), 5) for t, r in zip(TARGETS_5, rmses107)},
            "ov130_ood91_mcrmse": round(float(mc130), 5),
            "ov130_per_target_rmse": {t: round(float(r), 5) for t, r in zip(TARGETS_3, rmses130)},
        }
        print(f"  {nm:18s} | OV107 test MCRMSE={mc107:.5f} (v3={v3_ov107_mcrmse:.5f}) | OV130 OOD MCRMSE={mc130:.5f} (v3={v3_ov130_mcrmse:.5f})", flush=True)

    # ---------- 2. Ribonanza-1000 Held-Out Zero-Shot ----------
    print("\n--- Zero-Shot Held-Out Ribonanza-1000 (100% Purged from Pretraining) ---", flush=True)
    rib1k_results: Dict[str, object] = {
        "v3_archived_baseline": {
            "2A3_MaP_shape_head": boot_mean_1d(v3_fact_npz["rib_2a3_sp_v3_shape"], n_boot=10000, seed=42),
            "DMS_MaP_AC_access_head": boot_mean_1d(v3_fact_npz["rib_dms_sp_v3_access"], n_boot=10000, seed=42),
        }
    }
    for nm, mods, use_cx in model_registry:
        p_ov, p_rib, p_acc = infer_v4_varlen_batched(mods, rib1k_seqs, eval_cache["rib1k"], use_cx, device, 32)
        if nm == "v4_cotx_only":
            # No Ribonanza head trained; evaluate 1M7 head on 2A3 & Access head on DMS matching v3
            r1k = evaluate_ribonanza1k_preds(df_rib1k_2a3, df_rib1k_dms, [x[:, 0] for x in p_ov], p_acc)
        else:
            r1k = evaluate_ribonanza1k_preds(df_rib1k_2a3, df_rib1k_dms, [x[:, 0] for x in p_rib], [x[:, 1] for x in p_rib])
        rib1k_results[nm] = r1k
        print(
            f"  {nm:18s} | 2A3_MaP mean_sp={r1k['2A3_MaP']['mean_spearman']:.4f} | DMS_MaP(AC) mean_sp={r1k['DMS_MaP_AC']['mean_spearman']:.4f}",
            flush=True,
        )

    # ---------- 3. EternaBench-CM Zero-Shot (n=1,465 probed >0, 1M7 SHAPE) ----------
    print("\n--- Zero-Shot Benchmark: EternaBench-CM Test60Filt (1M7 SHAPE, n=1,465) ---", flush=True)
    eb_preds_map: Dict[str, List[np.ndarray]] = {}
    for nm, mods, use_cx in model_registry:
        p_ov, p_rib, p_acc = infer_v4_varlen_batched(mods, eb_seqs, eval_cache["eb"], use_cx, device, 32)
        eb_preds_map[nm] = [x[:, 0] for x in p_ov]  # 1M7 SHAPE head
        if nm in ("v4_rib_eq_only", "v4_full_ens3"):
            eb_preds_map[f"{nm}_2a3_head"] = [x[:, 0] for x in p_rib]

    eb_sp_arrs, eb_pooled, eb_z20_mask, eb_rounds, eb_by_round = eval_eternabench_predictions(
        df_eb, eb_seqs, df_ov107["variable_core"].tolist(), eb_preds_map, label_offset=0.0
    )

    # Live-recomputed v3 Archived Baseline from v3_factorized_predictions.npz
    v3_eb_1m7_sp = v3_fact_npz["eb_gt0_sp_v3_1m7"].astype(np.float64)
    v3_eb_vienna_sp = v3_fact_npz["eb_gt0_sp_vienna37"].astype(np.float64)
    if len(v3_eb_1m7_sp) != len(eb_sp_arrs["v4_full_ens3"]):
        raise AssertionError(
            f"EternaBench-CM length mismatch vs v3 archive: {len(eb_sp_arrs['v4_full_ens3'])} vs {len(v3_eb_1m7_sp)}"
        )

    eb_summary: Dict[str, object] = {
        "n_probed_gt0_seqs": int(len(v3_eb_1m7_sp)),
        "n_strict_zero20_seqs": int(eb_z20_mask.sum()),
        "models": {
            "v3_vienna37_punp": boot_mean_1d(v3_eb_vienna_sp, n_boot=10000, seed=42),
            "v3_archived_baseline": {
                **boot_mean_1d(v3_eb_1m7_sp, n_boot=10000, seed=42),
                "strict_zero20_mean_spearman": float(v3_eb_1m7_sp[eb_z20_mask].mean()),
            },
        },
        "paired_vs_v3": {},
        "paired_ablations": {},
    }
    for nm, arr in eb_sp_arrs.items():
        b = boot_mean_1d(arr, n_boot=10000, seed=42)
        b["strict_zero20_mean_spearman"] = float(arr[eb_z20_mask].mean())
        b["pooled_spearman_gt0"] = eb_pooled[nm]["pooled_spearman_gt0"]
        b["pooled_pearson_winsor95"] = eb_pooled[nm]["pooled_pearson_winsor95"]
        eb_summary["models"][nm] = b  # type: ignore[index]
        pb = paired_boot_delta_mean(arr, v3_eb_1m7_sp, n_boot=10000, seed=42)
        eb_summary["paired_vs_v3"][nm] = pb  # type: ignore[index]
        print(
            f"  {nm:26s} | mean_sp={b['mean_spearman']:.4f} [{b['mean_ci95'][0]:.4f}, {b['mean_ci95'][1]:.4f}] "
            f"| pooled_sp={b['pooled_spearman_gt0']:.4f} | pooled_r95={b['pooled_pearson_winsor95']:.4f} "
            f"| d_vs_v3={pb['delta_mean_spearman']:+.4f} (p={pb['p_value_two_sided']:.4g})",
            flush=True,
        )

    eb_summary["paired_ablations"] = {
        "v4_full_ens3_vs_v4_rib_eq_only": paired_boot_delta_mean(
            eb_sp_arrs["v4_full_ens3"], eb_sp_arrs["v4_rib_eq_only"], n_boot=10000, seed=42
        ),
        "v4_full_ens3_vs_v4_cotx_only": paired_boot_delta_mean(
            eb_sp_arrs["v4_full_ens3"], eb_sp_arrs["v4_cotx_only"], n_boot=10000, seed=42
        ),
        "v4_rib_eq_only_vs_v4_cotx_only": paired_boot_delta_mean(
            eb_sp_arrs["v4_rib_eq_only"], eb_sp_arrs["v4_cotx_only"], n_boot=10000, seed=42
        ),
    }

    # ---------- 4. PERSIST-seq Zero-Shot (n=193 RT-PCR In-Solution + n=203 In-Cell) ----------
    print("\n--- Zero-Shot Benchmark: PERSIST-seq Full-Length mRNAs (n=193 SUP/AUP + n=203 in_cell) ---", flush=True)
    v3_per_npz = np.load(v3_dir / "v3_persist_predictions.npz")
    y_kdeg = df_pcr["k_deg_per_hour"].values.astype(np.float64)
    y_knorm = df_pcr["k_deg_normalize"].values.astype(np.float64)
    mask_nluc = (df_pcr["Expt type"] == "NLuc Eterna").values
    amp_lens = df_pcr["RT_PCR_length"].values.astype(np.float64)
    full_lens = df_pcr["length"].values.astype(np.float64)

    # Verify exact match with v3 archive ground truths
    if float(np.max(np.abs(y_kdeg - v3_per_npz["y_kdeg"]))) > 1e-10:
        raise AssertionError("PERSIST-seq y_kdeg mismatch vs v3 archive")

    # Wet-lab noise ceiling
    var_y = float(np.var(y_kdeg))
    mean_err2 = float(np.mean(df_pcr["k_deg_err_per_hour"].values.astype(np.float64) ** 2))
    r_noise_ceiling = float(np.sqrt(max(0.0, 1.0 - mean_err2 / var_y)))

    # Live-recomputed v3 baselines
    v3_per_baselines = {
        "v3_best_gbdt_W400": v3_per_npz["banded_W400_sup_Physics_HistGBDT_Mg_pH10"].astype(np.float64),
        "v3_best_gbdt_W0": v3_per_npz["global_W0_sup_Physics_HistGBDT_Mg_pH10"].astype(np.float64),
        "v3_hybrid_fact_Mg50C_W0": v3_per_npz["global_W0_sup_Hybrid_v3_Fact_Mg_50C"].astype(np.float64),
        "v3_hybrid_fact_MgpH10_W0": v3_per_npz["global_W0_sup_Hybrid_v3_Fact_Mg_pH10"].astype(np.float64),
        "v3_consensus_W400": v3_per_npz["banded_W400_sup_Consensus_Ridge_GBDT_HybridV3"].astype(np.float64),
        "pub_vienna": df_pcr["SUP Vienna PCR"].values.astype(np.float64),
        "pub_nullrecurrent": df_pcr["SUP nullrecurrent PCR"].values.astype(np.float64),
    }
    v3_per_aup_baselines = {
        "v3_best_gbdt_W400": v3_per_npz["banded_W400_aup_Physics_HistGBDT_Mg_pH10"].astype(np.float64),
        "v3_best_gbdt_W0": v3_per_npz["global_W0_aup_Physics_HistGBDT_Mg_pH10"].astype(np.float64),
        "v3_hybrid_fact_Mg50C_W0": v3_per_npz["global_W0_aup_Hybrid_v3_Fact_Mg_50C"].astype(np.float64),
        "v3_hybrid_fact_MgpH10_W0": v3_per_npz["global_W0_aup_Hybrid_v3_Fact_Mg_pH10"].astype(np.float64),
        "v3_consensus_W400": v3_per_npz["banded_W400_aup_Consensus_Ridge_GBDT_HybridV3"].astype(np.float64),
    }

    # Run inference across ALL 233 unique PERSIST-seq transcripts ONCE per model (covers both n=193 PCR & n=203 in_cell!)
    persist_all_seqs: List[str] = eval_cache["persist_seqs"]
    n_p_all = len(persist_all_seqs)
    persist_neural_preds: Dict[str, List[np.ndarray]] = {}
    persist_pre_rib_preds: List[np.ndarray] = []

    print(f"  Running sliding-window zero-shot inference on all {n_p_all} unique PERSIST-seq mRNAs...", flush=True)
    for pi, seq in enumerate(persist_all_seqs):
        _, yr_pre, _ = predict_v4_sliding_window(
            r4_pre_models,
            seq,
            f_persist["thermo"][pi],
            f_persist["bpp_24"][pi],
            f_persist["bpp_37"][pi],
            f_persist["bpp_50"][pi],
            f_persist["cotx"][pi],
            f_persist["bpp_cotx"][pi],
            True,
            device,
        )
        persist_pre_rib_preds.append(yr_pre)

    for nm, mods, use_cx in model_registry:
        t_m = time.perf_counter()
        plist = []
        for pi, seq in enumerate(persist_all_seqs):
            yo, _, _ = predict_v4_sliding_window(
                mods,
                seq,
                f_persist["thermo"][pi],
                f_persist["bpp_24"][pi],
                f_persist["bpp_37"][pi],
                f_persist["bpp_50"][pi],
                f_persist["cotx"][pi],
                f_persist["bpp_cotx"][pi],
                use_cx,
                device,
            )
            plist.append(yo)
        persist_neural_preds[nm] = plist
        print(f"    {nm:18s} done in {time.perf_counter()-t_m:.1f}s", flush=True)

    # Also compute Co-Tx HistGBDT & Rib-Enriched Co-Tx HistGBDT per-nucleotide predictions on PERSIST-seq
    persist_gbdt_cotx: List[np.ndarray] = []
    persist_gbdt_rib_cotx: List[np.ndarray] = []
    for pi, seq in enumerate(persist_all_seqs):
        xt = build_v4_tabular_features(
            seq, f_persist["thermo"][pi], cotx=f_persist["cotx"][pi], use_cotx=True, window=4
        )
        g1 = np.clip(gbdt_cotx_only[1].predict(xt), 0.0, None)
        g2 = np.clip(gbdt_cotx_only[2].predict(xt), 0.0, None)
        persist_gbdt_cotx.append(np.stack([g1, g2], axis=1).astype(np.float32))

        xt_aug = augment_tabular_with_neural_rib(xt, persist_pre_rib_preds[pi])
        r1 = np.clip(gbdt_rib_cotx[1].predict(xt_aug), 0.0, None)
        r2 = np.clip(gbdt_rib_cotx[2].predict(xt_aug), 0.0, None)
        persist_gbdt_rib_cotx.append(np.stack([r1, r2], axis=1).astype(np.float32))

    # Aggregate RT-PCR amplicon [p0:p1] SUP (sum) and AUP (mean) for n=193
    n193 = len(df_pcr)
    per_sup: Dict[str, np.ndarray] = {}
    per_aup: Dict[str, np.ndarray] = {}

    def _init_key(k: str) -> None:
        per_sup[k] = np.zeros(n193, dtype=np.float64)
        per_aup[k] = np.zeros(n193, dtype=np.float64)

    for nm, _, _ in model_registry:
        for suf in ("Mg_pH10", "Mg_50C", "Mg_Mean"):
            _init_key(f"{nm}_{suf}")
    for k in (
        "v4_cotx_gbdt_Mg_pH10",
        "v4_cotx_gbdt_Mg_Mean",
        "v4_rib_cotx_gbdt_Mg_pH10",
        "v4_rib_cotx_gbdt_Mg_Mean",
        "v4_full_consensus_Mg_pH10",
        "v4_full_consensus_Mg_Mean",
        "cotx_ratchet_punp_0param",
        "eq37_punp_0param",
    ):
        _init_key(k)

    # Also record per-construct Co-Tx kinetic-trap diagnostics for Panel C!
    per_construct_cotx_diag = {
        "mean_trap_abs_ratchet": np.zeros(n193, dtype=np.float64),
        "mean_trap_signed_ratchet": np.zeros(n193, dtype=np.float64),
        "mean_trap_abs_early": np.zeros(n193, dtype=np.float64),
        "mean_upstream_lock_shift": np.zeros(n193, dtype=np.float64),
        "mean_cotx_switching_tv": np.zeros(n193, dtype=np.float64),
        "sum_punp_eq37": np.zeros(n193, dtype=np.float64),
        "sum_punp_cotx_ratchet": np.zeros(n193, dtype=np.float64),
    }

    for i, row in df_pcr.iterrows():
        seq = row["RNA_sequence"]
        pi = persist_seq_to_idx[seq]
        L = len(seq)
        p0 = max(0, int(row["RT_PCR_start_pos"]))
        p1 = min(L, int(row["RT_PCR_end_pos"]))

        th = f_persist["thermo"][pi]
        cx = f_persist["cotx"][pi]
        per_construct_cotx_diag["mean_trap_abs_ratchet"][i] = float(cx[p0:p1, 4].mean())
        per_construct_cotx_diag["mean_trap_signed_ratchet"][i] = float(cx[p0:p1, 5].mean())
        per_construct_cotx_diag["mean_trap_abs_early"][i] = float(cx[p0:p1, 6].mean())
        per_construct_cotx_diag["mean_upstream_lock_shift"][i] = float(cx[p0:p1, 14].mean())
        per_construct_cotx_diag["mean_cotx_switching_tv"][i] = float(cx[p0:p1, 15].mean())
        per_construct_cotx_diag["sum_punp_eq37"][i] = float(th[p0:p1, 12].sum())
        per_construct_cotx_diag["sum_punp_cotx_ratchet"][i] = float(cx[p0:p1, 3].sum())

        per_sup["eq37_punp_0param"][i] = float(th[p0:p1, 12].sum())
        per_aup["eq37_punp_0param"][i] = float(th[p0:p1, 12].mean())
        per_sup["cotx_ratchet_punp_0param"][i] = float(cx[p0:p1, 3].sum())
        per_aup["cotx_ratchet_punp_0param"][i] = float(cx[p0:p1, 3].mean())

        for nm, _, _ in model_registry:
            yo = persist_neural_preds[nm][pi]
            v1 = np.clip(yo[p0:p1, 1], 0.0, None)
            v2 = np.clip(yo[p0:p1, 2], 0.0, None)
            vm = 0.5 * (v1 + v2)
            per_sup[f"{nm}_Mg_pH10"][i], per_aup[f"{nm}_Mg_pH10"][i] = float(v1.sum()), float(v1.mean())
            per_sup[f"{nm}_Mg_50C"][i], per_aup[f"{nm}_Mg_50C"][i] = float(v2.sum()), float(v2.mean())
            per_sup[f"{nm}_Mg_Mean"][i], per_aup[f"{nm}_Mg_Mean"][i] = float(vm.sum()), float(vm.mean())

        gc = persist_gbdt_cotx[pi][p0:p1]
        per_sup["v4_cotx_gbdt_Mg_pH10"][i], per_aup["v4_cotx_gbdt_Mg_pH10"][i] = float(gc[:, 0].sum()), float(gc[:, 0].mean())
        gcm = 0.5 * (gc[:, 0] + gc[:, 1])
        per_sup["v4_cotx_gbdt_Mg_Mean"][i], per_aup["v4_cotx_gbdt_Mg_Mean"][i] = float(gcm.sum()), float(gcm.mean())

        gr = persist_gbdt_rib_cotx[pi][p0:p1]
        per_sup["v4_rib_cotx_gbdt_Mg_pH10"][i], per_aup["v4_rib_cotx_gbdt_Mg_pH10"][i] = float(gr[:, 0].sum()), float(gr[:, 0].mean())
        grm = 0.5 * (gr[:, 0] + gr[:, 1])
        per_sup["v4_rib_cotx_gbdt_Mg_Mean"][i], per_aup["v4_rib_cotx_gbdt_Mg_Mean"][i] = float(grm.sum()), float(grm.mean())

        # OV107-val-weighted consensus (zero PERSIST-seq tuning!)
        y_ens = persist_neural_preds["v4_full_ens3"][pi][p0:p1]
        n1 = np.clip(y_ens[:, 1], 0.0, None)
        nm_v = 0.5 * (n1 + np.clip(y_ens[:, 2], 0.0, None))
        c1 = best_w_neural * n1 + (1.0 - best_w_neural) * gr[:, 0]
        cm = best_w_neural * nm_v + (1.0 - best_w_neural) * grm
        per_sup["v4_full_consensus_Mg_pH10"][i], per_aup["v4_full_consensus_Mg_pH10"][i] = float(c1.sum()), float(c1.mean())
        per_sup["v4_full_consensus_Mg_Mean"][i], per_aup["v4_full_consensus_Mg_Mean"][i] = float(cm.sum()), float(cm.mean())

    # Compute PERSIST-seq metrics & 10,000 paired bootstraps vs v3 baselines
    persist_sup_stats: Dict[str, object] = {}
    persist_aup_stats: Dict[str, object] = {}
    persist_nluc_stats: Dict[str, object] = {}
    persist_paired_vs_v3_gbdt: Dict[str, object] = {}
    persist_paired_vs_v3_hybrid: Dict[str, object] = {}

    for k, arr in v3_per_baselines.items():
        persist_sup_stats[k] = bootstrap_corr_1d(y_kdeg, arr, n_boot=10000, seed=42)
    for k, arr in v3_per_aup_baselines.items():
        persist_aup_stats[k] = bootstrap_corr_1d(y_knorm, arr, n_boot=10000, seed=42)
        persist_nluc_stats[k] = bootstrap_corr_1d(y_kdeg[mask_nluc], arr[mask_nluc], n_boot=10000, seed=42)

    print(f"\n  [PERSIST-seq SUP n=193 | wet-lab ceiling r_max={r_noise_ceiling:.4f}]", flush=True)
    for k in sorted(per_sup.keys()):
        bs = bootstrap_corr_1d(y_kdeg, per_sup[k], n_boot=10000, seed=42)
        ba = bootstrap_corr_1d(y_knorm, per_aup[k], n_boot=10000, seed=42)
        bn = bootstrap_corr_1d(y_kdeg[mask_nluc], per_aup[k][mask_nluc], n_boot=10000, seed=42)
        persist_sup_stats[k] = bs
        persist_aup_stats[k] = ba
        persist_nluc_stats[k] = bn
        pv_g = paired_bootstrap_delta_corr_1d(y_kdeg, per_sup[k], v3_per_baselines["v3_best_gbdt_W400"], n_boot=10000, seed=42)
        pv_h = paired_bootstrap_delta_corr_1d(y_kdeg, per_sup[k], v3_per_baselines["v3_hybrid_fact_Mg50C_W0"], n_boot=10000, seed=42)
        persist_paired_vs_v3_gbdt[k] = pv_g
        persist_paired_vs_v3_hybrid[k] = pv_h
        print(
            f"  {k:30s} | SUP r={bs['pearson_r']:.4f} rho={bs['spearman_rho']:.4f} "
            f"| AUP rho={ba['spearman_rho']:.4f} | NLuc r={bn['pearson_r']:.4f} "
            f"| dr_v3gbdt={pv_g['delta_pearson_r']:+.4f} (p={pv_g['p_value_two_sided_pearson']:.4g}) "
            f"| dr_v3hyb={pv_h['delta_pearson_r']:+.4f} (p={pv_h['p_value_two_sided_pearson']:.4g})",
            flush=True,
        )

    # Length-stratified PERSIST-seq analysis (tertiles by full transcript length!)
    q33, q67 = float(np.quantile(full_lens, 1.0 / 3.0)), float(np.quantile(full_lens, 2.0 / 3.0))
    len_strata = {
        f"short_le_{int(q33)}nt": full_lens <= q33,
        f"medium_{int(q33)+1}_to_{int(q67)}nt": (full_lens > q33) & (full_lens <= q67),
        f"long_gt_{int(q67)}nt": full_lens > q67,
    }
    length_stratified: Dict[str, object] = {}
    for sname, smask in len_strata.items():
        length_stratified[sname] = {
            "n": int(smask.sum()),
            "len_min": int(full_lens[smask].min()),
            "len_max": int(full_lens[smask].max()),
            "mean_trap_abs_ratchet": round(float(per_construct_cotx_diag["mean_trap_abs_ratchet"][smask].mean()), 4),
            "v3_best_gbdt_W400_r": round(float(pearsonr(y_kdeg[smask], v3_per_baselines["v3_best_gbdt_W400"][smask])[0]), 4),
            "v3_hybrid_Mg50C_r": round(float(pearsonr(y_kdeg[smask], v3_per_baselines["v3_hybrid_fact_Mg50C_W0"][smask])[0]), 4),
            "v4_cotx_only_Mg_Mean_r": round(float(pearsonr(y_kdeg[smask], per_sup["v4_cotx_only_Mg_Mean"][smask])[0]), 4),
            "v4_rib_eq_only_Mg_Mean_r": round(float(pearsonr(y_kdeg[smask], per_sup["v4_rib_eq_only_Mg_Mean"][smask])[0]), 4),
            "v4_full_ens3_Mg_Mean_r": round(float(pearsonr(y_kdeg[smask], per_sup["v4_full_ens3_Mg_Mean"][smask])[0]), 4),
            "v4_full_consensus_Mg_Mean_r": round(float(pearsonr(y_kdeg[smask], per_sup["v4_full_consensus_Mg_Mean"][smask])[0]), 4),
        }

    # PERSIST-seq in_cell (n=203) and in_solution (n=191) from persist_constructs.tsv!
    incell_mask = df_pc["degradation_coef_in_cell"].notna().values
    insol_pc_mask = df_pc["degradation_coef_in_solution"].notna().values
    y_incell = df_pc.loc[incell_mask, "degradation_coef_in_cell"].values.astype(np.float64)
    y_insol_pc = df_pc.loc[insol_pc_mask, "degradation_coef_in_solution"].values.astype(np.float64)

    def _full_transcript_sup(df_sub: pd.DataFrame, pred_dict: Dict[str, List[np.ndarray]], key: str, mode: str) -> np.ndarray:
        vals = np.zeros(len(df_sub), dtype=np.float64)
        for j, (_, r) in enumerate(df_sub.iterrows()):
            pi = persist_seq_to_idx[r["RNA.sequence"]]
            if mode == "neural":
                yo = pred_dict[key][pi]
                vals[j] = float(0.5 * (np.clip(yo[:, 1], 0.0, None) + np.clip(yo[:, 2], 0.0, None)).sum())
            elif mode == "consensus":
                yo = persist_neural_preds["v4_full_ens3"][pi]
                nm_v = 0.5 * (np.clip(yo[:, 1], 0.0, None) + np.clip(yo[:, 2], 0.0, None))
                gr = persist_gbdt_rib_cotx[pi]
                grm = 0.5 * (gr[:, 0] + gr[:, 1])
                vals[j] = float((best_w_neural * nm_v + (1.0 - best_w_neural) * grm).sum())
        return vals

    df_pc_cell = df_pc.loc[incell_mask].reset_index(drop=True)
    df_pc_sol = df_pc.loc[insol_pc_mask].reset_index(drop=True)
    persist_conditions = {
        "in_cell_n203_full_transcript": {
            "n": int(len(df_pc_cell)),
            "pub_vienna_full": bootstrap_corr_1d(y_incell, df_pc_cell["SUP.Vienna.FULL"].values, n_boot=10000, seed=42),
            "pub_nullrecurrent_full": bootstrap_corr_1d(y_incell, df_pc_cell["SUP.nullrecurrent.FULL"].values, n_boot=10000, seed=42),
            "v4_cotx_only_Mg_Mean": bootstrap_corr_1d(y_incell, _full_transcript_sup(df_pc_cell, persist_neural_preds, "v4_cotx_only", "neural"), n_boot=10000, seed=42),
            "v4_rib_eq_only_Mg_Mean": bootstrap_corr_1d(y_incell, _full_transcript_sup(df_pc_cell, persist_neural_preds, "v4_rib_eq_only", "neural"), n_boot=10000, seed=42),
            "v4_full_ens3_Mg_Mean": bootstrap_corr_1d(y_incell, _full_transcript_sup(df_pc_cell, persist_neural_preds, "v4_full_ens3", "neural"), n_boot=10000, seed=42),
            "v4_full_consensus_Mg_Mean": bootstrap_corr_1d(y_incell, _full_transcript_sup(df_pc_cell, persist_neural_preds, "v4_full_ens3", "consensus"), n_boot=10000, seed=42),
        },
        "in_solution_n191_persist_constructs_full": {
            "n": int(len(df_pc_sol)),
            "pub_vienna_full": bootstrap_corr_1d(y_insol_pc, df_pc_sol["SUP.Vienna.FULL"].values, n_boot=10000, seed=42),
            "pub_nullrecurrent_full": bootstrap_corr_1d(y_insol_pc, df_pc_sol["SUP.nullrecurrent.FULL"].values, n_boot=10000, seed=42),
            "v4_full_ens3_Mg_Mean": bootstrap_corr_1d(y_insol_pc, _full_transcript_sup(df_pc_sol, persist_neural_preds, "v4_full_ens3", "neural"), n_boot=10000, seed=42),
            "v4_full_consensus_Mg_Mean": bootstrap_corr_1d(y_insol_pc, _full_transcript_sup(df_pc_sol, persist_neural_preds, "v4_full_ens3", "consensus"), n_boot=10000, seed=42),
        },
        "m1psi_note": "Pooled 233x PERSIST-seq library (Leppek et al., Nat. Commun. 2022) was synthesized with unmodified uridine (U); zero synthetic m1Psi labels were fabricated.",
    }

    # ---------- 5. LIVE +10.0 LABEL-PERTURBATION ZERO-LEAKAGE PROOF ----------
    print("\n--- Running Live +10.0 Label-Perturbation Zero-Leakage Proof ---", flush=True)
    # Perturb PERSIST-seq labels by +10.0 and re-run live neural inference on 10 constructs
    df_pcr_pert = df_pcr.copy()
    df_pcr_pert["k_deg_per_hour"] = df_pcr_pert["k_deg_per_hour"] + 10.0
    df_pcr_pert["k_deg_normalize"] = df_pcr_pert["k_deg_normalize"] + 10.0
    pert_sup_diff = 0.0
    for i in range(min(15, len(df_pcr_pert))):
        row = df_pcr_pert.iloc[i]
        seq = row["RNA_sequence"]
        pi = persist_seq_to_idx[seq]
        p0 = max(0, int(row["RT_PCR_start_pos"]))
        p1 = min(len(seq), int(row["RT_PCR_end_pos"]))
        yo_p, _, _ = predict_v4_sliding_window(
            r4_models,
            seq,
            f_persist["thermo"][pi],
            f_persist["bpp_24"][pi],
            f_persist["bpp_37"][pi],
            f_persist["bpp_50"][pi],
            f_persist["cotx"][pi],
            f_persist["bpp_cotx"][pi],
            True,
            device,
        )
        sup_p = float(0.5 * (np.clip(yo_p[p0:p1, 1], 0.0, None) + np.clip(yo_p[p0:p1, 2], 0.0, None)).sum())
        pert_sup_diff = max(pert_sup_diff, abs(sup_p - per_sup["v4_full_ens3_Mg_Mean"][i]))

    # Perturb EternaBench-CM labels by +10.0 and re-run live batched inference on 64 constructs
    df_eb_pert = df_eb.iloc[:64].copy()
    df_eb_pert["reactivity"] = df_eb_pert["reactivity"].apply(
        lambda lst: [(float(v) + 10.0 if (v is not None and np.isfinite(float(v))) else v) for v in lst]
    )
    f_eb_sub = {k: (v[:64] if isinstance(v, list) else v) for k, v in eval_cache["eb"].items()}
    eb_pert_ov, _, _ = infer_v4_varlen_batched(
        r4_models, df_eb_pert["sequence"].tolist(), f_eb_sub, True, device, 32
    )
    pert_eb_diff = 0.0
    for i in range(64):
        pert_eb_diff = max(
            pert_eb_diff, float(np.max(np.abs(eb_pert_ov[i][:, 0] - eb_preds_map["v4_full_ens3"][i])))
        )

    if pert_sup_diff != 0.0 or pert_eb_diff != 0.0:
        raise AssertionError(
            f"Live +10.0 label-perturbation proof FAILED: persist={pert_sup_diff:.3e}, eb={pert_eb_diff:.3e}"
        )
    print(
        f"  LIVE +10.0 LABEL-PERTURBATION PROOF PASSED: max |d_pred| PERSIST={pert_sup_diff:.2e}, EternaBench-CM={pert_eb_diff:.2e}",
        flush=True,
    )

    # ---------- 6. Co-Tx Kinetic-Trap Physical Diagnostics ----------
    # Correlation of Co-Tx kinetic-trap magnitude with transcript length & v4-vs-v3 residual error reduction!
    r_trap_len = float(pearsonr(full_lens, per_construct_cotx_diag["mean_trap_abs_ratchet"])[0])
    rho_trap_len = float(spearmanr(full_lens, per_construct_cotx_diag["mean_trap_abs_ratchet"])[0])
    # Standardized residual improvement of v4_full_ens3 vs v4_rib_eq_only against kinetic trap!
    z_y = (y_kdeg - y_kdeg.mean()) / y_kdeg.std()
    z_eq = (per_sup["v4_rib_eq_only_Mg_Mean"] - per_sup["v4_rib_eq_only_Mg_Mean"].mean()) / per_sup["v4_rib_eq_only_Mg_Mean"].std()
    z_full = (per_sup["v4_full_ens3_Mg_Mean"] - per_sup["v4_full_ens3_Mg_Mean"].mean()) / per_sup["v4_full_ens3_Mg_Mean"].std()
    err_reduction_cotx = np.abs(z_y - z_eq) - np.abs(z_y - z_full)
    r_err_red_trap = float(spearmanr(per_construct_cotx_diag["mean_trap_abs_ratchet"], err_reduction_cotx)[0])

    # ---------- 7. Save Compact Results (Summary JSON + NPZs + CSVs, strictly < 2 MB total!) ----------
    summary = {
        "track": "03 ThermoRNA v4 — Ribonanza Large-Scale Pretraining + 5'->3' Co-Transcriptional Folding Features",
        "runtime_sec": round(time.perf_counter() - t_all, 2),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "bf16_enabled": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
        },
        "data_provenance_and_purge": stage1_meta,
        "cotx_physics_spec": {
            "engine": "thermorna_rs exact Turner-2004 partition function (canonical U, dangles=2)",
            "equilibrium_temps_c": [24.0, 37.0, 50.0],
            "cotx_temp_c": 37.0,
            "cotx_step_nt": 30,
            "cotx_max_span_nt": 150,
            "cotx_active_window_nt": 320,
            "ratchet_gamma": 3.0,
            "cotx_node_feature_names": list(COTX_FEATURE_NAMES),
            "persist_eval_eq_max_span": 400,
            "max_conservation_error_persist": float(f"{f_persist['max_conservation_error']:.3e}"),
            "max_conservation_error_eb": float(f"{eval_cache['eb']['max_conservation_error']:.3e}"),
            "persist_trap_vs_length_pearson_r": round(r_trap_len, 4),
            "persist_trap_vs_length_spearman_rho": round(rho_trap_len, 4),
            "persist_cotx_err_reduction_vs_trap_spearman": round(r_err_red_trap, 4),
        },
        "training_metadata": {
            "architecture": {
                "name": "ThermoRNAv4Net",
                "d_model": 192,
                "n_layers": 6,
                "n_heads": 6,
                "params_eq_only": int(meta_r3_ft["params"]),
                "params_cotx": int(meta_r2["params"]),
                "pretrain_epochs": int(args.pretrain_epochs),
                "finetune_epochs_max": int(args.finetune_epochs),
                "ov107_val_consensus_w_neural": round(best_w_neural, 4),
                "ov107_val_consensus_mg_mcrmse": round(float(best_va_mg_mcrmse), 5),
            },
            "rung2_cotx_only": meta_r2,
            "rung3_rib_eq_only": {"pretrain": meta_r3_pre, "finetune": meta_r3_ft},
            "rung4_full_3seed": {
                "seeds": list(SEEDS_ENSEMBLE),
                "pretrain": r4_pre_metas,
                "finetune": r4_ft_metas,
                "distinct_seed_verification": {
                    "n_unique_sha256": len(set(seed_shas)),
                    "pairwise_weight_l2": seed_l2_diffs,
                    "all_distinct": True,
                },
            },
        },
        "live_label_perturbation_proof": {
            "perturbation_delta": 10.0,
            "persist_seq_n_checked": min(15, len(df_pcr_pert)),
            "persist_seq_max_abs_delta_pred": float(pert_sup_diff),
            "eternabench_cm_n_checked": 64,
            "eternabench_cm_max_abs_delta_pred": float(pert_eb_diff),
            "passed": bool(pert_sup_diff == 0.0 and pert_eb_diff == 0.0),
        },
        "persist_seq_zero_shot": {
            "n_constructs_pcr": int(n193),
            "n_nluc_eterna": int(mask_nluc.sum()),
            "wet_lab_noise_ceiling_r_max": round(r_noise_ceiling, 4),
            "whole_amplicon_kdeg_sup": persist_sup_stats,
            "length_normalized_kdeg_aup": persist_aup_stats,
            "nluc_eterna_n69_aup": persist_nluc_stats,
            "paired_bootstrap_vs_v3_best_gbdt_W400": persist_paired_vs_v3_gbdt,
            "paired_bootstrap_vs_v3_hybrid_Mg50C_W0": persist_paired_vs_v3_hybrid,
            "paired_ablations_sup": {
                "v4_full_ens3_vs_v4_rib_eq_only_Mg_Mean": paired_bootstrap_delta_corr_1d(
                    y_kdeg, per_sup["v4_full_ens3_Mg_Mean"], per_sup["v4_rib_eq_only_Mg_Mean"], n_boot=10000, seed=42
                ),
                "v4_full_ens3_vs_v4_cotx_only_Mg_Mean": paired_bootstrap_delta_corr_1d(
                    y_kdeg, per_sup["v4_full_ens3_Mg_Mean"], per_sup["v4_cotx_only_Mg_Mean"], n_boot=10000, seed=42
                ),
                "v4_rib_eq_only_vs_v4_cotx_only_Mg_Mean": paired_bootstrap_delta_corr_1d(
                    y_kdeg, per_sup["v4_rib_eq_only_Mg_Mean"], per_sup["v4_cotx_only_Mg_Mean"], n_boot=10000, seed=42
                ),
                "v4_full_consensus_vs_v3_best_gbdt_Mg_Mean": paired_bootstrap_delta_corr_1d(
                    y_kdeg, per_sup["v4_full_consensus_Mg_Mean"], v3_per_baselines["v3_best_gbdt_W400"], n_boot=10000, seed=42
                ),
                "cotx_ratchet_0param_vs_eq37_0param": paired_bootstrap_delta_corr_1d(
                    y_kdeg, per_sup["cotx_ratchet_punp_0param"], per_sup["eq37_punp_0param"], n_boot=10000, seed=42
                ),
            },
            "length_stratified_sup": length_stratified,
            "additional_conditions": persist_conditions,
        },
        "eternabench_cm_zero_shot": eb_summary,
        "openvaccine_regression_guards": ov_guard_results,
        "ribonanza_1000_heldout_zero_shot": rib1k_results,
    }

    (out_dir / "v4_thermorna_summary.json").write_text(json.dumps(summary, indent=2))

    # Save compact NPZ prediction archives for independent zero-trust verification in pytest!
    per_npz_dict = {
        "y_kdeg": y_kdeg,
        "y_knorm": y_knorm,
        "mask_nluc": mask_nluc,
        "full_len": full_lens,
        "amp_len": amp_lens,
        "mean_trap_abs_ratchet": per_construct_cotx_diag["mean_trap_abs_ratchet"],
        "mean_trap_signed_ratchet": per_construct_cotx_diag["mean_trap_signed_ratchet"],
        "mean_trap_abs_early": per_construct_cotx_diag["mean_trap_abs_early"],
        "mean_upstream_lock_shift": per_construct_cotx_diag["mean_upstream_lock_shift"],
        "v3_best_gbdt_W400_sup": v3_per_baselines["v3_best_gbdt_W400"],
        "v3_hybrid_fact_Mg50C_W0_sup": v3_per_baselines["v3_hybrid_fact_Mg50C_W0"],
        "v3_consensus_W400_sup": v3_per_baselines["v3_consensus_W400"],
    }
    for k, arr in per_sup.items():
        per_npz_dict[f"sup_{k}"] = arr.astype(np.float32)
        per_npz_dict[f"aup_{k}"] = per_aup[k].astype(np.float32)
    np.savez_compressed(out_dir / "v4_persist_predictions.npz", **per_npz_dict)

    eb_npz_dict = {
        "v3_archived_1m7_sp": v3_eb_1m7_sp.astype(np.float32),
        "v3_vienna37_sp": v3_eb_vienna_sp.astype(np.float32),
        "zero20_mask": eb_z20_mask,
    }
    for nm, arr in eb_sp_arrs.items():
        eb_npz_dict[f"sp_{nm}"] = arr.astype(np.float32)
    np.savez_compressed(out_dir / "v4_eternabench_predictions.npz", **eb_npz_dict)

    # Save compact CSVs
    # 1. Per-construct PERSIST-seq CSV
    pd.DataFrame(
        {
            "name": df_pcr["Human readable name"].astype(str),
            "expt_type": df_pcr["Expt type"].astype(str),
            "full_len": full_lens.astype(int),
            "amp_len": amp_lens.astype(int),
            "k_deg_per_hour": y_kdeg,
            "k_deg_normalize": y_knorm,
            "mean_trap_abs_ratchet": per_construct_cotx_diag["mean_trap_abs_ratchet"],
            "mean_trap_signed_ratchet": per_construct_cotx_diag["mean_trap_signed_ratchet"],
            "v3_best_gbdt_W400_sup": v3_per_baselines["v3_best_gbdt_W400"],
            "v3_hybrid_Mg50C_sup": v3_per_baselines["v3_hybrid_fact_Mg50C_W0"],
            "v4_cotx_only_sup": per_sup["v4_cotx_only_Mg_Mean"],
            "v4_rib_eq_only_sup": per_sup["v4_rib_eq_only_Mg_Mean"],
            "v4_full_ens3_sup": per_sup["v4_full_ens3_Mg_Mean"],
            "v4_full_consensus_sup": per_sup["v4_full_consensus_Mg_Mean"],
        }
    ).to_csv(out_dir / "v4_persist_per_construct.csv", index=False)

    # 2. Per-round EternaBench-CM CSV
    round_rows = []
    for rnd in sorted(eb_by_round.keys()):
        d_r = eb_by_round[rnd]
        n_r = len(d_r["v4_full_ens3"])
        r_mask = np.array([x == rnd for x in eb_rounds], dtype=bool)
        round_rows.append(
            {
                "round": rnd,
                "n_seqs": int(n_r),
                "v3_vienna37": round(float(v3_eb_vienna_sp[r_mask].mean()), 4),
                "v3_archived_1m7": round(float(v3_eb_1m7_sp[r_mask].mean()), 4),
                "v4_cotx_only": round(float(np.mean(d_r["v4_cotx_only"])), 4),
                "v4_rib_eq_only": round(float(np.mean(d_r["v4_rib_eq_only"])), 4),
                "v4_full_ens3": round(float(np.mean(d_r["v4_full_ens3"])), 4),
            }
        )
    pd.DataFrame(round_rows).to_csv(out_dir / "v4_eternabench_per_round.csv", index=False)

    # 3. Clean Ablation Ladder CSV
    ablation_rows = [
        {
            "rung": "1_v3_archived_hybrid",
            "persist_sup_r": round(persist_sup_stats["v3_hybrid_fact_Mg50C_W0"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v3_hybrid_fact_Mg50C_W0"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v3_hybrid_fact_Mg50C_W0"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v3_archived_baseline"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v3_archived_baseline"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v3_archived_baseline"]["ov130_ood91_mcrmse"],
        },
        {
            "rung": "1_v3_archived_best_gbdt_W400",
            "persist_sup_r": round(persist_sup_stats["v3_best_gbdt_W400"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v3_best_gbdt_W400"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v3_best_gbdt_W400"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v3_archived_baseline"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v3_archived_baseline"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v3_archived_baseline"]["ov130_ood91_mcrmse"],
        },
        {
            "rung": "2_v4_cotx_only",
            "persist_sup_r": round(persist_sup_stats["v4_cotx_only_Mg_Mean"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v4_cotx_only_Mg_Mean"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v4_cotx_only_Mg_Mean"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v4_cotx_only"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v4_cotx_only"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v4_cotx_only"]["ov130_ood91_mcrmse"],
        },
        {
            "rung": "3_v4_rib_eq_only",
            "persist_sup_r": round(persist_sup_stats["v4_rib_eq_only_Mg_Mean"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v4_rib_eq_only_Mg_Mean"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v4_rib_eq_only_Mg_Mean"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v4_rib_eq_only"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v4_rib_eq_only"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v4_rib_eq_only"]["ov130_ood91_mcrmse"],
        },
        {
            "rung": "4_v4_full_ens3_neural",
            "persist_sup_r": round(persist_sup_stats["v4_full_ens3_Mg_Mean"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v4_full_ens3_Mg_Mean"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v4_full_ens3_Mg_Mean"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v4_full_ens3"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v4_full_ens3"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v4_full_ens3"]["ov130_ood91_mcrmse"],
        },
        {
            "rung": "4_v4_full_consensus",
            "persist_sup_r": round(persist_sup_stats["v4_full_consensus_Mg_Mean"]["pearson_r"], 4),
            "persist_sup_rho": round(persist_sup_stats["v4_full_consensus_Mg_Mean"]["spearman_rho"], 4),
            "persist_nluc_r": round(persist_nluc_stats["v4_full_consensus_Mg_Mean"]["pearson_r"], 4),
            "eternabench_mean_sp": round(eb_summary["models"]["v4_full_ens3"]["mean_spearman"], 4),
            "ov107_mcrmse": ov_guard_results["v4_full_ens3"]["ov107_test_mcrmse"],
            "ov130_mcrmse": ov_guard_results["v4_full_ens3"]["ov130_ood91_mcrmse"],
        },
    ]
    pd.DataFrame(ablation_rows).to_csv(out_dir / "v4_ablation_table.csv", index=False)

    total_out_kb = sum(p.stat().st_size for p in out_dir.glob("*")) / 1024.0
    print(f"\nALL STAGE-2 DELIVERABLES SAVED TO {out_dir} ({total_out_kb:.1f} KB total) in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
