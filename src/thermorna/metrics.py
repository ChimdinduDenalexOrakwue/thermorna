"""Rigorous statistical evaluation metrics with sequence-clustered 5,000-bootstrap 95% CIs."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def mcrmse_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute Mean Columnwise RMSE over shape (N_seqs, L_scored, K_targets)."""
    diff2 = (y_true - y_pred) ** 2
    col_rmse = np.sqrt(np.mean(diff2, axis=(0, 1)))
    return float(np.mean(col_rmse)), col_rmse


def bootstrap_sequence_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict:
    """Compute MCRMSE, per-target RMSE, Pearson r, Spearman rho, and 5,000-bootstrap 95% CIs.

    Bootstrap resamples entire RNA sequences (axis 0) to account for intra-sequence
    nucleotide correlation — avoiding artificially narrow nucleotide-level CIs.
    """
    if y_true.shape != y_pred.shape:
        raise AssertionError(f"Shape mismatch: y_true={y_true.shape} vs y_pred={y_pred.shape}")
    n_seq, seq_len, n_targets = y_true.shape
    if len(target_names) != n_targets:
        raise AssertionError(f"Expected {n_targets} target_names, got {len(target_names)}")

    # Point estimates
    mcrmse_pt, col_rmse_pt = mcrmse_from_arrays(y_true, y_pred)
    per_target = {}
    for k, name in enumerate(target_names):
        yt = y_true[:, :, k].ravel()
        yp = y_pred[:, :, k].ravel()
        r_p = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0
        r_s = float(spearmanr(yt, yp)[0]) if np.std(yp) > 1e-12 else 0.0
        per_target[name] = {
            "rmse": float(col_rmse_pt[k]),
            "pearson_r": r_p,
            "spearman_rho": r_s,
        }

    # Fast vectorized sequence-level bootstrap for MCRMSE & per-target RMSE
    # Precompute per-sequence MSE per target: shape (n_seq, n_targets)
    seq_mse = np.mean((y_true - y_pred) ** 2, axis=1)  # (n_seq, n_targets)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_seq, size=(n_boot, n_seq))

    # Mean MSE per bootstrap draw: (n_boot, n_targets)
    boot_col_rmse = np.sqrt(seq_mse[boot_idx].mean(axis=1))
    boot_mcrmse = boot_col_rmse.mean(axis=1)

    mcrmse_ci = [
        float(np.percentile(boot_mcrmse, 2.5)),
        float(np.percentile(boot_mcrmse, 97.5)),
    ]

    # Sequence-clustered bootstrap for Pearson r & Spearman rho (1,000 draws for Spearman
    # or exact 5,000 draws for Pearson via precomputed per-sequence sufficient statistics!)
    # Sufficient stats per sequence per target: sum_x, sum_y, sum_x2, sum_y2, sum_xy
    sum_x = y_true.sum(axis=1)  # (n_seq, K)
    sum_y = y_pred.sum(axis=1)
    sum_x2 = (y_true ** 2).sum(axis=1)
    sum_y2 = (y_pred ** 2).sum(axis=1)
    sum_xy = (y_true * y_pred).sum(axis=1)
    tot_n = float(n_seq * seq_len)

    # Also compute per-sequence Spearman rho for every sequence (allows exact 5,000-bootstrap
    # on mean per-sequence Spearman rho!)
    seq_spearman = np.zeros((n_seq, n_targets), dtype=np.float64)
    for k in range(n_targets):
        for i in range(n_seq):
            yt_i = y_true[i, :, k]
            yp_i = y_pred[i, :, k]
            if np.std(yp_i) > 1e-12 and np.std(yt_i) > 1e-12:
                seq_spearman[i, k] = spearmanr(yt_i, yp_i)[0]
            else:
                seq_spearman[i, k] = 0.0

    for k, name in enumerate(target_names):
        per_target[name]["rmse_ci95"] = [
            float(np.percentile(boot_col_rmse[:, k], 2.5)),
            float(np.percentile(boot_col_rmse[:, k], 97.5)),
        ]
        # Exact 5,000-bootstrap pooled Pearson r using sufficient statistics
        bx = sum_x[:, k][boot_idx].sum(axis=1)
        by = sum_y[:, k][boot_idx].sum(axis=1)
        bx2 = sum_x2[:, k][boot_idx].sum(axis=1)
        by2 = sum_y2[:, k][boot_idx].sum(axis=1)
        bxy = sum_xy[:, k][boot_idx].sum(axis=1)
        num = bxy - (bx * by) / tot_n
        den = np.sqrt(np.maximum(bx2 - (bx ** 2) / tot_n, 1e-18) * np.maximum(by2 - (by ** 2) / tot_n, 1e-18))
        br = num / den
        per_target[name]["pearson_r_ci95"] = [
            float(np.percentile(br, 2.5)),
            float(np.percentile(br, 97.5)),
        ]
        # Mean per-sequence Spearman rho + exact 5,000-bootstrap 95% CI
        boot_sp = seq_spearman[:, k][boot_idx].mean(axis=1)
        per_target[name]["mean_seq_spearman"] = float(seq_spearman[:, k].mean())
        per_target[name]["mean_seq_spearman_ci95"] = [
            float(np.percentile(boot_sp, 2.5)),
            float(np.percentile(boot_sp, 97.5)),
        ]

    mean_pearson = float(np.mean([per_target[nm]["pearson_r"] for nm in target_names]))
    mean_spearman = float(np.mean([per_target[nm]["spearman_rho"] for nm in target_names]))
    mean_seq_sp = float(np.mean([per_target[nm]["mean_seq_spearman"] for nm in target_names]))
    boot_mean_seq_sp = seq_spearman[boot_idx].mean(axis=(1, 2))

    return {
        "n_sequences": int(n_seq),
        "seq_scored": int(seq_len),
        "n_boot": int(n_boot),
        "mcrmse": mcrmse_pt,
        "mcrmse_ci95": mcrmse_ci,
        "mean_pearson_r": mean_pearson,
        "mean_spearman_rho": mean_spearman,
        "mean_seq_spearman": mean_seq_sp,
        "mean_seq_spearman_ci95": [
            float(np.percentile(boot_mean_seq_sp, 2.5)),
            float(np.percentile(boot_mean_seq_sp, 97.5)),
        ],
        "per_target": per_target,
    }


def paired_bootstrap_delta_mcrmse(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired sequence-level bootstrap test for Delta-MCRMSE = MCRMSE(model) - MCRMSE(baseline).

    Reports the point difference, 95% percentile bootstrap confidence interval, and
    exact two-sided paired bootstrap p-value `2 * (min(n_ge, n_le) + 1) / (n_boot + 1)`
    (capped at 1.0; minimum resolvable two-sided p = 2 / (n_boot + 1) = 4.0e-4 at n_boot = 5,000).
    """
    n_seq = y_true.shape[0]
    mse_m = np.mean((y_true - pred_model) ** 2, axis=1)
    mse_b = np.mean((y_true - pred_baseline) ** 2, axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_seq, size=(n_boot, n_seq))
    mc_m = np.sqrt(mse_m[idx].mean(axis=1)).mean(axis=1)
    mc_b = np.sqrt(mse_b[idx].mean(axis=1)).mean(axis=1)
    delta = mc_m - mc_b
    pt_delta = float(np.sqrt(mse_m.mean(axis=0)).mean() - np.sqrt(mse_b.mean(axis=0)).mean())
    n_ge = int(np.sum(delta >= 0.0))
    n_le = int(np.sum(delta <= 0.0))
    p_two_sided = float(min(1.0, 2.0 * (min(n_ge, n_le) + 1) / (n_boot + 1)))
    return {
        "delta_mcrmse": pt_delta,
        "ci95_low": float(np.percentile(delta, 2.5)),
        "ci95_high": float(np.percentile(delta, 97.5)),
        "p_value_two_sided": p_two_sided,
        "n_boot": int(n_boot),
        "n_boot_ge_zero": n_ge,
        "n_boot_le_zero": n_le,
    }


def paired_bootstrap_delta_corr_1d(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    """Two-sided paired bootstrap comparison of Pearson r and Spearman rho (model A minus model B)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(pred_a) & np.isfinite(pred_b)
    y_true, pred_a, pred_b = y_true[mask], pred_a[mask], pred_b[mask]
    n = len(y_true)
    r_a, r_b = float(pearsonr(y_true, pred_a)[0]), float(pearsonr(y_true, pred_b)[0])
    s_a, s_b = float(spearmanr(y_true, pred_a)[0]), float(spearmanr(y_true, pred_b)[0])
    rng = np.random.default_rng(seed)
    dr = np.empty(n_boot, dtype=np.float64)
    ds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        if np.std(yt) > 1e-12 and np.std(pa) > 1e-12 and np.std(pb) > 1e-12:
            dr[b] = pearsonr(yt, pa)[0] - pearsonr(yt, pb)[0]
            ds[b] = spearmanr(yt, pa)[0] - spearmanr(yt, pb)[0]
        else:
            dr[b] = 0.0
            ds[b] = 0.0
    p_r = float(min(1.0, 2.0 * (min(int(np.sum(dr >= 0.0)), int(np.sum(dr <= 0.0))) + 1) / (n_boot + 1)))
    p_s = float(min(1.0, 2.0 * (min(int(np.sum(ds >= 0.0)), int(np.sum(ds <= 0.0))) + 1) / (n_boot + 1)))
    return {
        "n": int(n),
        "n_boot": int(n_boot),
        "delta_pearson_r": r_a - r_b,
        "delta_pearson_ci95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
        "p_value_two_sided_pearson": p_r,
        "delta_spearman_rho": s_a - s_b,
        "delta_spearman_ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
        "p_value_two_sided_spearman": p_s,
    }


def bootstrap_corr_1d(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """5,000-bootstrap 95% CIs for Spearman rho and Pearson r on 1D construct-level data."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)
    rho = float(spearmanr(y_true, y_pred)[0])
    r = float(pearsonr(y_true, y_pred)[0])
    rng = np.random.default_rng(seed)
    rhos = np.empty(n_boot, dtype=np.float64)
    rs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            rhos[b] = spearmanr(yt, yp)[0]
            rs[b] = pearsonr(yt, yp)[0]
        else:
            rhos[b] = 0.0
            rs[b] = 0.0
    return {
        "n": int(n),
        "spearman_rho": rho,
        "spearman_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
        "pearson_r": r,
        "pearson_ci95": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
    }
