"""Exact 5'->3' Co-Transcriptional Folding Physics & Multi-Temperature Equilibrium
Feature Extractor for ThermoRNA v4.

Zero labels, 100% deterministic, strictly sequence-only:
  - Uses `thermorna_rs` exact Turner-2004 partition functions at 24C, 37C, 50C for
    full-sequence equilibrium thermodynamics (36 channels + sparse BPPs + mechanistic
    hydrolysis profiles).
  - Simulates 5'->3' nascent RNA elongation via sequential growing-prefix partition
    functions at 37C (physical nascent horizon W_cotx=150 nt, elongation step dL=30 nt,
    active trailing window W_active=320 nt for O(L) linear scaling on kilobase mRNAs
    while matching exact full-prefix folding on all L <= 320 nt RNAs).
  - Applies a parameter-free physical kinetic-ratchet transition law
    alpha_k(i) = exp(-gamma * p_deep(i; L_k)) (gamma = 3.0) to capture 5'-stem lock-in
    and kinetic trapping against late-emerging 3' competing helices.
  - Emits 16 length-equivariant 5'->3' co-transcriptional node channels, 4 base x
    kinetic-trap interaction channels, and a sparse 2D co-transcriptional BPP matrix
    P_cotx(i, j) whose difference P_cotx - P_eq37 highlights kinetically rewired stems.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import thermorna_rs

BASE_TO_IDX: Dict[str, int] = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}

COTX_FEATURE_NAMES: Tuple[str, ...] = (
    "p_unp_cotx_early",
    "p_unp_cotx_mid",
    "p_unp_cotx_mean",
    "p_unp_cotx_ratchet",
    "trap_abs_ratchet",
    "trap_signed_ratchet",
    "trap_abs_early",
    "trap_signed_early",
    "p_deep_cotx_max",
    "p_deep_cotx_ratchet",
    "entropy_cotx_mean",
    "delta_entropy_cotx_eq",
    "asym_5p_3p_eq37",
    "asym_5p_3p_cotx_early",
    "upstream_lock_shift",
    "cotx_switching_tv",
)

NUM_COTX_FEATURES: int = len(COTX_FEATURE_NAMES)


def normalize_rna(seq: str) -> str:
    return str(seq).strip().upper().replace("T", "U")


def encode_sequence_chemistry(seq: str) -> Tuple[np.ndarray, np.ndarray]:
    """Encode nucleotide one-hot (L, 4) and 3'/5' dinucleotide one-hot (L, 32)."""
    seq = normalize_rna(seq)
    n = len(seq)
    b_idx = np.array([BASE_TO_IDX.get(c, 0) for c in seq], dtype=np.int64)
    one_hot = np.zeros((n, 4), dtype=np.float32)
    one_hot[np.arange(n), b_idx] = 1.0

    dinuc = np.zeros((n, 32), dtype=np.float32)
    if n > 1:
        idx3 = b_idx[:-1] * 4 + b_idx[1:]
        dinuc[np.arange(n - 1), idx3] = 1.0
        idx5 = 16 + b_idx[:-1] * 4 + b_idx[1:]
        dinuc[np.arange(1, n), idx5] = 1.0
    return one_hot, dinuc


def compute_cotx_single(
    seq: str,
    thermo_eq: np.ndarray,
    bpp_eq37: List[Tuple[int, int, float]],
    step_nt: int = 30,
    min_prefix: int = 45,
    cotx_max_span: int = 150,
    active_window: int = 320,
    ratchet_gamma: float = 3.0,
    bpp_cutoff: float = 2e-3,
    temp_c: float = 37.0,
) -> Tuple[np.ndarray, List[Tuple[int, int, float]]]:
    """Compute exact deterministic 5'->3' co-transcriptional folding features for one RNA.

    Args:
        seq: RNA sequence (A/C/G/U).
        thermo_eq: (L, 36) equilibrium multi-temperature features from `thermorna_rs`.
        bpp_eq37: sparse (i, j, p_ij) equilibrium 37C base-pair probabilities.
        step_nt: elongation step size in nucleotides.
        min_prefix: shortest nascent prefix folded.
        cotx_max_span: maximum pairing span during co-transcriptional folding (nt).
        active_window: nascent trailing window width (exact full prefix when L_k <= active_window).
        ratchet_gamma: dimensionless lock-in barrier strength for deep-stem kinetic trapping.
        bpp_cutoff: sparse cutoff for nascent BPP tracking.
        temp_c: co-transcriptional folding temperature (37.0 C).

    Returns:
        cotx_feats: (L, 16) float32 deterministic co-transcriptional physics features.
        bpp_cotx: sparse list of (i, j, p_ij) kinetic-ratchet co-transcriptional BPP entries.
    """
    seq = normalize_rna(seq)
    L = len(seq)
    if thermo_eq.shape[0] != L:
        raise ValueError(f"thermo_eq length mismatch: {thermo_eq.shape[0]} vs seq len {L}")

    p_unp_eq37 = thermo_eq[:, 12].astype(np.float64)
    p_deep_eq37 = thermo_eq[:, 18].astype(np.float64)
    ent_eq37 = thermo_eq[:, 20].astype(np.float64)
    p5p_eq37 = thermo_eq[:, 22].astype(np.float64)
    p3p_eq37 = thermo_eq[:, 23].astype(np.float64)

    # Build growing 5'->3' prefix lengths L_1 < L_2 < ... < L
    if L <= min_prefix:
        prefix_lens: List[int] = [L]
    else:
        prefix_lens = list(range(min_prefix, L, step_nt))
        if not prefix_lens or prefix_lens[-1] != L:
            prefix_lens.append(L)

    # Per-nucleotide accumulators
    early_set = np.zeros(L, dtype=bool)
    mid_set = np.zeros(L, dtype=bool)
    p_unp_early = np.copy(p_unp_eq37)
    p_unp_mid = np.copy(p_unp_eq37)
    p5p_early = np.copy(p5p_eq37)
    p3p_early = np.copy(p3p_eq37)

    p_unp_sum = np.zeros(L, dtype=np.float64)
    ent_sum = np.zeros(L, dtype=np.float64)
    obs_cnt = np.zeros(L, dtype=np.int32)

    p_deep_max = np.zeros(L, dtype=np.float64)
    p_unp_ratchet = np.copy(p_unp_eq37)
    p_deep_ratchet = np.copy(p_deep_eq37)
    ratchet_init = np.zeros(L, dtype=bool)
    prev_p_unp = np.zeros(L, dtype=np.float64)
    prev_p_deep = np.zeros(L, dtype=np.float64)
    tv_sum = np.zeros(L, dtype=np.float64)
    tv_cnt = np.zeros(L, dtype=np.int32)

    # Sparse kinetic-ratchet 2D BPP accumulator
    bpp_ratchet: Dict[Tuple[int, int], float] = {}

    for lk in prefix_lens:
        if lk == L and L <= active_window:
            # Exact final equilibrium step already available!
            win_start = 0
            upd_start = 0
            sub_unp = p_unp_eq37
            sub_deep = p_deep_eq37
            sub_ent = ent_eq37
            sub_5p = p5p_eq37
            sub_3p = p3p_eq37
            sub_bpp = bpp_eq37
        else:
            win_start = max(0, lk - active_window)
            # Only update positions inside the unbuffered-artifact-free nascent zone:
            # when win_start == 0 (full prefix), every position [0, lk) is exact;
            # when win_start > 0, positions [win_start + cotx_max_span, lk) have a full
            # cotx_max_span upstream buffer, while positions < win_start + cotx_max_span
            # retain their already-locked co-transcriptional state.
            upd_start = 0 if win_start == 0 else (win_start + cotx_max_span)
            sub_seq = seq[win_start:lk]
            res = thermorna_rs.fold_partition_py(
                sub_seq, temp_c, cotx_max_span, bpp_cutoff, False
            )
            sub_unp = np.asarray(res["p_unpaired"], dtype=np.float64)
            sub_deep = np.asarray(res["p_paired_deep"], dtype=np.float64)
            sub_ent = np.asarray(res["entropy"], dtype=np.float64)
            sub_5p = np.asarray(res["p_pair_5p"], dtype=np.float64)
            sub_3p = np.asarray(res["p_pair_3p"], dtype=np.float64)
            sub_bpp = res["bpp_sparse"]

        local_s = upd_start - win_start
        u_slice = sub_unp[local_s:]
        d_slice = sub_deep[local_s:]
        e_slice = sub_ent[local_s:]
        p5_slice = sub_5p[local_s:]
        p3_slice = sub_3p[local_s:]

        idx = np.arange(upd_start, lk)
        overhang = lk - idx  # how many nt have emerged from polymerase past position i

        # Early nascent capture (first step with >= 18 nt overhang, or final step)
        m_early = (~early_set[idx]) & ((overhang >= 18) | (lk == L))
        if np.any(m_early):
            gi = idx[m_early]
            p_unp_early[gi] = u_slice[m_early]
            p5p_early[gi] = p5_slice[m_early]
            p3p_early[gi] = p3_slice[m_early]
            early_set[gi] = True

        # Mid nascent capture (first step with >= 55 nt overhang, or final step)
        m_mid = (~mid_set[idx]) & ((overhang >= 55) | (lk == L))
        if np.any(m_mid):
            gi = idx[m_mid]
            p_unp_mid[gi] = u_slice[m_mid]
            mid_set[gi] = True

        # Trajectory accumulators
        p_unp_sum[idx] += u_slice
        ent_sum[idx] += e_slice
        obs_cnt[idx] += 1
        p_deep_max[idx] = np.maximum(p_deep_max[idx], d_slice)

        # Kinetic ratchet update + total variation switching rate
        already = ratchet_init[idx]
        first_seen = ~already
        if np.any(first_seen):
            gi = idx[first_seen]
            p_unp_ratchet[gi] = u_slice[first_seen]
            p_deep_ratchet[gi] = d_slice[first_seen]
            prev_p_unp[gi] = u_slice[first_seen]
            prev_p_deep[gi] = d_slice[first_seen]
            ratchet_init[gi] = True
        if np.any(already):
            gi = idx[already]
            u_cur = u_slice[already]
            d_cur = d_slice[already]
            alpha = np.exp(-ratchet_gamma * np.clip(prev_p_deep[gi], 0.0, 1.0))
            p_unp_ratchet[gi] = (1.0 - alpha) * p_unp_ratchet[gi] + alpha * u_cur
            p_deep_ratchet[gi] = (1.0 - alpha) * p_deep_ratchet[gi] + alpha * d_cur
            tv_sum[gi] += np.abs(u_cur - prev_p_unp[gi])
            tv_cnt[gi] += 1
            prev_p_unp[gi] = u_cur
            prev_p_deep[gi] = d_cur

        # Update sparse 2D kinetic-ratchet BPP for pairs in the active nascent zone
        step_pairs: Dict[Tuple[int, int], float] = {}
        for i_loc, j_loc, p_val in sub_bpp:
            gi = int(i_loc) + win_start
            gj = int(j_loc) + win_start
            if gi >= upd_start and gj < lk and p_val >= bpp_cutoff:
                if gi > gj:
                    gi, gj = gj, gi
                step_pairs[(gi, gj)] = float(p_val)

        # Decay existing active pairs not reinforced, and blend newly active pairs
        active_keys = [k for k in bpp_ratchet.keys() if k[0] >= upd_start and k[1] < lk]
        all_keys = set(active_keys) | set(step_pairs.keys())
        for pair in all_keys:
            gi, gj = pair
            p_new = step_pairs.get(pair, 0.0)
            p_old = bpp_ratchet.get(pair)
            if p_old is None:
                if p_new >= bpp_cutoff:
                    bpp_ratchet[pair] = p_new
            else:
                lock = max(float(prev_p_deep[gi]), float(prev_p_deep[gj]))
                alpha_p = math.exp(-ratchet_gamma * max(0.0, min(1.0, lock)))
                blended = (1.0 - alpha_p) * p_old + alpha_p * p_new
                if blended >= bpp_cutoff * 0.5:
                    bpp_ratchet[pair] = blended
                else:
                    del bpp_ratchet[pair]

    denom = np.maximum(obs_cnt, 1).astype(np.float64)
    p_unp_mean = p_unp_sum / denom
    ent_mean = ent_sum / denom
    tv_mean = tv_sum / np.maximum(tv_cnt, 1).astype(np.float64)

    # Assemble 16 exact deterministic 5'->3' co-transcriptional features
    cotx = np.zeros((L, NUM_COTX_FEATURES), dtype=np.float32)
    cotx[:, 0] = p_unp_early
    cotx[:, 1] = p_unp_mid
    cotx[:, 2] = p_unp_mean
    cotx[:, 3] = p_unp_ratchet
    cotx[:, 4] = np.abs(p_unp_ratchet - p_unp_eq37)
    cotx[:, 5] = p_unp_ratchet - p_unp_eq37
    cotx[:, 6] = np.abs(p_unp_early - p_unp_eq37)
    cotx[:, 7] = p_unp_early - p_unp_eq37
    cotx[:, 8] = p_deep_max
    cotx[:, 9] = p_deep_ratchet
    cotx[:, 10] = ent_mean
    cotx[:, 11] = ent_mean - ent_eq37
    cotx[:, 12] = p5p_eq37 - p3p_eq37
    cotx[:, 13] = p5p_early - p3p_early
    cotx[:, 14] = p5p_early - p5p_eq37
    cotx[:, 15] = tv_mean

    if not np.all(np.isfinite(cotx)):
        raise ValueError("Non-finite co-transcriptional feature detected")

    bpp_cotx_list = [
        (int(i), int(j), float(p))
        for (i, j), p in bpp_ratchet.items()
        if p >= bpp_cutoff
    ]
    bpp_cotx_list.sort()
    return cotx, bpp_cotx_list


def _worker_extract_chunk(
    args: Tuple[List[str], int, float, int, int, int, bool]
) -> Dict[str, object]:
    seqs, eq_max_span, bpp_cutoff, step_nt, cotx_max_span, active_window, include_cotx = args
    raw = thermorna_rs.extract_batch_multitemp_py(seqs, eq_max_span, bpp_cutoff, 1)
    thermo_list: List[np.ndarray] = []
    bpp_24: List[List[Tuple[int, int, float]]] = []
    bpp_37: List[List[Tuple[int, int, float]]] = []
    bpp_50: List[List[Tuple[int, int, float]]] = []
    hyd_24: List[np.ndarray] = []
    hyd_37: List[np.ndarray] = []
    hyd_50: List[np.ndarray] = []
    cotx_list: List[Optional[np.ndarray]] = []
    bpp_cotx_list: List[List[Tuple[int, int, float]]] = []
    max_cons = 0.0

    for seq, rec in zip(seqs, raw):
        L = int(rec["length"])
        C = int(rec["num_features"])
        th = np.asarray(rec["features"], dtype=np.float32).reshape(L, C)
        b24 = rec["bpp_24"]
        b37 = rec["bpp_37"]
        b50 = rec["bpp_50"]
        thermo_list.append(th)
        bpp_24.append(b24)
        bpp_37.append(b37)
        bpp_50.append(b50)
        hyd_24.append(np.asarray(rec["hyd_24"], dtype=np.float32))
        hyd_37.append(np.asarray(rec["hyd_37"], dtype=np.float32))
        hyd_50.append(np.asarray(rec["hyd_50"], dtype=np.float32))
        max_cons = max(max_cons, float(rec["max_conservation_error_37"]))
        if include_cotx:
            cx, bcx = compute_cotx_single(
                seq=seq,
                thermo_eq=th,
                bpp_eq37=b37,
                step_nt=step_nt,
                cotx_max_span=cotx_max_span,
                active_window=active_window,
            )
            cotx_list.append(cx)
            bpp_cotx_list.append(bcx)
        else:
            cotx_list.append(None)
            bpp_cotx_list.append([])

    return {
        "thermo": thermo_list,
        "bpp_24": bpp_24,
        "bpp_37": bpp_37,
        "bpp_50": bpp_50,
        "hyd_24": hyd_24,
        "hyd_37": hyd_37,
        "hyd_50": hyd_50,
        "cotx": cotx_list,
        "bpp_cotx": bpp_cotx_list,
        "max_conservation_error": max_cons,
    }


def extract_dataset_eq_and_cotx(
    seqs: List[str],
    eq_max_span: int = 0,
    bpp_cutoff: float = 1e-3,
    step_nt: int = 30,
    cotx_max_span: int = 150,
    active_window: int = 320,
    include_cotx: bool = True,
    num_workers: int = 4,
    chunk_size: int = 64,
) -> Dict[str, object]:
    """Parallel multi-process extraction of 3-temp equilibrium + 5'->3' Co-Tx features."""
    norm_seqs = [normalize_rna(s) for s in seqs]
    n = len(norm_seqs)
    if n == 0:
        return {
            "thermo": [],
            "bpp_24": [],
            "bpp_37": [],
            "bpp_50": [],
            "hyd_24": [],
            "hyd_37": [],
            "hyd_50": [],
            "cotx": [],
            "bpp_cotx": [],
            "max_conservation_error": 0.0,
        }

    workers = max(1, int(num_workers))
    if workers == 1 or n < 16:
        return _worker_extract_chunk(
            (norm_seqs, eq_max_span, bpp_cutoff, step_nt, cotx_max_span, active_window, include_cotx)
        )

    eff_chunk = max(1, min(chunk_size, (n + workers * 2 - 1) // (workers * 2)))
    chunks = [
        (
            norm_seqs[i : i + eff_chunk],
            eq_max_span,
            bpp_cutoff,
            step_nt,
            cotx_max_span,
            active_window,
            include_cotx,
        )
        for i in range(0, n, eff_chunk)
    ]

    merged: Dict[str, object] = {
        "thermo": [],
        "bpp_24": [],
        "bpp_37": [],
        "bpp_50": [],
        "hyd_24": [],
        "hyd_37": [],
        "hyd_50": [],
        "cotx": [],
        "bpp_cotx": [],
        "max_conservation_error": 0.0,
    }
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_extract_chunk, chunks):
            for k in (
                "thermo",
                "bpp_24",
                "bpp_37",
                "bpp_50",
                "hyd_24",
                "hyd_37",
                "hyd_50",
                "cotx",
                "bpp_cotx",
            ):
                merged[k].extend(res[k])  # type: ignore[union-attr]
            merged["max_conservation_error"] = max(
                float(merged["max_conservation_error"]),
                float(res["max_conservation_error"]),
            )
    return merged


def build_v4_node_features(
    seq: str,
    thermo: np.ndarray,
    cotx: Optional[np.ndarray] = None,
    use_cotx: bool = True,
) -> np.ndarray:
    """Build length-equivariant per-nucleotide node tensor.

    - `use_cotx=False`: (L, 100) matching v3 equilibrium biophysical node features.
    - `use_cotx=True`:  (L, 120) adding 16 exact 5'->3' co-transcriptional channels +
                        4 base x trap_signed_ratchet interaction terms.
    """
    one_hot, dinuc = encode_sequence_chemistry(seq)
    n = len(seq)
    key_states = thermo[:, [0, 1, 2, 3, 4, 5, 24]]
    inter = (one_hot[:, :, None] * key_states[:, None, :]).reshape(n, 28)
    base_feats = np.concatenate([one_hot, dinuc, thermo, inter], axis=1).astype(np.float32)
    if not use_cotx:
        return base_feats
    if cotx is None:
        raise ValueError("cotx array is required when use_cotx=True")
    trap_signed = cotx[:, 5:6]  # p_unp_ratchet - p_unp_eq37
    base_x_trap = (one_hot * trap_signed).astype(np.float32)
    return np.concatenate([base_feats, cotx.astype(np.float32), base_x_trap], axis=1).astype(np.float32)


def build_v4_pair_tensors(
    length: int,
    bpp_24: List[Tuple[int, int, float]],
    bpp_37: List[Tuple[int, int, float]],
    bpp_50: List[Tuple[int, int, float]],
    bpp_cotx: Optional[List[Tuple[int, int, float]]] = None,
    use_cotx: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build multi-temperature (+ co-transcriptional) BPP matrices and 2D pair bias tensor.

    - `use_cotx=False`: bpp (3, L, L), pair_feat (L, L, 8)
    - `use_cotx=True`:  bpp (4, L, L), pair_feat (L, L, 10) adding P_cotx & (P_cotx - P37)
    """
    n_bpp = 4 if use_cotx else 3
    bpp = np.zeros((n_bpp, length, length), dtype=np.float32)
    sparse_list = [bpp_24, bpp_37, bpp_50]
    if use_cotx:
        sparse_list.append(bpp_cotx if bpp_cotx is not None else [])
    for ch, sparse in enumerate(sparse_list):
        for i, j, p in sparse:
            if 0 <= i < length and 0 <= j < length:
                bpp[ch, i, j] = p
                bpp[ch, j, i] = p

    pair_dim = 10 if use_cotx else 8
    pair_feat = np.zeros((length, length, pair_dim), dtype=np.float32)
    pair_feat[:, :, 0] = bpp[0]
    pair_feat[:, :, 1] = bpp[1]
    pair_feat[:, :, 2] = bpp[2]
    pair_feat[:, :, 3] = bpp[0] - bpp[2]

    p37 = bpp[1]
    stack_nbr = np.zeros((length, length), dtype=np.float32)
    if length > 1:
        stack_nbr[1:, :-1] += p37[:-1, 1:]
        stack_nbr[:-1, 1:] += p37[1:, :-1]
    pair_feat[:, :, 4] = np.clip(stack_nbr, 0.0, 2.0) * 0.5

    idx = np.arange(length, dtype=np.float32)
    dist = idx[None, :] - idx[:, None]
    pair_feat[:, :, 5] = np.clip(dist / 32.0, -1.0, 1.0)
    pair_feat[:, :, 6] = np.exp(-np.abs(dist) / 8.0)
    pair_feat[:, :, 7] = np.exp(-np.abs(dist) / 32.0)

    if use_cotx:
        pair_feat[:, :, 8] = bpp[3]
        pair_feat[:, :, 9] = bpp[3] - bpp[1]  # 2D co-tx kinetic-trap rewiring!

    return bpp, pair_feat


def build_local_assay_features(
    seq: str, thermo: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build local assay-chemistry features & biophysical gauge indices matching v3."""
    seq = normalize_rna(seq)
    n = len(seq)
    one_hot, dinuc = encode_sequence_chemistry(seq)
    b_idx = [BASE_TO_IDX.get(c, 0) for c in seq]
    dinuc3 = np.array(
        [b_idx[j] * 4 + (b_idx[j + 1] if j + 1 < n else 0) for j in range(n)],
        dtype=np.int64,
    )
    dinuc5 = np.array(
        [(b_idx[j - 1] if j > 0 else 0) * 4 + b_idx[j] for j in range(n)],
        dtype=np.int64,
    )
    states_37 = thermo[:, 13:20]
    p_next = np.zeros((n, 3), dtype=np.float32)
    p_prev = np.zeros((n, 3), dtype=np.float32)
    if n > 1:
        p_next[:-1, :] = thermo[1:, [0, 12, 24]]
        p_prev[1:, :] = thermo[:-1, [0, 12, 24]]
    lag_diff_50 = (p_next[:, 2] - p_prev[:, 2]).astype(np.float32)
    base_x_s37 = (one_hot[:, :, None] * states_37[:, None, :]).reshape(n, 28)
    local_chem = np.concatenate(
        [one_hot, dinuc, states_37, p_next, p_prev, base_x_s37], axis=1
    ).astype(np.float32)
    return dinuc3, dinuc5, thermo[:, 13:18].astype(np.float32), lag_diff_50, local_chem


def build_v4_tabular_features(
    seq: str,
    thermo: np.ndarray,
    cotx: Optional[np.ndarray] = None,
    use_cotx: bool = True,
    window: int = 4,
) -> np.ndarray:
    """Interpretable local biophysical + 5'->3' co-transcriptional design matrix for HistGBDT/Ridge."""
    one_hot, dinuc = encode_sequence_chemistry(seq)
    n = len(seq)
    states_24 = thermo[:, [1, 2, 3, 4, 5, 6, 7, 8]]
    states_50 = thermo[:, [24, 25, 26, 27, 28, 29, 30, 32]]
    b_x_s24 = (one_hot[:, :, None] * states_24[:, None, :]).reshape(n, 32)
    b_x_s50 = (one_hot[:, :, None] * states_50[:, None, :]).reshape(n, 32)
    d3 = dinuc[:, :16]
    d3_x_u24 = d3 * thermo[:, 0:1]
    d3_x_u50 = d3 * thermo[:, 24:25]
    d5 = dinuc[:, 16:32]
    d5_x_u24 = d5 * thermo[:, 0:1]
    d5_x_u50 = d5 * thermo[:, 24:25]

    compact = np.concatenate(
        [one_hot, thermo[:, [0, 1, 2, 3, 4, 5, 6, 8, 24, 26, 30, 32]]], axis=1
    )
    pad = np.zeros((window, compact.shape[1]), dtype=np.float32)
    padded = np.vstack([pad, compact, pad])
    win_feats = np.empty((n, (2 * window + 1) * compact.shape[1]), dtype=np.float32)
    for i in range(n):
        win_feats[i] = padded[i : i + 2 * window + 1].ravel()

    parts = [thermo, b_x_s24, b_x_s50, d3_x_u24, d3_x_u50, d5_x_u24, d5_x_u50, win_feats]
    if use_cotx:
        if cotx is None:
            raise ValueError("cotx required when use_cotx=True")
        # Direct Co-Tx channels + base/dinuc x ratchet interactions + +/-2 local Co-Tx context
        b_x_ratchet = one_hot * cotx[:, 3:4]
        b_x_trap = one_hot * cotx[:, 5:6]
        d3_x_ratchet = d3 * cotx[:, 3:4]
        cotx_compact = cotx[:, [0, 3, 4, 5, 8, 12, 14, 15]]  # 8 key channels
        w2 = 2
        cpad = np.zeros((w2, cotx_compact.shape[1]), dtype=np.float32)
        cpadded = np.vstack([cpad, cotx_compact, cpad])
        cwin = np.empty((n, (2 * w2 + 1) * cotx_compact.shape[1]), dtype=np.float32)
        for i in range(n):
            cwin[i] = cpadded[i : i + 2 * w2 + 1].ravel()
        parts.extend([cotx.astype(np.float32), b_x_ratchet, b_x_trap, d3_x_ratchet, cwin])

    return np.concatenate(parts, axis=1).astype(np.float32)
