"""Biophysical feature extraction bridging the Rust Turner-2004 partition engine,
official DegScore 2.1 loop encoding, and ThermoRNA Physics / Hybrid models.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import thermorna_rs

from thermorna.data import RAW_DATA_DIR

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}
LOOP_CHARS = ["H", "E", "I", "M", "B", "S"]


def assign_bprna_loop_types(dbn: str) -> str:
    """Assign exact bpRNA loop types (H, E, I, M, B, S) to a dot-bracket secondary structure.

    Matches Stanford DegScore (`assign_loop_type.py`) exactly.
    """
    n = len(dbn)
    stack: List[int] = []
    partner = [-1] * n
    for i, ch in enumerate(dbn):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            j = stack.pop()
            partner[j] = i
            partner[i] = j

    loops = ["S" if ch != "." else "u" for ch in dbn]
    while "u" in loops:
        s = "".join(loops)
        m = re.search(r"u+", s)
        if m is None:
            raise AssertionError("Expected unpaired nucleotide run while assigning bpRNA loop types")
        start, end = m.start(), m.end()
        n_open = dbn[:start].count("(") - dbn[:start].count(")")
        if n_open == 0:
            for k in range(start, end):
                loops[k] = "E"
        else:
            last_p = partner[start - 1]
            next_p = partner[end]
            if last_p == end:
                for k in range(start, end):
                    loops[k] = "H"
            elif last_p - 1 == next_p:
                for k in range(start, end):
                    loops[k] = "B"
            elif dbn[start - 1] == ")" and dbn[end] == "(":
                for k in range(start, end):
                    loops[k] = "M"
            else:
                if dbn[next_p + 1 : last_p] == "." * (last_p - next_p - 1):
                    for k in range(start, end):
                        loops[k] = "I"
                    for k in range(next_p + 1, last_p):
                        loops[k] = "I"
                else:
                    for k in range(start, end):
                        loops[k] = "M"
    return "".join(loops)


def load_degscore21_coeffs(raw_dir: Path = RAW_DATA_DIR) -> np.ndarray:
    """Load exact official DegScore 2.1 ridge coefficients (250 weights, window=12)."""
    path = raw_dir / "DegScore2.1_coeffs.txt"
    vals = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        vals.append(float(line.split(",")[1].strip()))
    arr = np.asarray(vals, dtype=np.float64)
    if arr.shape != (250,):
        raise AssertionError(f"Expected 250 DegScore coeffs, got {arr.shape}")
    return arr


def encode_degscore_window(seq: str, loop_str: str, window: int = 12) -> np.ndarray:
    """Exact DegScore 2.1 feature encoding: (L, 250) windowed A/U/G/C + H/E/I/M/B/S."""
    seq = seq.upper().replace("T", "U")
    n = len(seq)
    base_order = {"A": 0, "U": 1, "G": 2, "C": 3}
    loop_order = {"H": 4, "E": 5, "I": 6, "M": 7, "B": 8, "S": 9}
    arr = np.zeros((n, 10), dtype=np.float32)
    for i in range(n):
        b = base_order.get(seq[i])
        if b is not None:
            arr[i, b] = 1.0
        lp = loop_order.get(loop_str[i])
        if lp is not None:
            arr[i, lp] = 1.0
    pad = np.zeros((window, 10), dtype=np.float32)
    padded = np.vstack([pad, arr, pad])
    out = np.empty((n, (2 * window + 1) * 10), dtype=np.float32)
    for i in range(n):
        out[i] = padded[i : i + 2 * window + 1].ravel()
    return out


def _vienna_worker_chunk(args: Tuple[List[str], float]) -> Tuple[List[str], List[np.ndarray]]:
    import RNA

    seqs_chunk, temp_c = args
    mfe_structs: List[str] = []
    punp_list: List[np.ndarray] = []
    for s in seqs_chunk:
        md = RNA.md()
        md.temperature = temp_c
        md.dangles = 2
        fc = RNA.fold_compound(s, md)
        ss, mfe_dg = fc.mfe()
        fc.exp_params_rescale(mfe_dg)
        fc.pf()
        bpp = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
        p_unp = np.clip(1.0 - (bpp + bpp.T).sum(axis=1), 0.0, 1.0).astype(np.float32)
        mfe_structs.append(ss)
        punp_list.append(p_unp)
    return mfe_structs, punp_list


def compute_vienna_mfe_and_aup(
    seqs: List[str], temp_c: float = 37.0, num_workers: int = 4
) -> Tuple[List[str], List[np.ndarray]]:
    """Compute exact ViennaRNA 2.8.0 MFE structure and 37C p_unpaired vectors (<=4 workers)."""
    workers = max(1, min(num_workers, 4))
    if workers == 1 or len(seqs) < 32:
        return _vienna_worker_chunk((seqs, temp_c))
    n = len(seqs)
    chunk_sz = (n + workers - 1) // workers
    chunks = [(seqs[i : i + chunk_sz], temp_c) for i in range(0, n, chunk_sz)]
    mfe_all: List[str] = []
    punp_all: List[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for ms, ps in ex.map(_vienna_worker_chunk, chunks):
            mfe_all.extend(ms)
            punp_all.extend(ps)
    return mfe_all, punp_all


def extract_rust_multitemp_dataset(
    seqs: List[str],
    max_span: int = 0,
    bpp_cutoff: float = 1e-3,
    num_threads: int = 4,
) -> Dict[str, object]:
    """Run our 4-thread Rust Turner-2004 partition engine across a batch of sequences.

    Returns per-sequence:
      - `thermo`: list of (L, 36) float32 multi-temp exact 7-state Boltzmann arrays
      - `bpp_24`, `bpp_37`, `bpp_50`: sparse (i, j, p_ij) lists
      - `hyd_24`, `hyd_37`, `hyd_50`: fixed a priori, zero-training mechanistic hydrolysis profiles
      - `aup_24`, `aup_37`, `aup_50`, `ensemble_dg_37`, `max_cons_err`
    """
    raw = thermorna_rs.extract_batch_multitemp_py(seqs, max_span, bpp_cutoff, min(num_threads, 4))
    thermo_list = []
    bpp_24, bpp_37, bpp_50 = [], [], []
    hyd_24, hyd_37, hyd_50 = [], [], []
    aup_24, aup_37, aup_50 = [], [], []
    dg_37 = []
    max_cons = 0.0
    for rec in raw:
        L = int(rec["length"])
        C = int(rec["num_features"])
        thermo_list.append(np.asarray(rec["features"], dtype=np.float32).reshape(L, C))
        bpp_24.append(rec["bpp_24"])
        bpp_37.append(rec["bpp_37"])
        bpp_50.append(rec["bpp_50"])
        hyd_24.append(np.asarray(rec["hyd_24"], dtype=np.float32))
        hyd_37.append(np.asarray(rec["hyd_37"], dtype=np.float32))
        hyd_50.append(np.asarray(rec["hyd_50"], dtype=np.float32))
        aup_24.append(float(rec["aup_24"]))
        aup_37.append(float(rec["aup_37"]))
        aup_50.append(float(rec["aup_50"]))
        dg_37.append(float(rec["ensemble_dg_37"]))
        max_cons = max(max_cons, float(rec["max_conservation_error_37"]))
    return {
        "thermo": thermo_list,
        "bpp_24": bpp_24,
        "bpp_37": bpp_37,
        "bpp_50": bpp_50,
        "hyd_24": hyd_24,
        "hyd_37": hyd_37,
        "hyd_50": hyd_50,
        "aup_24": np.asarray(aup_24, dtype=np.float64),
        "aup_37": np.asarray(aup_37, dtype=np.float64),
        "aup_50": np.asarray(aup_50, dtype=np.float64),
        "ensemble_dg_37": np.asarray(dg_37, dtype=np.float64),
        "max_conservation_error": max_cons,
    }


def encode_sequence_chemistry(seq: str) -> Tuple[np.ndarray, np.ndarray]:
    """Encode nucleotide one-hot (L, 4) and 3'/5' dinucleotide one-hot (L, 32)."""
    seq = seq.upper().replace("T", "U")
    n = len(seq)
    b_idx = np.array([BASE_TO_IDX.get(c, 0) for c in seq], dtype=np.int64)
    one_hot = np.zeros((n, 4), dtype=np.float32)
    one_hot[np.arange(n), b_idx] = 1.0

    dinuc = np.zeros((n, 32), dtype=np.float32)
    # 3'-dinucleotide (b_i, b_{i+1}) -> channels 0..15 (governs i -> i+1 phosphodiester cleavage!)
    for i in range(n - 1):
        dinuc[i, b_idx[i] * 4 + b_idx[i + 1]] = 1.0
    # 5'-dinucleotide (b_{i-1}, b_i) -> channels 16..31
    for i in range(1, n):
        dinuc[i, 16 + b_idx[i - 1] * 4 + b_idx[i]] = 1.0
    return one_hot, dinuc


def build_biophysical_node_features(seq: str, thermo: np.ndarray) -> np.ndarray:
    """Build rich length-equivariant per-nucleotide biophysical tensor (L, 100).

    Channels:
      0..3   : nucleotide one-hot (A, C, G, U)
      4..35  : 3' & 5' dinucleotide step one-hot (16 + 16; captures UA/CA inline-attack hotspots)
      36..71 : 36 exact Rust multi-temperature (24C, 37C, 50C) 7-state Boltzmann loop features
      72..99 : explicit base x conformational-state biophysical interaction terms (4 bases x 7 states at 24C/50C)
    """
    one_hot, dinuc = encode_sequence_chemistry(seq)
    n = len(seq)
    # 7 key conformational probabilities (24C loop states + 50C unpaired + thermal shift)
    # thermo cols: 0=p_unp24, 1=ext24, 2=hp24, 3=bulge24, 4=int24, 5=ml24, 24=p_unp50
    key_states = thermo[:, [0, 1, 2, 3, 4, 5, 24]]  # (L, 7)
    inter = (one_hot[:, :, None] * key_states[:, None, :]).reshape(n, 28)
    return np.concatenate([one_hot, dinuc, thermo, inter], axis=1).astype(np.float32)


def build_physics_ridge_window_features(
    seq: str, thermo: np.ndarray, window: int = 4
) -> np.ndarray:
    """Interpretable local biophysical design matrix for ThermoRNA-Physics (ridge / GBDT).

    Combines base x 7-state Boltzmann loop interactions, dinucleotide x p_unp(24C/50C)
    hydrolysis interactions, and local +/- `window` context of exact loop states.
    """
    one_hot, dinuc = encode_sequence_chemistry(seq)
    n = len(seq)
    # Core interactions at center position i
    # 4 bases x 8 exact states (ext, hp, bulge, int, ml, paired_deep, paired_closing, delta_50_24) at 24C & 50C
    states_24 = thermo[:, [1, 2, 3, 4, 5, 6, 7, 8]]  # 8 channels at 24C
    states_50 = thermo[:, [24, 25, 26, 27, 28, 29, 30, 32]]  # 8 channels at 50C + delta
    b_x_s24 = (one_hot[:, :, None] * states_24[:, None, :]).reshape(n, 32)
    b_x_s50 = (one_hot[:, :, None] * states_50[:, None, :]).reshape(n, 32)
    # 3'-dinucleotide x unpaired probability at 24C and 50C (32 features)
    d3 = dinuc[:, :16]
    d3_x_u24 = d3 * thermo[:, 0:1]
    d3_x_u50 = d3 * thermo[:, 24:25]
    # 5'-dinucleotide x unpaired probability at 24C and 50C (32 features)
    d5 = dinuc[:, 16:32]
    d5_x_u24 = d5 * thermo[:, 0:1]
    d5_x_u50 = d5 * thermo[:, 24:25]

    # Local +/- window context of compact base (4) + key loop/unp/thermal channels (12) = 16/pos
    compact = np.concatenate(
        [
            one_hot,
            thermo[:, [0, 1, 2, 3, 4, 5, 6, 8, 24, 26, 30, 32]],
        ],
        axis=1,
    )  # (L, 16)
    pad = np.zeros((window, compact.shape[1]), dtype=np.float32)
    padded = np.vstack([pad, compact, pad])
    win_feats = np.empty((n, (2 * window + 1) * compact.shape[1]), dtype=np.float32)
    for i in range(n):
        win_feats[i] = padded[i : i + 2 * window + 1].ravel()

    return np.concatenate(
        [thermo, b_x_s24, b_x_s50, d3_x_u24, d3_x_u50, d5_x_u24, d5_x_u50, win_feats],
        axis=1,
    ).astype(np.float32)


def build_pair_tensors(
    length: int,
    bpp_24: List[Tuple[int, int, float]],
    bpp_37: List[Tuple[int, int, float]],
    bpp_50: List[Tuple[int, int, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact symmetric multi-temperature BPP matrices (3, L, L) and
    2D pairwise attention bias tensor (L, L, 7) from Rust sparse outputs.
    """
    bpp = np.zeros((3, length, length), dtype=np.float32)
    for ch, sparse in enumerate((bpp_24, bpp_37, bpp_50)):
        for i, j, p in sparse:
            if i < length and j < length:
                bpp[ch, i, j] = p
                bpp[ch, j, i] = p

    # Pair bias features: [P24, P37, P50, P24-P50, stack_nbr(P37), signed_dist, exp_dist]
    pair_feat = np.zeros((length, length, 7), dtype=np.float32)
    pair_feat[:, :, 0] = bpp[0]
    pair_feat[:, :, 1] = bpp[1]
    pair_feat[:, :, 2] = bpp[2]
    pair_feat[:, :, 3] = bpp[0] - bpp[2]

    # Helical stack neighbor proxy: P37[i-1, j+1] + P37[i+1, j-1]
    p37 = bpp[1]
    stack_nbr = np.zeros((length, length), dtype=np.float32)
    stack_nbr[1:, :-1] += p37[:-1, 1:]
    stack_nbr[:-1, 1:] += p37[1:, :-1]
    pair_feat[:, :, 4] = np.clip(stack_nbr, 0.0, 2.0) * 0.5

    idx = np.arange(length, dtype=np.float32)
    dist = idx[None, :] - idx[:, None]  # j - i
    pair_feat[:, :, 5] = np.clip(dist / 32.0, -1.0, 1.0)
    pair_feat[:, :, 6] = np.exp(-np.abs(dist) / 8.0)
    return bpp, pair_feat


def build_local_assay_features(
    seq: str, thermo: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build local assay-chemistry features and biophysical gauge-orthogonality indices.

    Returns:
      - `dinuc3`: (L,) int64 index in 0..15 for 3'-dinucleotide `(b_i, b_{i+1})`
      - `dinuc5`: (L,) int64 index in 0..15 for 5'-dinucleotide `(b_{i-1}, b_i)`
      - `loop5_37`: (L, 5) float32 unpaired 37C loop probabilities `(ext, hp, bulge, int, ml)`
      - `lag_diff_50`: (L,) float32 antisymmetric neighbor contrast `p_unp50[i+1] - p_unp50[i-1]`
      - `local_chem`: (L, 77) float32 strictly local assay-chemistry vector
        `[base(4), dinuc3/5(32), states_37(7), p_unp_next(3), p_unp_prev(3), base x states_37(28)]`
    """
    seq = seq.upper().replace("T", "U")
    n = len(seq)
    one_hot, dinuc = encode_sequence_chemistry(seq)
    b_idx = [BASE_TO_IDX.get(c, 0) for c in seq]
    dinuc3 = np.array([b_idx[j] * 4 + (b_idx[j + 1] if j + 1 < n else 0) for j in range(n)], dtype=np.int64)
    dinuc5 = np.array([(b_idx[j - 1] if j > 0 else 0) * 4 + b_idx[j] for j in range(n)], dtype=np.int64)
    states_37 = thermo[:, 13:20]  # ext, hp, bulge, int, ml, deep, close at 37C
    p_next = np.zeros((n, 3), dtype=np.float32)
    p_prev = np.zeros((n, 3), dtype=np.float32)
    if n > 1:
        p_next[:-1, :] = thermo[1:, [0, 12, 24]]
        p_prev[1:, :] = thermo[:-1, [0, 12, 24]]
    lag_diff_50 = (p_next[:, 2] - p_prev[:, 2]).astype(np.float32)
    base_x_s37 = (one_hot[:, :, None] * states_37[:, None, :]).reshape(n, 28)
    local_chem = np.concatenate([one_hot, dinuc, states_37, p_next, p_prev, base_x_s37], axis=1).astype(np.float32)
    return dinuc3, dinuc5, thermo[:, 13:18].astype(np.float32), lag_diff_50, local_chem
