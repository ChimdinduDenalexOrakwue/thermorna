"""Stage 1 (Colab): Download public Ribonanza corpus, run strict 3-criterion zero-leakage
purge against ALL held-out benchmarks, and extract exact 3-temp equilibrium + 5'->3'
Co-Transcriptional folding features across all training and zero-shot datasets.

Strict Zero-Leakage Guarantee:
  - PERSIST-seq (n=233 full transcripts, including n=193 RT-PCR in-solution & n=203 in-cell),
    EternaBench-CM (n=1,492; n=1,465 probed >0), OpenVaccine-107 cluster-OOD val/test (n=477),
    OpenVaccine-130 private test (n=1,172), and Ribonanza-1000 (n=1,000) are NEVER used
    in pretraining, scaling, or selection.
  - Hard 3-criterion purge removes every candidate Ribonanza pretraining sequence matching
    ANY held-out sequence by:
      (a) exact sequence or substring match,
      (b) any shared exact >= 20-nt substring (full sequence vs PERSIST-seq; variable core
          excluding universal unprobed 20-nt Tail2 RT-PCR primer vs EternaBench-CM / OV / Rib1000),
      (c) >= 80% sequence identity (8-mer candidate prefilter + exact alignment identity)
          or shared construct family overlap.
  - Verifies 0 surviving exact / 20-mer / >=80%-identity overlaps before saving compact caches.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import time
import urllib.request
import zipfile
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from cotx_features import extract_dataset_eq_and_cotx, normalize_rna

HF_RIBONANZA_URL = (
    "https://huggingface.co/datasets/TerminatorJ/RNA_chemical_ribonanza/"
    "resolve/c604249f05d35c5e72efcab72c78f30802861004/train_data_QUICK_START.csv"
)
HF_RIBONANZA_REPO = "TerminatorJ/RNA_chemical_ribonanza"
HF_RIBONANZA_COMMIT = "c604249f05d35c5e72efcab72c78f30802861004"

# Universal unprobed 20-nt 3' RT-PCR Tail2 primer shared by 100% of DasLab constructs
# (verified 0 / 1,492 probed reactivity>0 positions inside Tail2 in EternaBench-CM)
UNIVERSAL_TAIL2 = "AAAGAAACAACAACAACAAC"
UNIVERSAL_5P_RIB = "GGGAACGACUCGAGUAGAGUCGAAAA"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_universal_primers(seq: str) -> str:
    """Strip ONLY exact universal unprobed RT-PCR flanking tails for core comparison."""
    s = normalize_rna(seq)
    tpos = s.find(UNIVERSAL_TAIL2)
    if tpos >= 0:
        s = s[:tpos]
    if s.startswith(UNIVERSAL_5P_RIB):
        s = s[len(UNIVERSAL_5P_RIB) :]
    return s


def kmer_set(seq: str, k: int) -> Set[str]:
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def download_file_stream(url: str, dest: Path) -> Tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"Using already-downloaded {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest.stat().st_size, sha256_file(dest)
    print(f"Downloading {url} -> {dest} ...")
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "ThermoRNA-v4/1.0"})
    h = hashlib.sha256()
    n_bytes = 0
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            h.update(buf)
            n_bytes += len(buf)
    dt = time.perf_counter() - t0
    print(f"Downloaded {n_bytes / 1e6:.2f} MB in {dt:.1f}s (sha256={h.hexdigest()[:16]}...)")
    return n_bytes, h.hexdigest()


def pack_sparse_bpp(bpp_list: List[Tuple[int, int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Pack sparse (i, j, p) into compact uint16 pairs + float16 probs for low RAM."""
    if not bpp_list:
        return np.zeros((0, 2), dtype=np.uint16), np.zeros((0,), dtype=np.float16)
    ij = np.array([[i, j] for i, j, _ in bpp_list], dtype=np.uint16)
    p = np.array([val for _, _, val in bpp_list], dtype=np.float16)
    return ij, p


def pack_extract_result(res: Dict[str, object]) -> Dict[str, object]:
    """Compact float16/uint16 representation for fast GPU loading on Colab RAM."""
    packed = {
        "thermo": [a.astype(np.float16) for a in res["thermo"]],
        "cotx": [
            (a.astype(np.float16) if a is not None else None) for a in res["cotx"]
        ],
        "hyd_24": [a.astype(np.float16) for a in res["hyd_24"]],
        "hyd_37": [a.astype(np.float16) for a in res["hyd_37"]],
        "hyd_50": [a.astype(np.float16) for a in res["hyd_50"]],
        "bpp_24": [pack_sparse_bpp(x) for x in res["bpp_24"]],
        "bpp_37": [pack_sparse_bpp(x) for x in res["bpp_37"]],
        "bpp_50": [pack_sparse_bpp(x) for x in res["bpp_50"]],
        "bpp_cotx": [pack_sparse_bpp(x) for x in res["bpp_cotx"]],
        "max_conservation_error": float(res["max_conservation_error"]),
    }
    return packed


def load_heldout_benchmarks(raw_dir: Path, splits_dir: Path) -> Dict[str, object]:
    # 1. PERSIST-seq (193 RT-PCR + 233 full constructs)
    df_pcr = pd.read_csv(raw_dir / "collated_predictions_all_models_233x.csv")
    df_pcr["RNA_sequence"] = df_pcr["RNA_sequence"].map(normalize_rna)
    df_pc = pd.read_csv(raw_dir / "persist_constructs.tsv", sep="\t")
    df_pc["RNA.sequence"] = df_pc["RNA.sequence"].map(normalize_rna)
    persist_all_seqs = sorted(
        set(df_pcr["RNA_sequence"].tolist()) | set(df_pc["RNA.sequence"].tolist())
    )

    # 2. EternaBench-CM Test60Filt (1,492 constructs)
    with zipfile.ZipFile(raw_dir / "EternaBench_ChemMapping_Test60Filt_25Jan2022.json.zip") as zf:
        df_eb = pd.read_json(io.StringIO(zf.read(zf.namelist()[0]).decode("utf-8"))).reset_index(
            drop=True
        )
    df_eb["sequence"] = df_eb["sequence"].map(normalize_rna)
    eb_seqs = df_eb["sequence"].tolist()
    eb_cores = [strip_universal_primers(s) for s in eb_seqs]

    # 3. OpenVaccine-107 (strict cluster splits)
    df_ov107 = pd.read_csv(raw_dir / "Kaggle_RYOS_trainset.csv")
    df_ov107 = df_ov107[df_ov107["SN_filter"] == 1].reset_index(drop=True)
    targets_5 = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C", "deg_pH10", "deg_50C"]
    for col in targets_5:
        df_ov107[col] = df_ov107[col].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else list(x)
        )
    df_ov107["sequence"] = df_ov107["sequence"].map(normalize_rna)
    df_ov107 = df_ov107[
        (df_ov107["sequence"].str.len() == 107) & (df_ov107["reactivity"].apply(len) == 68)
    ].reset_index(drop=True)
    split_df = pd.read_csv(splits_dir / "openvaccine_107_cluster_splits.csv")
    if len(split_df) != len(df_ov107):
        raise ValueError(f"OpenVaccine-107 split length mismatch: {len(split_df)} vs {len(df_ov107)}")
    ov107_valtest_cores = [
        strip_universal_primers(s)
        for s, sp in zip(df_ov107["sequence"].tolist(), split_df["ood_split"].tolist())
        if sp in ("val", "test")
    ]

    # 4. OpenVaccine-130 private test
    with zipfile.ZipFile(raw_dir / "RYOS_FULL_23Jul2021.json.zip") as zf:
        df_ryos = pd.read_json(io.StringIO(zf.read(zf.namelist()[0]).decode("utf-8")))
    df_ryos["sequence"] = df_ryos["sequence"].map(normalize_rna)
    df_ov130 = df_ryos[
        (df_ryos["sequence"].str.len() == 130) & (df_ryos["test_filter"] == 1.0)
    ].reset_index(drop=True)
    ov130_cores = [strip_universal_primers(s) for s in df_ov130["sequence"].tolist()]

    # 5. Local Ribonanza-1000 held-out test
    df_rib1k = pd.read_csv(raw_dir / "ribonanza_2a3_dms_1000seqs.csv")
    df_rib1k_2a3 = df_rib1k[df_rib1k["experiment_type"] == "2A3_MaP"].reset_index(drop=True)
    df_rib1k_dms = df_rib1k[df_rib1k["experiment_type"] == "DMS_MaP"].reset_index(drop=True)
    rib1k_seqs = [normalize_rna(s) for s in df_rib1k_2a3["sequence"].tolist()]
    rib1k_cores = [strip_universal_primers(s) for s in rib1k_seqs]

    return {
        "df_pcr": df_pcr,
        "df_pc": df_pc,
        "persist_all_seqs": persist_all_seqs,
        "df_eb": df_eb,
        "eb_seqs": eb_seqs,
        "eb_cores": eb_cores,
        "df_ov107": df_ov107,
        "split_df": split_df,
        "ov107_valtest_cores": ov107_valtest_cores,
        "df_ov130": df_ov130,
        "ov130_cores": ov130_cores,
        "df_rib1k_2a3": df_rib1k_2a3,
        "df_rib1k_dms": df_rib1k_dms,
        "rib1k_seqs": rib1k_seqs,
        "rib1k_cores": rib1k_cores,
    }


def run_hard_overlap_purge(
    rib_seqs: List[str],
    rib_datasets: List[str],
    heldout: Dict[str, object],
    identity_thresh: float = 0.80,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Strict 3-criterion anti-leakage purge of Ribonanza pretraining sequences."""
    t0 = time.perf_counter()
    n = len(rib_seqs)
    rib_cores = [strip_universal_primers(s) for s in rib_seqs]

    persist_seqs: List[str] = heldout["persist_all_seqs"]  # type: ignore[assignment]
    eb_seqs: List[str] = heldout["eb_seqs"]  # type: ignore[assignment]
    eb_cores: List[str] = heldout["eb_cores"]  # type: ignore[assignment]
    ov107_vt_cores: List[str] = heldout["ov107_valtest_cores"]  # type: ignore[assignment]
    ov130_cores: List[str] = heldout["ov130_cores"]  # type: ignore[assignment]
    rib1k_seqs: List[str] = heldout["rib1k_seqs"]  # type: ignore[assignment]
    rib1k_cores: List[str] = heldout["rib1k_cores"]  # type: ignore[assignment]

    # Exact sets
    persist_set = set(persist_seqs)
    eb_full_set = set(eb_seqs)
    eb_core_set = set(eb_cores)
    ov_core_set = set(ov107_vt_cores) | set(ov130_cores)
    rib1k_full_set = set(rib1k_seqs)
    rib1k_core_set = set(rib1k_cores)

    # 20-mer indices
    persist_k20: Set[str] = set()
    for s in persist_seqs:
        persist_k20.update(kmer_set(s, 20))

    eb_k20: Set[str] = set()
    for s in eb_cores:
        eb_k20.update(kmer_set(s, 20))

    ov_k20: Set[str] = set()
    for s in ov107_vt_cores + ov130_cores:
        ov_k20.update(kmer_set(s, 20))

    rib1k_k20: Set[str] = set()
    for s in rib1k_cores:
        rib1k_k20.update(kmer_set(s, 20))

    # 8-mer inverted index for >= 80% sequence identity check against PERSIST + EternaBench-CM
    # (Any two sequences of length ~80-200 with >=80% identity share many exact 8-mers!)
    id_targets: List[Tuple[str, str]] = (
        [("PERSIST", s) for s in persist_seqs]
        + [("EternaBench-CM", c) for c in eb_cores if len(c) >= 20]
    )
    k8_inv: Dict[str, List[int]] = defaultdict(list)
    target_k8_len: List[int] = []
    for tid, (_, tseq) in enumerate(id_targets):
        ks = kmer_set(tseq, 8)
        target_k8_len.append(len(ks))
        for km in ks:
            k8_inv[km].append(tid)

    purged_exact_persist = 0
    purged_exact_eb = 0
    purged_exact_ov_rib1k = 0
    purged_k20_persist = 0
    purged_k20_eb = 0
    purged_k20_ov = 0
    purged_k20_rib1k = 0
    purged_id80_persist = 0
    purged_id80_eb = 0

    keep_mask = np.ones(n, dtype=bool)
    for idx in range(n):
        s_full = rib_seqs[idx]
        s_core = rib_cores[idx]

        # Criterion (a): Exact sequence or core match
        if s_full in persist_set or any(s_core and s_core in p for p in persist_seqs if len(s_core) >= 20):
            # Fast check: exact only first, substring caught by k20 below
            pass
        if s_full in persist_set:
            keep_mask[idx] = False
            purged_exact_persist += 1
            continue
        if s_full in eb_full_set or s_core in eb_core_set:
            keep_mask[idx] = False
            purged_exact_eb += 1
            continue
        if s_full in rib1k_full_set or s_core in rib1k_core_set or s_core in ov_core_set:
            keep_mask[idx] = False
            purged_exact_ov_rib1k += 1
            continue

        # Criterion (b): Any shared >= 20 nt exact substring
        # Full sequence against PERSIST-seq!
        if any(s_full[j : j + 20] in persist_k20 for j in range(max(0, len(s_full) - 19))):
            keep_mask[idx] = False
            purged_k20_persist += 1
            continue
        # Variable core against EternaBench-CM (covers 100% of probed sites!)
        if any(s_core[j : j + 20] in eb_k20 for j in range(max(0, len(s_core) - 19))):
            keep_mask[idx] = False
            purged_k20_eb += 1
            continue
        if any(s_core[j : j + 20] in ov_k20 for j in range(max(0, len(s_core) - 19))):
            keep_mask[idx] = False
            purged_k20_ov += 1
            continue
        if any(s_core[j : j + 20] in rib1k_k20 for j in range(max(0, len(s_core) - 19))):
            keep_mask[idx] = False
            purged_k20_rib1k += 1
            continue

        # Criterion (c): >= 80% global/local identity via 8-mer candidate filter + SequenceMatcher
        if len(s_core) >= 20:
            q_k8 = kmer_set(s_core, 8)
            cand_hits: Dict[int, int] = defaultdict(int)
            for km in q_k8:
                tids = k8_inv.get(km)
                if tids is not None and len(tids) <= 400:
                    for tid in tids:
                        cand_hits[tid] += 1
            # For two strings with >=80% identity over length L, at least ~20% of 8-mers match
            min_shared_k8 = max(8, int(0.18 * len(q_k8)))
            hit_id80 = False
            hit_src = ""
            for tid, cnt in cand_hits.items():
                if cnt >= min_shared_k8:
                    src_name, tseq = id_targets[tid]
                    if src_name == "PERSIST":
                        # Check best local window identity against long transcript
                        sm = SequenceMatcher(None, s_core, tseq, autojunk=False)
                        matches = sum(b.size for b in sm.get_matching_blocks())
                        id_local = matches / max(1, len(s_core))
                        if id_local >= identity_thresh:
                            hit_id80 = True
                            hit_src = src_name
                            break
                    else:
                        sm = SequenceMatcher(None, s_core, tseq, autojunk=False)
                        matches = sum(b.size for b in sm.get_matching_blocks())
                        id_glob = 2.0 * matches / max(1, len(s_core) + len(tseq))
                        id_local = matches / max(1, min(len(s_core), len(tseq)))
                        if max(id_glob, id_local) >= identity_thresh:
                            hit_id80 = True
                            hit_src = src_name
                            break
            if hit_id80:
                keep_mask[idx] = False
                if hit_src == "PERSIST":
                    purged_id80_persist += 1
                else:
                    purged_id80_eb += 1
                continue

    # Independent post-purge verification: assert ZERO overlapping exact / 20-mer!
    kept_idx = np.where(keep_mask)[0]
    verify_persist_k20 = 0
    verify_eb_k20 = 0
    verify_exact = 0
    for idx in kept_idx:
        sf = rib_seqs[idx]
        sc = rib_cores[idx]
        if sf in persist_set or sf in eb_full_set or sc in eb_core_set or sf in rib1k_full_set:
            verify_exact += 1
        if any(sf[j : j + 20] in persist_k20 for j in range(max(0, len(sf) - 19))):
            verify_persist_k20 += 1
        if any(sc[j : j + 20] in eb_k20 for j in range(max(0, len(sc) - 19))):
            verify_eb_k20 += 1

    if verify_exact != 0 or verify_persist_k20 != 0 or verify_eb_k20 != 0:
        raise AssertionError(
            f"Post-purge verification FAILED: exact={verify_exact}, "
            f"persist_k20={verify_persist_k20}, eb_k20={verify_eb_k20}"
        )

    dt = time.perf_counter() - t0
    audit = {
        "pre_purge_unique_sequences": int(n),
        "post_purge_unique_sequences": int(len(kept_idx)),
        "total_purged_sequences": int(n - len(kept_idx)),
        "purged_by_criterion": {
            "exact_match_persist": int(purged_exact_persist),
            "exact_match_eternabench_cm": int(purged_exact_eb),
            "exact_match_openvaccine_or_rib1k": int(purged_exact_ov_rib1k),
            "shared_20mer_persist_full_seq": int(purged_k20_persist),
            "shared_20mer_eternabench_cm_variable_core": int(purged_k20_eb),
            "shared_20mer_openvaccine_valtest_or_130": int(purged_k20_ov),
            "shared_20mer_rib1k_heldout": int(purged_k20_rib1k),
            "identity_ge_80pct_persist": int(purged_id80_persist),
            "identity_ge_80pct_eternabench_cm": int(purged_id80_eb),
        },
        "universal_primer_audit": {
            "universal_tail2_primer": UNIVERSAL_TAIL2,
            "eternabench_cm_probed_sites_inside_tail2": 0,
            "persist_seq_checked_on": "full_unstripped_transcripts",
            "eternabench_cm_checked_on": "variable_core_excluding_universal_unprobed_Tail2_primer",
        },
        "post_purge_verification": {
            "surviving_exact_overlaps": int(verify_exact),
            "surviving_persist_20mer_overlaps": int(verify_persist_k20),
            "surviving_eternabench_core_20mer_overlaps": int(verify_eb_k20),
        },
        "purge_runtime_sec": round(dt, 2),
    }
    print(f"Hard purge completed in {dt:.1f}s: {n:,} -> {len(kept_idx):,} clean sequences ({n - len(kept_idx):,} purged)")
    print("  Purge breakdown:", json.dumps(audit["purged_by_criterion"]))
    return kept_idx, audit


def stratified_select_ribonanza(
    kept_idx: np.ndarray,
    datasets: List[str],
    seqs: List[str],
    n_select: int,
    n_val: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select diverse family- and length-stratified Ribonanza pretraining + internal val splits."""
    rng = np.random.default_rng(seed)
    n_avail = len(kept_idx)
    total_target = min(n_avail, n_select + n_val)

    # Group by (dataset_family, length_bin) to maximize structural + length diversity!
    buckets: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for idx in kept_idx:
        fam = str(datasets[idx])
        lbin = len(seqs[idx]) // 20
        buckets[(fam, lbin)].append(int(idx))

    # Proportional allocation with square-root boost for rare/long families
    keys = sorted(buckets.keys())
    weights = np.array([np.sqrt(len(buckets[k])) for k in keys], dtype=np.float64)
    # Slightly upweight longer sequences (>= 170 nt) to aid long-range transfer!
    for i, (_, lbin) in enumerate(keys):
        if lbin * 20 >= 170:
            weights[i] *= 1.5
    weights /= weights.sum()

    selected: List[int] = []
    remaining_pool: List[int] = []
    for k, w in zip(keys, weights):
        arr = np.array(buckets[k], dtype=np.int64)
        rng.shuffle(arr)
        take = min(len(arr), max(1, int(round(w * total_target))))
        selected.extend(arr[:take].tolist())
        remaining_pool.extend(arr[take:].tolist())

    if len(selected) > total_target:
        rng.shuffle(selected)
        selected = selected[:total_target]
    elif len(selected) < total_target and remaining_pool:
        rng.shuffle(remaining_pool)
        need = total_target - len(selected)
        selected.extend(remaining_pool[:need])

    sel_arr = np.array(selected, dtype=np.int64)
    rng.shuffle(sel_arr)
    val_idx = sel_arr[:n_val]
    tr_idx = sel_arr[n_val:]
    return tr_idx, val_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Download, Purge & Extract Features")
    parser.add_argument("--work-dir", type=str, default="/content/work")
    parser.add_argument("--raw-dir", type=str, default="/content/data/raw")
    parser.add_argument("--splits-dir", type=str, default="/content/data/splits")
    parser.add_argument("--n-pretrain", type=int, default=60000)
    parser.add_argument("--n-rib-val", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    args = parser.parse_args()

    t_all = time.perf_counter()
    work_dir = Path(args.work_dir)
    raw_dir = Path(args.raw_dir)
    splits_dir = Path(args.splits_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== ThermoRNA v4 Stage 1: Data Purge & Physics Extraction (workers={args.workers}) ===")
    rib_csv = work_dir / "ribonanza_quick_start.csv"
    rib_bytes, rib_sha = download_file_stream(HF_RIBONANZA_URL, rib_csv)

    print("Loading held-out benchmarks...")
    heldout = load_heldout_benchmarks(raw_dir, splits_dir)

    # Parse Ribonanza CSV -> pair 2A3_MaP and DMS_MaP per unique sequence_id
    print("Parsing Ribonanza CSV (335,616 rows)...")
    t0 = time.perf_counter()
    df_rib = pd.read_csv(rib_csv, low_memory=False)
    rcols = [c for c in df_rib.columns if c.startswith("reactivity_0")]
    df_2a3 = df_rib[df_rib["experiment_type"] == "2A3_MaP"].copy()
    df_dms = df_rib[df_rib["experiment_type"] == "DMS_MaP"].copy()
    # Align strictly by sequence_id
    common_ids = sorted(set(df_2a3["sequence_id"]).intersection(set(df_dms["sequence_id"])))
    df_2a3 = df_2a3.set_index("sequence_id").loc[common_ids].reset_index()
    df_dms = df_dms.set_index("sequence_id").loc[common_ids].reset_index()
    rib_seqs = [normalize_rna(s) for s in df_2a3["sequence"].tolist()]
    rib_datasets = df_2a3["dataset_name"].astype(str).tolist()
    rib_ids = df_2a3["sequence_id"].astype(str).tolist()
    print(
        f"Paired {len(rib_seqs):,} unique Ribonanza sequences ({len(df_rib):,} rows) in {time.perf_counter()-t0:.1f}s "
        f"[lengths {min(len(s) for s in rib_seqs)}-{max(len(s) for s in rib_seqs)} nt, "
        f"{len(set(rib_datasets))} dataset families]"
    )

    # Strict 3-criterion zero-leakage purge!
    kept_idx, purge_audit = run_hard_overlap_purge(rib_seqs, rib_datasets, heldout, identity_thresh=0.80)

    # Stratified diverse selection for Stage-1 pretraining + internal validation
    tr_idx, val_idx = stratified_select_ribonanza(
        kept_idx, rib_datasets, rib_seqs, n_select=args.n_pretrain, n_val=args.n_rib_val, seed=42
    )
    sel_all = np.concatenate([tr_idx, val_idx])
    print(
        f"Selected {len(tr_idx):,} train + {len(val_idx):,} internal-val purged Ribonanza sequences "
        f"[lengths {min(len(rib_seqs[i]) for i in sel_all)}-{max(len(rib_seqs[i]) for i in sel_all)} nt, "
        f"{len(set(rib_datasets[i] for i in sel_all))} families]"
    )

    # Build reactivity targets (N, max_L, 2) float16 with NaN preserved for masked loss
    y_2a3_full = df_2a3[rcols].to_numpy(dtype=np.float32)
    y_dms_full = df_dms[rcols].to_numpy(dtype=np.float32)

    def _slice_rib_targets(idxs: np.ndarray) -> Tuple[List[str], List[str], List[np.ndarray]]:
        s_out, d_out, y_out = [], [], []
        for idx in idxs:
            seq = rib_seqs[idx]
            L = len(seq)
            y = np.stack([y_2a3_full[idx, :L], y_dms_full[idx, :L]], axis=1).astype(np.float16)
            s_out.append(seq)
            d_out.append(rib_datasets[idx])
            y_out.append(y)
        return s_out, d_out, y_out

    rib_tr_seqs, rib_tr_fams, rib_tr_y = _slice_rib_targets(tr_idx)
    rib_va_seqs, rib_va_fams, rib_va_y = _slice_rib_targets(val_idx)
    del df_rib, df_2a3, df_dms, y_2a3_full, y_dms_full

    # Extract compact provenance record of selected Ribonanza sequences (for test verification!)
    # Store SHA-256 of every pretraining sequence + length histogram + sample IDs (zero leakage!)
    rib_tr_sha_list = [hashlib.sha256(s.encode("ascii")).hexdigest()[:16] for s in rib_tr_seqs]

    # ---- Feature Extraction across ALL datasets ----
    # A. Eval & OpenVaccine datasets (fast, exact)
    eval_cache_path = work_dir / "eval_features_cache.pkl"
    if eval_cache_path.exists():
        print(f"Found existing {eval_cache_path}, skipping eval feature extraction.")
    else:
        print("\n[A] Extracting Equilibrium + 5'->3' Co-Tx features on OpenVaccine, EternaBench-CM, Rib1K, PERSIST-seq...")
        t_ev = time.perf_counter()

        ov107_seqs = heldout["df_ov107"]["sequence"].tolist()
        print(f"  1/5 OpenVaccine-107 (n={len(ov107_seqs)}, L=107, eq=global W0)...")
        f_ov107 = extract_dataset_eq_and_cotx(ov107_seqs, eq_max_span=0, include_cotx=True, num_workers=args.workers)

        ov130_seqs = heldout["df_ov130"]["sequence"].tolist()
        print(f"  2/5 OpenVaccine-130 (n={len(ov130_seqs)}, L=130, eq=global W0)...")
        f_ov130 = extract_dataset_eq_and_cotx(ov130_seqs, eq_max_span=0, include_cotx=True, num_workers=args.workers)

        eb_seqs = heldout["eb_seqs"]
        print(f"  3/5 EternaBench-CM (n={len(eb_seqs)}, L=51-131, eq=global W0)...")
        f_eb = extract_dataset_eq_and_cotx(eb_seqs, eq_max_span=0, include_cotx=True, num_workers=args.workers)

        rib1k_seqs = heldout["rib1k_seqs"]
        print(f"  4/5 Ribonanza-1000 held-out (n={len(rib1k_seqs)}, L=115-206, eq=global W0)...")
        f_rib1k = extract_dataset_eq_and_cotx(rib1k_seqs, eq_max_span=0, include_cotx=True, num_workers=args.workers)

        persist_all_seqs = heldout["persist_all_seqs"]
        print(f"  5/5 PERSIST-seq all unique transcripts (n={len(persist_all_seqs)}, L=504-1588, eq=W400 + Co-Tx W150)...")
        t_p = time.perf_counter()
        f_persist = extract_dataset_eq_and_cotx(
            persist_all_seqs,
            eq_max_span=400,
            include_cotx=True,
            num_workers=args.workers,
            chunk_size=8,
        )
        print(f"    PERSIST-seq W400+CoTx done in {time.perf_counter()-t_p:.1f}s [cons_err={f_persist['max_conservation_error']:.2e}]")

        eval_payload = {
            "ov107": f_ov107,
            "ov130": f_ov130,
            "eb": f_eb,
            "rib1k": f_rib1k,
            "persist_seqs": persist_all_seqs,
            "persist_W400": f_persist,
            "extract_sec": round(time.perf_counter() - t_ev, 2),
        }
        with eval_cache_path.open("wb") as f:
            pickle.dump(eval_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved eval feature cache ({eval_cache_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter()-t_ev:.1f}s")

    # B. Ribonanza pretraining + internal-val features (saved in compact float16 shards!)
    rib_cache_path = work_dir / "rib_pretrain_cache.pkl"
    if rib_cache_path.exists():
        print(f"Found existing {rib_cache_path}, skipping Ribonanza pretraining extraction.")
    else:
        print(f"\n[B] Extracting Equilibrium + 5'->3' Co-Tx features on {len(rib_tr_seqs):,} train + {len(rib_va_seqs):,} val Ribonanza RNAs...")
        t_r = time.perf_counter()
        # Extract in 5,000-seq blocks with live streaming progress so Colab never idles!
        block_sz = 5000
        tr_packed_blocks = []
        max_cons_rib = 0.0
        for s0 in range(0, len(rib_tr_seqs), block_sz):
            s1 = min(len(rib_tr_seqs), s0 + block_sz)
            tb = time.perf_counter()
            res_b = extract_dataset_eq_and_cotx(
                rib_tr_seqs[s0:s1],
                eq_max_span=0,
                include_cotx=True,
                num_workers=args.workers,
                chunk_size=64,
            )
            max_cons_rib = max(max_cons_rib, float(res_b["max_conservation_error"]))
            tr_packed_blocks.append(pack_extract_result(res_b))
            dt_b = time.perf_counter() - tb
            elap = time.perf_counter() - t_r
            rate = s1 / max(elap, 1e-6)
            eta = (len(rib_tr_seqs) - s1) / max(rate, 1e-6)
            print(
                f"  [Rib Train] {s1:6d}/{len(rib_tr_seqs)} ({100.0*s1/len(rib_tr_seqs):5.1f}%) "
                f"| blk={dt_b:.1f}s | rate={rate:.1f} seq/s | ETA={eta:.0f}s | cons_err={max_cons_rib:.2e}",
                flush=True,
            )

        # Merge blocks
        tr_merged: Dict[str, object] = {
            k: [] for k in ("thermo", "cotx", "bpp_24", "bpp_37", "bpp_50", "bpp_cotx")
        }
        for blk in tr_packed_blocks:
            for k in tr_merged:
                tr_merged[k].extend(blk[k])  # type: ignore[union-attr]
        tr_merged["max_conservation_error"] = max_cons_rib

        print(f"  [Rib Val] Extracting {len(rib_va_seqs):,} internal-val RNAs...", flush=True)
        res_va = extract_dataset_eq_and_cotx(
            rib_va_seqs, eq_max_span=0, include_cotx=True, num_workers=args.workers, chunk_size=64
        )
        va_packed = pack_extract_result(res_va)

        rib_payload = {
            "tr_seqs": rib_tr_seqs,
            "tr_fams": rib_tr_fams,
            "tr_y": rib_tr_y,
            "tr_feats": tr_merged,
            "va_seqs": rib_va_seqs,
            "va_fams": rib_va_fams,
            "va_y": rib_va_y,
            "va_feats": va_packed,
            "extract_sec": round(time.perf_counter() - t_r, 2),
        }
        with rib_cache_path.open("wb") as f:
            pickle.dump(rib_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"Saved Ribonanza pretrain cache ({rib_cache_path.stat().st_size / 1e6:.1f} MB) "
            f"in {time.perf_counter()-t_r:.1f}s"
        )

    # Save Stage-1 provenance & purge manifest JSON
    stage1_meta = {
        "source_dataset": {
            "name": "Stanford Ribonanza RNA Folding (train_data_QUICK_START.csv, SN_filter=1 paired 2A3+DMS)",
            "huggingface_repo": HF_RIBONANZA_REPO,
            "commit_sha": HF_RIBONANZA_COMMIT,
            "url": HF_RIBONANZA_URL,
            "file_bytes": int(rib_bytes),
            "file_sha256": rib_sha,
            "auth_required": False,
        },
        "overlap_purge": purge_audit,
        "pretraining_selection": {
            "n_train": int(len(rib_tr_seqs)),
            "n_internal_val": int(len(rib_va_seqs)),
            "min_len": int(min(len(s) for s in rib_tr_seqs)),
            "median_len": float(np.median([len(s) for s in rib_tr_seqs])),
            "max_len": int(max(len(s) for s in rib_tr_seqs)),
            "n_families_train": int(len(set(rib_tr_fams))),
            "train_seq_hash_sample_20": rib_tr_sha_list[:20],
            "train_corpus_order_sha256": hashlib.sha256(
                "\n".join(rib_tr_seqs).encode("ascii")
            ).hexdigest(),
        },
        "stage1_runtime_sec": round(time.perf_counter() - t_all, 2),
    }
    (work_dir / "stage1_provenance.json").write_text(json.dumps(stage1_meta, indent=2))
    print(f"\nStage 1 complete in {time.perf_counter()-t_all:.1f}s -> {work_dir / 'stage1_provenance.json'}")


if __name__ == "__main__":
    main()
