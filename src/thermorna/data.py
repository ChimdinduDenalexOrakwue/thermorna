"""Primary experimental mRNA dataset loaders and strict anti-leakage OOD split builder.

All paths resolve relative to the ThermoRNA project root (no hardcoded user paths).
Datasets:
  1. OpenVaccine / Eterna RYOS Full (DasLab/KaggleOpenVaccine, Nature Machine Intelligence 2022)
     - Round 1 (107 nt): n=2,218 high-SNR (SN_filter=1) sequences, 5 experimental chemical assays
     - Round 2 (130 nt): n=1,172 Kaggle private_test (test_filter=1) / n=2,493 SN_filter=1, 3 assays
  2. PERSIST-seq 233-mRNA Full-Length Therapeutic Library (Leppek et al., Nature Communications 2022)
     - n=191 with experimental in-solution chemical half-life & degradation rate
     - n=233 with experimental polysome ribosome load (504-1,588 nt)
  3. Stanford Ribonanza 2A3 & DMS Chemical Mapping (1,000 paired sequences = 2,000 profiles)
  4. Clinical & benchmark therapeutic protein targets (SARS-CoV-2 Spike, Spike RBD, eGFP,
     Firefly Luciferase, hEPO, VZV gE) + human codon usage table (LinearDesign, Nature 2023).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

TARGETS_5 = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C", "deg_pH10", "deg_50C"]
TARGETS_3 = ["reactivity", "deg_Mg_pH10", "deg_Mg_50C"]

CODON_TABLE = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def translate_rna(rna: str) -> str:
    rna = rna.upper().replace("T", "U")
    aa = []
    for i in range(0, len(rna) - 2, 3):
        c = CODON_TABLE.get(rna[i : i + 3], "X")
        if c == "*":
            break
        aa.append(c)
    return "".join(aa)


def load_ryos_full(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the official Stanford DasLab RYOS_FULL_23Jul2021 experimental dataset."""
    zip_path = raw_dir / "RYOS_FULL_23Jul2021.json.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing primary dataset: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(zf.namelist()[0]).decode("utf-8")
    df = pd.read_json(io.StringIO(raw))
    df["seq_length"] = df["sequence"].str.len()
    return df


def load_openvaccine_107(raw_dir: Path = RAW_DATA_DIR, sn_filter_only: bool = True) -> pd.DataFrame:
    """Load official Kaggle OpenVaccine Round-1 (107 nt) with ALL 5 genuinely distinct
    experimental assays (`reactivity`, `deg_Mg_pH10`, `deg_Mg_50C`, `deg_pH10`, `deg_50C`).

    Uses `Kaggle_RYOS_trainset.csv` (n=1,589, SN_filter=1) rather than Round-1 rows of
    `RYOS_FULL_23Jul2021.json.zip` because an upstream export defect in `RYOS_FULL`
    overwrote Round-1 `deg_Mg_pH10`/`deg_Mg_50C` with the Mg-free `deg_pH10`/`deg_50C`
    columns, whereas `Kaggle_RYOS_trainset.csv` preserves all 5 distinct wet-lab assays.
    """
    csv_path = raw_dir / "Kaggle_RYOS_trainset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing primary dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    if sn_filter_only and "SN_filter" in df.columns:
        df = df[df["SN_filter"] == 1].copy()
    df = df.reset_index(drop=True)
    if "ID" not in df.columns and "id" in df.columns:
        df["ID"] = df["id"]
    for col in TARGETS_5:
        df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else list(x))
    df["seq_length"] = df["sequence"].str.len()
    df = df[(df["seq_length"] == 107) & (df["reactivity"].apply(len) == 68)].reset_index(drop=True)
    # Zero-trust guard: verify none of the 5 experimental target assays are duplicated!
    mats = {c: np.stack(df[c].values) for c in TARGETS_5}
    for i, c1 in enumerate(TARGETS_5):
        for c2 in TARGETS_5[i + 1 :]:
            diff = float(np.max(np.abs(mats[c1] - mats[c2])))
            if diff < 0.5:
                raise ValueError(f"Duplicate target assay detected: {c1} vs {c2} (max_diff={diff})")
    # Variable interior excludes constant 5' GGAAA (0:5) and 3' barcode+tail (77:107)
    df["variable_core"] = df["sequence"].str.slice(5, 77)
    return df


def load_openvaccine_130(
    raw_dir: Path = RAW_DATA_DIR, private_test_only: bool = True
) -> pd.DataFrame:
    """Load OpenVaccine Round-2 (130 nt) length+round OOD benchmark (3 primary targets)."""
    df = load_ryos_full(raw_dir)
    mask = df["seq_length"] == 130
    if private_test_only:
        mask &= df["test_filter"] == 1.0
    else:
        mask &= df["SN_filter"] == 1.0
    sub = df.loc[mask].copy().reset_index(drop=True)
    sub["variable_core"] = sub["sequence"].str.slice(5, 100)
    return sub


def load_persist_233(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load Leppek et al. (Nature Communications 2022) 233-construct full-length mRNA dataset."""
    path = raw_dir / "persist_constructs.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing PERSIST-seq dataset: {path}")
    df = pd.read_csv(path, sep="\t")
    df["RNA.sequence"] = df["RNA.sequence"].astype(str).str.upper().str.replace("T", "U")
    return df


def load_ribonanza_subset(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load curated 1,000-sequence (2,000 paired 2A3 + DMS profiles) Ribonanza dataset."""
    path = raw_dir / "ribonanza_2a3_dms_1000seqs.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Ribonanza dataset: {path}")
    return pd.read_csv(path)


def load_human_codon_usage(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Dict[str, float]]:
    """Load human codon frequency table from LinearDesign (Nature 2023)."""
    path = raw_dir / "codon_usage_freq_table_human.csv"
    table: Dict[str, Dict[str, float]] = defaultdict(dict)
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[2] or parts[0].lower() == "codon":
                continue
            codon = parts[0].upper().replace("T", "U")
            aa = parts[1].upper()
            freq = float(parts[2])
            table[aa][codon] = freq
    return dict(table)


def read_fasta_seq(path: Path) -> str:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith(">")]
    return "".join(lines).upper()


def load_therapeutic_proteins(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Dict[str, str]]:
    """Return canonical real clinical/benchmark therapeutic protein targets."""
    spike_full = read_fasta_seq(raw_dir / "covid_spike.fasta")
    # SARS-CoV-2 Spike Receptor-Binding Domain (RBD, residues 319-541 of Wuhan-Hu-1 Spike)
    spike_rbd = "M" + spike_full[318:541]
    fluc = read_fasta_seq(raw_dir / "firefly_luciferase_P08659.fasta")
    hepo = read_fasta_seq(raw_dir / "human_epo_P01588.fasta")
    vzv_ge = read_fasta_seq(raw_dir / "vzv_ge_P09259.fasta")

    # Canonical eGFP from PERSIST-seq ModernaRef eGFP construct
    pc = load_persist_233(raw_dir)
    egfp_rows = pc[pc["Human.readable.name"].str.contains("ModernaRef_egfp", case=False, na=False)]
    if len(egfp_rows) > 0:
        egfp_cds = str(egfp_rows.iloc[0]["CDS.sequence"]).upper().replace("T", "U")
        egfp_aa = translate_rna(egfp_cds)
    else:
        egfp_cds = str(pc[pc["group"] == "CDS (eGFP) variants"].iloc[0]["CDS.sequence"]).upper().replace("T", "U")
        egfp_aa = translate_rna(egfp_cds)

    return {
        "hEPO": {
            "name": "Human Erythropoietin (UniProt P01588)",
            "protein": hepo,
            "source": "UniProt:P01588",
        },
        "Spike_RBD": {
            "name": "SARS-CoV-2 Spike RBD (aa 319-541 + Met)",
            "protein": spike_rbd,
            "source": "LinearDesign:covid_spike.fasta[319:541]",
        },
        "eGFP": {
            "name": "Enhanced GFP (PERSIST-seq ModernaRef eGFP)",
            "protein": egfp_aa,
            "reference_cds": egfp_cds,
            "source": "PERSIST-seq:Leppek2022",
        },
        "Firefly_Luciferase": {
            "name": "Firefly Luciferase (UniProt P08659)",
            "protein": fluc,
            "source": "UniProt:P08659",
        },
        "SARS_CoV2_Spike": {
            "name": "SARS-CoV-2 Full-Length Spike (LinearDesign Nature 2023)",
            "protein": spike_full,
            "source": "LinearDesign:covid_spike.fasta",
        },
        "VZV_gE": {
            "name": "Varicella-Zoster Virus gE (UniProt P09259)",
            "protein": vzv_ge,
            "source": "UniProt:P09259",
        },
    }


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _kmer_set(seq: str, k: int) -> set[str]:
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def build_strict_cluster_splits(
    df_107: pd.DataFrame,
    identity_threshold: float = 0.50,
    jaccard_k6_threshold: float = 0.25,
    shared_exact_kmer: int = 18,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict]:
    """Cluster OpenVaccine 107-nt variable cores strictly to eliminate near-duplicate leakage.

    Two sequences are merged into the SAME cluster if ANY of the following holds on
    their variable core `seq[5:77]` (excluding constant 5'/3' primers):
      1. Positional identity >= `identity_threshold` (0.50), OR
      2. 6-mer Jaccard similarity >= `jaccard_k6_threshold` (0.25), OR
      3. Any shared exact `shared_exact_kmer`-mer (18 nt) substring.
    """
    cores = df_107["variable_core"].tolist()
    n = len(cores)
    uf = _UnionFind(n)

    # 1. Exact 18-mer inverted index (catches shifted near-duplicates & shared hairpins/motifs)
    k18_index: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(cores):
        for km in _kmer_set(s, shared_exact_kmer):
            k18_index[km].append(i)
    for idxs in k18_index.values():
        if len(idxs) > 1:
            first = idxs[0]
            for other in idxs[1:]:
                uf.union(first, other)

    # 2. Exact pairwise positional identity (vectorized over uint8 array: 2218x2218 takes ~0.1s!)
    mat = np.array([[ord(c) for c in s] for s in cores], dtype=np.uint8)
    core_len = mat.shape[1]
    min_matches = int(np.ceil(identity_threshold * core_len))
    for i in range(n):
        matches = (mat[i + 1 :] == mat[i]).sum(axis=1)
        hits = np.where(matches >= min_matches)[0]
        for h in hits:
            uf.union(i, i + 1 + int(h))

    # 3. 6-mer Jaccard candidate generation via inverted index
    k6_sets = [_kmer_set(s, 6) for s in cores]
    k6_inv: Dict[str, List[int]] = defaultdict(list)
    for i, ks in enumerate(k6_sets):
        for km in ks:
            k6_inv[km].append(i)
    for i in range(n):
        counts: Dict[int, int] = defaultdict(int)
        for km in k6_sets[i]:
            for j in k6_inv[km]:
                if j > i:
                    counts[j] += 1
        si = len(k6_sets[i])
        for j, inter in counts.items():
            union_sz = si + len(k6_sets[j]) - inter
            if inter / union_sz >= jaccard_k6_threshold:
                uf.union(i, j)

    # Collect clusters
    comp_map: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)
    clusters = list(comp_map.values())

    # Deterministic balanced assignment of whole clusters to train (70%), val (15%), test (15%)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clusters))
    # Sort descending by size with random tie-break for clean balance while keeping largest clusters in train
    clusters_ordered = [clusters[idx] for idx in order]
    clusters_ordered.sort(key=len, reverse=True)

    target_fracs = {"train": 0.70, "val": 0.15, "test": 0.15}
    counts_split = {"train": 0, "val": 0, "test": 0}
    split_labels = [""] * n
    cluster_ids = [-1] * n

    for cid, members in enumerate(clusters_ordered):
        # Assign to split with largest relative deficit (except giant cluster always goes to train)
        best_split = max(
            target_fracs.keys(),
            key=lambda sp: target_fracs[sp] - counts_split[sp] / n,
        )
        for m in members:
            split_labels[m] = best_split
            cluster_ids[m] = cid
        counts_split[best_split] += len(members)

    out = df_107.copy()
    out["cluster_id"] = cluster_ids
    out["ood_split"] = split_labels

    # Zero-trust leakage audit across train vs val/test
    idx_train = np.where(out["ood_split"] == "train")[0]
    idx_val = np.where(out["ood_split"] == "val")[0]
    idx_test = np.where(out["ood_split"] == "test")[0]

    def _max_cross_sim(idx_a: np.ndarray, idx_b: np.ndarray) -> Dict[str, float]:
        max_id = 0.0
        for i in idx_b:
            m = (mat[idx_a] == mat[i]).mean(axis=1).max()
            if m > max_id:
                max_id = float(m)
        # Exact shared 18-mer check
        set_a_18 = set()
        for i in idx_a:
            set_a_18.update(_kmer_set(cores[i], shared_exact_kmer))
        shared_18 = 0
        for j in idx_b:
            if any(km in set_a_18 for km in _kmer_set(cores[j], shared_exact_kmer)):
                shared_18 += 1
        # Exact max 6-mer Jaccard
        max_j6 = 0.0
        for j in idx_b:
            sj = k6_sets[j]
            lj = len(sj)
            for i in idx_a:
                inter = len(sj & k6_sets[i])
                jac = inter / (lj + len(k6_sets[i]) - inter)
                if jac > max_j6:
                    max_j6 = jac
        return {
            "max_positional_identity": round(max_id, 4),
            "max_6mer_jaccard": round(max_j6, 4),
            "shared_18mer_sequences": int(shared_18),
        }

    audit = {
        "total_sequences": n,
        "num_clusters": len(clusters_ordered),
        "largest_cluster_size": len(clusters_ordered[0]),
        "median_cluster_size": float(np.median([len(c) for c in clusters_ordered])),
        "split_counts": counts_split,
        "thresholds": {
            "identity_threshold": identity_threshold,
            "jaccard_k6_threshold": jaccard_k6_threshold,
            "shared_exact_kmer": shared_exact_kmer,
        },
        "train_vs_test_leakage_audit": _max_cross_sim(idx_train, idx_test),
        "train_vs_val_leakage_audit": _max_cross_sim(idx_train, idx_val),
        "val_vs_test_leakage_audit": _max_cross_sim(idx_val, idx_test),
    }
    return out, audit


def audit_107_vs_130_overlap(df_107: pd.DataFrame, df_130: pd.DataFrame, k: int = 20) -> Dict:
    """Audit exact k-mer overlap between 107-nt Round 1 and 130-nt Round 2 private test."""
    kmers_107 = set()
    for s in df_107["variable_core"]:
        kmers_107.update(_kmer_set(s, k))
    n_overlap = 0
    zero_overlap_mask = []
    for s in df_130["variable_core"]:
        has_ov = any(km in kmers_107 for km in _kmer_set(s, k))
        if has_ov:
            n_overlap += 1
        zero_overlap_mask.append(not has_ov)
    return {
        "n_107": len(df_107),
        "n_130": len(df_130),
        "k": k,
        "n_130_with_shared_20mer": n_overlap,
        "n_130_strict_zero_20mer_overlap": int(sum(zero_overlap_mask)),
        "zero_overlap_mask": zero_overlap_mask,
    }


def generate_and_save_splits(raw_dir: Path = RAW_DATA_DIR, splits_dir: Path = SPLITS_DIR) -> Dict:
    """Build deterministic zero-leakage splits and dataset provenance manifest."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    df_107 = load_openvaccine_107(raw_dir, sn_filter_only=True)
    df_107_split, audit_107 = build_strict_cluster_splits(df_107)

    # Save lightweight split assignment table (id, sequence, cluster_id, ood_split)
    split_df = df_107_split[["ID", "sequence", "variable_core", "cluster_id", "ood_split"]].copy()
    split_df.to_csv(splits_dir / "openvaccine_107_cluster_splits.csv", index=False)

    # Audit 107 -> 130 Length+Round OOD
    df_130 = load_openvaccine_130(raw_dir, private_test_only=True)
    ov_130 = audit_107_vs_130_overlap(df_107, df_130, k=20)
    df_130_meta = df_130[["ID", "sequence", "variable_core"]].copy()
    df_130_meta["strict_zero_20mer_overlap"] = ov_130["zero_overlap_mask"]
    df_130_meta.to_csv(splits_dir / "openvaccine_130_ood_meta.csv", index=False)

    # Provenance hashes for all raw primary experimental datasets
    raw_files = [
        "RYOS_FULL_23Jul2021.json.zip",
        "Kaggle_RYOS_trainset.csv",
        "persist_constructs.tsv",
        "233x_sequences_degdata_081120.csv",
        "collated_predictions_all_models_233x.csv",
        "ribonanza_2a3_dms_1000seqs.csv",
        "DegScore2.1_coeffs.txt",
        "rna_turner2004.par",
        "codon_usage_freq_table_human.csv",
        "covid_spike.fasta",
        "firefly_luciferase_P08659.fasta",
        "human_epo_P01588.fasta",
        "vzv_ge_P09259.fasta",
    ]
    hashes = {}
    for fname in raw_files:
        p = raw_dir / fname
        if p.exists():
            hashes[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    manifest = {
        "provenance_sha256": hashes,
        "openvaccine_107_cluster_ood": audit_107,
        "openvaccine_130_length_round_ood": {
            k: v for k, v in ov_130.items() if k != "zero_overlap_mask"
        },
    }
    (splits_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    manifest = generate_and_save_splits()
    print(json.dumps(manifest, indent=2))
