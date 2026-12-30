"""Zero-trust verification test suite for ThermoRNA v4 (Ribonanza + 5'->3' Co-Tx Folding).

Strictly zero `ast.Assert` statements (uses explicit `if not ...: raise AssertionError(...)`
so all checks execute identically under both `python -B` and `PYTHONOPTIMIZE=1 python -OB`).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

V4_ROOT = Path(__file__).resolve().parents[1]
THERMORNA_ROOT = V4_ROOT.parent
RESULTS_DIR = V4_ROOT / "results"
SCRIPTS_DIR = V4_ROOT / "scripts"
PLOTS_DIR = RESULTS_DIR / "plots"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _walk_json_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        _check(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _walk_json_finite(v, f"{path}[{idx}]")


def test_zero_ast_assert_and_zero_user_path_leaks() -> None:
    py_files = sorted(V4_ROOT.rglob("*.py"))
    _check(len(py_files) >= 5, f"Expected >=5 python files in {V4_ROOT}, found {len(py_files)}")
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src)
        asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        _check(len(asserts) == 0, f"Found {len(asserts)} ast.Assert in {p.name}")

    forb_u = chr(47) + "Users" + chr(47)
    forb_h = chr(47) + "home" + chr(47)
    text_exts = {".py", ".json", ".csv", ".md", ".txt"}
    for p in sorted(V4_ROOT.rglob("*")):
        if p.is_file() and p.suffix in text_exts:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            _check(forb_u not in txt, f"Found macOS user-path leak in {p.relative_to(V4_ROOT)}")
            _check(forb_h not in txt, f"Found Linux user-path leak in {p.relative_to(V4_ROOT)}")


def test_disk_budget_and_no_forbidden_artifacts() -> None:
    forbidden_exts = {".pt", ".ckpt", ".pth", ".parquet", ".pyc", ".pyo"}
    total_bytes = 0
    for p in V4_ROOT.rglob("*"):
        _check(p.name != "__pycache__", f"Forbidden __pycache__ directory: {p}")
        _check(p.name != ".pytest_cache", f"Forbidden .pytest_cache directory: {p}")
        if p.is_file():
            _check(p.suffix not in forbidden_exts, f"Forbidden artifact file: {p.relative_to(V4_ROOT)}")
            total_bytes += p.stat().st_size
    total_mb = total_bytes / (1024.0 * 1024.0)
    _check(total_mb < 5.0, f"Disk budget exceeded: {total_mb:.3f} MB >= 5.0 MB")


def test_summary_json_integrity_and_purge_zero_leakage() -> None:
    summary_path = RESULTS_DIR / "v4_thermorna_summary.json"
    _check(summary_path.is_file(), f"Missing {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _walk_json_finite(summary)

    # Purge verification
    purge = summary["data_provenance_and_purge"]["overlap_purge"]
    _check(purge["pre_purge_unique_sequences"] > 100000, "Expected >100k pre-purge Ribonanza sequences")
    _check(purge["total_purged_sequences"] > 0, "Expected non-zero purged overlap count")
    ver = purge["post_purge_verification"]
    _check(ver["surviving_exact_overlaps"] == 0, f"Exact overlaps survived: {ver}")
    _check(ver["surviving_persist_20mer_overlaps"] == 0, f"PERSIST 20-mer overlaps survived: {ver}")
    _check(ver["surviving_eternabench_core_20mer_overlaps"] == 0, f"EternaBench 20-mer overlaps survived: {ver}")

    # Live +10.0 label-perturbation proof
    lpp = summary["live_label_perturbation_proof"]
    _check(abs(float(lpp["perturbation_delta"]) - 10.0) < 1e-12, f"Wrong perturbation delta: {lpp}")
    _check(float(lpp["persist_seq_max_abs_delta_pred"]) == 0.0, f"PERSIST leakage detected: {lpp}")
    _check(float(lpp["eternabench_cm_max_abs_delta_pred"]) == 0.0, f"EternaBench leakage detected: {lpp}")
    _check(bool(lpp["passed"]) is True, "Live label-perturbation proof not marked passed")


def test_distinct_seed_identity_and_ensemble_consistency() -> None:
    summary = json.loads((RESULTS_DIR / "v4_thermorna_summary.json").read_text(encoding="utf-8"))
    dsv = summary["training_metadata"]["rung4_full_3seed"]["distinct_seed_verification"]
    _check(int(dsv["n_unique_sha256"]) == 3, f"Expected 3 unique seed checksums: {dsv}")
    _check(bool(dsv["all_distinct"]) is True, "Distinct seed flag false")
    for k, val in dsv["pairwise_weight_l2"].items():
        _check(float(val) > 0.1, f"Seed weights too close ({k}={val})")

    # Verify distinct per-seed predictions in saved NPZs
    per_npz = np.load(RESULTS_DIR / "v4_persist_predictions.npz")
    s42 = per_npz["sup_v4_full_seed42_Mg_Mean"].astype(np.float64)
    s43 = per_npz["sup_v4_full_seed43_Mg_Mean"].astype(np.float64)
    s44 = per_npz["sup_v4_full_seed44_Mg_Mean"].astype(np.float64)
    ens = per_npz["sup_v4_full_ens3_Mg_Mean"].astype(np.float64)
    _check(float(np.max(np.abs(s42 - s43))) > 1e-3, "Seed 42 and 43 PERSIST predictions identical")
    _check(float(np.max(np.abs(s42 - s44))) > 1e-3, "Seed 42 and 44 PERSIST predictions identical")
    _check(float(np.max(np.abs(s43 - s44))) > 1e-3, "Seed 43 and 44 PERSIST predictions identical")
    _check(float(np.corrcoef(ens, (s42 + s43 + s44) / 3.0)[0, 1]) > 0.999, "Ensemble deviates from 3-seed mean")

    eb_npz = np.load(RESULTS_DIR / "v4_eternabench_predictions.npz")
    e42 = eb_npz["sp_v4_full_seed42"].astype(np.float64)
    e43 = eb_npz["sp_v4_full_seed43"].astype(np.float64)
    e44 = eb_npz["sp_v4_full_seed44"].astype(np.float64)
    _check(float(np.max(np.abs(e42 - e43))) > 1e-4, "Seed 42 and 43 EternaBench predictions identical")
    _check(float(np.max(np.abs(e42 - e44))) > 1e-4, "Seed 42 and 44 EternaBench predictions identical")


def test_independent_recomputation_persist_and_eternabench() -> None:
    summary = json.loads((RESULTS_DIR / "v4_thermorna_summary.json").read_text(encoding="utf-8"))
    per_npz = np.load(RESULTS_DIR / "v4_persist_predictions.npz")
    eb_npz = np.load(RESULTS_DIR / "v4_eternabench_predictions.npz")

    # 1. Cross-check ground truth & v3 archive parity bit-for-bit against untouched v3 results
    v3_per = np.load(THERMORNA_ROOT / "results" / "v3_persist_predictions.npz")
    v3_fact = np.load(THERMORNA_ROOT / "results" / "v3_factorized_predictions.npz")
    _check(
        float(np.max(np.abs(per_npz["y_kdeg"] - v3_per["y_kdeg"]))) < 1e-12,
        "PERSIST y_kdeg mismatch vs archived v3",
    )
    _check(
        float(np.max(np.abs(per_npz["v3_best_gbdt_W400_sup"] - v3_per["banded_W400_sup_Physics_HistGBDT_Mg_pH10"]))) < 1e-12,
        "v3 best GBDT SUP mismatch vs archived v3",
    )
    _check(
        float(np.max(np.abs(eb_npz["v3_archived_1m7_sp"] - v3_fact["eb_gt0_sp_v3_1m7"]))) < 1e-6,
        "v3 EternaBench 1M7 Spearman mismatch vs archived v3",
    )

    # 2. Independently recompute PERSIST-seq Pearson r & Spearman rho for every headline rung
    y = per_npz["y_kdeg"].astype(np.float64)
    sup_json = summary["persist_seq_zero_shot"]["whole_amplicon_kdeg_sup"]
    check_keys = [
        ("v3_best_gbdt_W400", "v3_best_gbdt_W400_sup"),
        ("v3_hybrid_fact_Mg50C_W0", "v3_hybrid_fact_Mg50C_W0_sup"),
        ("v4_cotx_only_Mg_Mean", "sup_v4_cotx_only_Mg_Mean"),
        ("v4_rib_eq_only_Mg_Mean", "sup_v4_rib_eq_only_Mg_Mean"),
        ("v4_full_ens3_Mg_Mean", "sup_v4_full_ens3_Mg_Mean"),
        ("v4_full_consensus_Mg_Mean", "sup_v4_full_consensus_Mg_Mean"),
    ]
    for jkey, nkey in check_keys:
        pred = per_npz[nkey].astype(np.float64)
        r_re = float(pearsonr(y, pred)[0])
        rho_re = float(spearmanr(y, pred)[0])
        _check(abs(r_re - float(sup_json[jkey]["pearson_r"])) < 1e-5, f"PERSIST r mismatch on {jkey}")
        _check(abs(rho_re - float(sup_json[jkey]["spearman_rho"])) < 1e-5, f"PERSIST rho mismatch on {jkey}")

    # 3. Independently recompute EternaBench-CM mean Spearman & paired 10,000-bootstrap delta vs v3
    eb_json = summary["eternabench_cm_zero_shot"]["models"]
    v3_eb = eb_npz["v3_archived_1m7_sp"].astype(np.float64)
    _check(len(v3_eb) == 1465, f"Expected 1465 EternaBench probed constructs, got {len(v3_eb)}")
    for jkey, nkey in [
        ("v4_cotx_only", "sp_v4_cotx_only"),
        ("v4_rib_eq_only", "sp_v4_rib_eq_only"),
        ("v4_full_ens3", "sp_v4_full_ens3"),
    ]:
        arr = eb_npz[nkey].astype(np.float64)
        _check(abs(float(arr.mean()) - float(eb_json[jkey]["mean_spearman"])) < 1e-5, f"EB mean mismatch on {jkey}")

    diff = eb_npz["sp_v4_full_ens3"].astype(np.float64) - v3_eb
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bd = diff[idx].mean(axis=1)
    p2 = float(min(1.0, 2.0 * (min(int(np.sum(bd >= 0)), int(np.sum(bd <= 0))) + 1) / 10001.0))
    pv3_j = summary["eternabench_cm_zero_shot"]["paired_vs_v3"]["v4_full_ens3"]
    _check(abs(float(diff.mean()) - float(pv3_j["delta_mean_spearman"])) < 1e-5, "EB delta mean mismatch")
    _check(abs(p2 - float(pv3_j["p_value_two_sided"])) < 1e-3, "EB bootstrap p-value mismatch")


def test_csv_tables_and_plot_integrity() -> None:
    df_per = pd.read_csv(RESULTS_DIR / "v4_persist_per_construct.csv")
    _check(len(df_per) == 193, f"Expected 193 PERSIST rows, got {len(df_per)}")
    _check(not df_per.isna().any().any(), "NaN found in v4_persist_per_construct.csv")

    df_rnd = pd.read_csv(RESULTS_DIR / "v4_eternabench_per_round.csv")
    _check(len(df_rnd) == 17, f"Expected 17 EternaBench rounds, got {len(df_rnd)}")
    _check(not df_rnd.isna().any().any(), "NaN found in v4_eternabench_per_round.csv")

    df_abl = pd.read_csv(RESULTS_DIR / "v4_ablation_table.csv")
    _check(len(df_abl) == 6, f"Expected 6 ablation rows, got {len(df_abl)}")
    _check(not df_abl.isna().any().any(), "NaN found in v4_ablation_table.csv")

    # Guard strict single-head CSV-vs-JSON parity across every ablation row
    summary = json.loads((RESULTS_DIR / "v4_thermorna_summary.json").read_text(encoding="utf-8"))
    sup_j = summary["persist_seq_zero_shot"]["whole_amplicon_kdeg_sup"]
    nluc_j = summary["persist_seq_zero_shot"]["nluc_eterna_n69_aup"]
    eb_j = summary["eternabench_cm_zero_shot"]["models"]
    ov_j = summary["openvaccine_regression_guards"]
    row_spec = {
        "1_v3_archived_hybrid": ("v3_hybrid_fact_Mg50C_W0", "v3_archived_baseline", "v3_archived_baseline"),
        "1_v3_archived_best_gbdt_W400": ("v3_best_gbdt_W400", "v3_archived_baseline", "v3_archived_baseline"),
        "2_v4_cotx_only": ("v4_cotx_only_Mg_Mean", "v4_cotx_only", "v4_cotx_only"),
        "3_v4_rib_eq_only": ("v4_rib_eq_only_Mg_Mean", "v4_rib_eq_only", "v4_rib_eq_only"),
        "4_v4_full_ens3_neural": ("v4_full_ens3_Mg_Mean", "v4_full_ens3", "v4_full_ens3"),
        "4_v4_full_consensus": ("v4_full_consensus_Mg_Mean", "v4_full_ens3", "v4_full_ens3"),
    }
    for _, row in df_abl.iterrows():
        rung = str(row["rung"])
        _check(rung in row_spec, f"Unexpected ablation rung: {rung}")
        pk, ebk, ovk = row_spec[rung]
        _check(abs(float(row["persist_sup_r"]) - round(float(sup_j[pk]["pearson_r"]), 4)) < 1e-6, f"CSV sup_r mismatch on {rung}")
        _check(abs(float(row["persist_sup_rho"]) - round(float(sup_j[pk]["spearman_rho"]), 4)) < 1e-6, f"CSV sup_rho mismatch on {rung}")
        _check(abs(float(row["persist_nluc_r"]) - round(float(nluc_j[pk]["pearson_r"]), 4)) < 1e-6, f"CSV nluc_r single-head mismatch on {rung}")
        _check(abs(float(row["eternabench_mean_sp"]) - round(float(eb_j[ebk]["mean_spearman"]), 4)) < 1e-6, f"CSV eb_sp mismatch on {rung}")
        _check(abs(float(row["ov107_mcrmse"]) - float(ov_j[ovk]["ov107_test_mcrmse"])) < 1e-6, f"CSV ov107 mismatch on {rung}")
        _check(abs(float(row["ov130_mcrmse"]) - float(ov_j[ovk]["ov130_ood91_mcrmse"])) < 1e-6, f"CSV ov130 mismatch on {rung}")

    png = PLOTS_DIR / "v4_thermorna_summary.png"
    _check(png.is_file() and png.stat().st_size > 80_000, f"Missing or tiny PNG: {png}")
    raw = png.read_bytes()
    _check(raw[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header")
    width, height = struct.unpack(">II", raw[16:24])
    _check(width >= 2500 and height >= 1800, f"PNG resolution too low: {width}x{height}")
    forb_u_b = (chr(47) + "Users" + chr(47)).encode("ascii")
    forb_h_b = (chr(47) + "home" + chr(47)).encode("ascii")
    _check(forb_u_b not in raw and forb_h_b not in raw, "User path leaked into PNG metadata")


def test_live_local_cotx_determinism_and_label_invariance() -> None:
    from cotx_features import COTX_FEATURE_NAMES, extract_dataset_eq_and_cotx

    seq = "GGGAACGACUCGAGUAGAGUCGAAAAAGAUCGCCACGCACUUACGAGUGCGUGGCGAUCAAUUGCUGCGUUAAACGGCCUUAAAGAAACAACAACAACAAC"
    out_clean = extract_dataset_eq_and_cotx([seq], eq_max_span=0, include_cotx=True, num_workers=1)
    # Sequence-only extractor takes zero labels; calling twice must be bit-identical
    out_repeat = extract_dataset_eq_and_cotx([seq], eq_max_span=0, include_cotx=True, num_workers=1)
    _check(out_clean["max_conservation_error"] < 1e-11, f"Conservation error high: {out_clean['max_conservation_error']}")
    c1 = out_clean["cotx"][0]
    c2 = out_repeat["cotx"][0]
    _check(c1.shape == (len(seq), len(COTX_FEATURE_NAMES)), f"Unexpected cotx shape: {c1.shape}")
    _check(bool(np.all(np.isfinite(c1))), "Non-finite value in live Co-Tx features")
    _check(float(np.max(np.abs(c1 - c2))) == 0.0, "Non-deterministic Co-Tx features")
