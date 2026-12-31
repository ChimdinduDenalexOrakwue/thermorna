"""Comprehensive unit & scientific integrity tests for ThermoRNA."""

from __future__ import annotations

import ast
import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest
import thermorna_rs

from thermorna.data import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_DIR,
    load_openvaccine_107,
    load_openvaccine_130,
    load_persist_233,
    load_ribonanza_subset,
    load_therapeutic_proteins,
    sha256_file,
    translate_rna,
)
from thermorna.features import assign_bprna_loop_types, load_degscore21_coeffs
from thermorna.metrics import (
    bootstrap_sequence_metrics,
    mcrmse_from_arrays,
    paired_bootstrap_delta_mcrmse,
)
from thermorna.validation import (
    TOTAL_EXPECTED_PAIRED_COMPARISONS,
    validate_cross_dataset_zero_shot,
    validate_persist_paired_bootstrap_comparisons,
)

# Canonical human Erythropoietin (UniProt P01588) for standalone Pareto tests when raw FASTAs are absent
HEPO_UNIPROT_P01588 = (
    "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVW"
    "QGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKL"
    "YTGEACRTGDR"
)


def test_dataset_provenance_and_integrity() -> None:
    manifest = json.loads((SPLITS_DIR / "dataset_manifest.json").read_text())
    if not (RAW_DATA_DIR / "Kaggle_RYOS_trainset.csv").exists():
        pytest.skip("Raw external datasets not downloaded locally; see README.md")
    for fname, meta in manifest["provenance_sha256"].items():
        p = RAW_DATA_DIR / fname
        assert p.exists(), f"Missing primary dataset file: {fname}"
        assert sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {fname}"

    df107 = load_openvaccine_107(sn_filter_only=True)
    df130 = load_openvaccine_130(private_test_only=True)
    pc = load_persist_233()
    rib = load_ribonanza_subset()
    assert len(df107) == 1589
    assert len(df130) == 1172
    assert len(pc) == 233
    assert len(rib) == 2000


def test_strict_ood_zero_leakage() -> None:
    manifest = json.loads((SPLITS_DIR / "dataset_manifest.json").read_text())
    audit = manifest["openvaccine_107_cluster_ood"]
    for key in ("train_vs_test_leakage_audit", "train_vs_val_leakage_audit", "val_vs_test_leakage_audit"):
        rec = audit[key]
        assert rec["max_positional_identity"] < 0.50, f"Leakage in {key}: {rec}"
        assert rec["max_6mer_jaccard"] < 0.25, f"6-mer leakage in {key}: {rec}"
        assert rec["shared_18mer_sequences"] == 0, f"18-mer leakage in {key}: {rec}"


@pytest.mark.parametrize("temp_c", [24.0, 37.0, 50.0])
def test_rust_7state_conservation_and_multitemp_standalone(temp_c: float) -> None:
    """Verify exact 7-state Boltzmann conservation and MFE consistency with zero external datasets."""
    seqs = [
        "GGAAACGAAACGCCGAAACGGAA",
        "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA",
        "GGAAAGAGAGCUUCGGCUCUCUAAAGGGAAACCCUUUGGGCGAAAGCCAAACCGGAAAGCCGGAAAAGAAACAACAACAACAAC",
    ]
    for s in seqs:
        rr = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-4, True)
        assert rr["max_conservation_error"] < 1e-11
        assert rr["ensemble_dg"] <= rr["mfe_dg"] + 1e-6
        p_unp_r = np.asarray(rr["p_unpaired"], dtype=np.float64)
        sum_loops = (
            np.asarray(rr["p_ext"])
            + np.asarray(rr["p_hp"])
            + np.asarray(rr["p_bulge"])
            + np.asarray(rr["p_int"])
            + np.asarray(rr["p_ml"])
        )
        assert float(np.max(np.abs(sum_loops - p_unp_r))) < 1e-11

    batch = thermorna_rs.extract_batch_multitemp_py(seqs, 0, 1e-3, 2)
    assert len(batch) == len(seqs)
    for rec, s in zip(batch, seqs):
        assert rec["length"] == len(s)
        assert rec["num_features"] == thermorna_rs.NUM_THERMO_FEATURES
        assert rec["max_conservation_error_37"] < 1e-11


@pytest.mark.parametrize("temp_c", [24.0, 37.0, 50.0])
def test_rust_turner2004_parity_and_conservation(temp_c: float) -> None:
    RNA = pytest.importorskip("RNA")
    if not (RAW_DATA_DIR / "Kaggle_RYOS_trainset.csv").exists():
        pytest.skip("OpenVaccine raw dataset not downloaded locally; see README.md")
    df107 = load_openvaccine_107(sn_filter_only=True)
    seqs = df107["sequence"].iloc[:10].tolist()
    maes = []
    corrs = []
    for s in seqs:
        md = RNA.md()
        md.temperature = temp_c
        md.dangles = 2
        fc = RNA.fold_compound(s, md)
        ss_v, mfe_v = fc.mfe()
        fc.exp_params_rescale(mfe_v)
        _, ens_v = fc.pf()
        bpp_v = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
        p_unp_v = 1.0 - (bpp_v + bpp_v.T).sum(axis=1)

        rr = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-4, True)
        assert rr["max_conservation_error"] < 1e-11
        assert abs(rr["ensemble_dg"] - ens_v) < 0.25
        p_unp_r = np.asarray(rr["p_unpaired"], dtype=np.float64)
        mae = float(np.mean(np.abs(p_unp_r - p_unp_v)))
        corr = float(np.corrcoef(p_unp_r, p_unp_v)[0, 1])
        maes.append(mae)
        corrs.append(corr)
        assert mae < 0.05
        assert corr > 0.97
        sum_loops = (
            np.asarray(rr["p_ext"])
            + np.asarray(rr["p_hp"])
            + np.asarray(rr["p_bulge"])
            + np.asarray(rr["p_int"])
            + np.asarray(rr["p_ml"])
        )
        assert float(np.max(np.abs(sum_loops - p_unp_r))) < 1e-11
    assert float(np.mean(maes)) < 0.006
    assert float(np.mean(corrs)) > 0.995


def test_thermal_melting_monotonicity() -> None:
    seq = "GGAAAUUAUUAUUAUUAAAGAAUAAUAAUAAUAAUUUCCAAA"
    r24 = thermorna_rs.fold_partition_py(seq, 24.0, 0, 1e-4, False)
    r37 = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, False)
    r50 = thermorna_rs.fold_partition_py(seq, 50.0, 0, 1e-4, False)
    assert r50["aup"] > r37["aup"] > r24["aup"]
    assert r50["ensemble_dg"] > r37["ensemble_dg"] > r24["ensemble_dg"]


def test_long_mrna_banded_no_overflow() -> None:
    if (RAW_DATA_DIR / "persist_constructs.tsv").exists():
        pc = load_persist_233()
        egfp_rows = pc[pc["SequenceID"].astype(str) == "130006D1"]
        assert len(egfp_rows) == 1
        seq = str(egfp_rows.iloc[0]["RNA.sequence"])
        assert len(seq) == 1215
    else:
        seq = thermorna_rs.design_cai_optimal_py(HEPO_UNIPROT_P01588)
        assert len(seq) == 3 * len(HEPO_UNIPROT_P01588)
    r37 = thermorna_rs.fold_partition_py(seq, 37.0, 180, 1e-3, False)
    r50 = thermorna_rs.fold_partition_py(seq, 50.0, 180, 1e-3, False)
    assert np.isfinite(r37["ensemble_dg"]) and r37["ensemble_dg"] < -100.0
    assert r37["max_conservation_error"] < 1e-11
    assert r50["max_conservation_error"] < 1e-11
    assert r50["aup"] > r37["aup"]


def test_degscore_loop_assignment_and_coeffs() -> None:
    assert assign_bprna_loop_types("..((...))..") == "EESSHHHSSEE"
    assert assign_bprna_loop_types("((.(...).))") == "SSISHHHSISS"
    assert assign_bprna_loop_types("((.(...)))") == "SSBSHHHSSS"
    if (RAW_DATA_DIR / "DegScore2.1_coeffs.txt").exists():
        coeffs = load_degscore21_coeffs()
        assert coeffs.shape == (250,)


def test_pareto_designer_lossless_and_pareto_gain() -> None:
    if (RAW_DATA_DIR / "human_epo_P01588.fasta").exists() and (RAW_DATA_DIR / "persist_constructs.tsv").exists():
        prots = load_therapeutic_proteins()
        hepo = prots["hEPO"]["protein"]
    else:
        hepo = HEPO_UNIPROT_P01588
    suite = thermorna_rs.run_pareto_design_suite_py(hepo, 120, 2)
    assert len(suite) >= 10
    for rec in suite:
        assert translate_rna(rec["sequence"]) == hepo
        assert rec["max_conservation_error"] < 1e-11
    cai_base = next(r for r in suite if r["label"] == "CAI-Optimal")
    cai_open = next(r for r in suite if r["label"] == "CAI-Optimal (HP<=4, 5'-Open)")
    assert cai_base["sequence"] != cai_open["sequence"]
    assert cai_open["max_homopolymer"] <= 4
    thermo_best = min(
        (r for r in suite if r["label"].startswith("ThermoRNA-Pareto")),
        key=lambda r: r["hyd_per_nt_50"],
    )
    assert thermo_best["hyd_per_nt_50"] < cai_base["hyd_per_nt_50"] * 0.85
    assert thermo_best["max_homopolymer"] <= 4


def test_bootstrap_metrics_and_two_sided_paired_test() -> None:
    rng = np.random.default_rng(0)
    yt = rng.normal(0.5, 0.3, size=(40, 20, 3)).astype(np.float32)
    yp = yt + rng.normal(0.0, 0.1, size=yt.shape).astype(np.float32)
    yp_worse = yt + rng.normal(0.0, 0.25, size=yt.shape).astype(np.float32)
    res = bootstrap_sequence_metrics(yt, yp, ["a", "b", "c"], n_boot=200, seed=42)
    mc, _ = mcrmse_from_arrays(yt, yp)
    assert abs(res["mcrmse"] - mc) < 1e-6
    assert res["mcrmse_ci95"][0] < res["mcrmse"] < res["mcrmse_ci95"][1]

    # Two-sided paired bootstrap must be symmetric under swapping model and baseline
    p_fwd = paired_bootstrap_delta_mcrmse(yt, yp, yp_worse, n_boot=500, seed=42)
    p_rev = paired_bootstrap_delta_mcrmse(yt, yp_worse, yp, n_boot=500, seed=42)
    assert abs(p_fwd["delta_mcrmse"] + p_rev["delta_mcrmse"]) < 1e-6
    assert abs(p_fwd["p_value_two_sided"] - p_rev["p_value_two_sided"]) < 1e-9
    assert abs(p_fwd["p_value_two_sided"] - 2.0 / 501.0) < 1e-9


def test_zero_pii_and_no_hardcoded_user_paths() -> None:
    patterns = [re.compile("/" + "Users/"), re.compile("/" + r"home/[a-zA-Z0-9_-]+/")]
    scan_dirs = [PROJECT_ROOT / "src", PROJECT_ROOT / "scripts", PROJECT_ROOT / "rust" / "src", PROJECT_ROOT / "tests"]
    files = [PROJECT_ROOT / "README.md", PROJECT_ROOT / "verify_thermorna.py"]
    for d in scan_dirs:
        if d.exists():
            files.extend(d.rglob("*.py"))
            files.extend(d.rglob("*.rs"))
    for f in files:
        if not f.exists():
            continue
        txt = f.read_text(errors="ignore")
        for pat in patterns:
            assert not pat.search(txt), f"Hardcoded user path {pat.pattern} found in {f.name}"


def _load_real_cross_dataset_json() -> dict:
    cross_path = PROJECT_ROOT / "results" / "cross_dataset_zero_shot.json"
    return json.loads(cross_path.read_text())


def test_cross_dataset_validator_accepts_valid_artifact() -> None:
    cross = _load_real_cross_dataset_json()
    ok, errors, summary = validate_cross_dataset_zero_shot(cross)
    assert ok, f"Expected archived cross_dataset_zero_shot.json to pass, got errors={errors}"
    assert errors == []
    assert summary["paired_valid"] is True
    assert summary["n_valid_pairs"] == TOTAL_EXPECTED_PAIRED_COMPARISONS == 12


def test_cross_dataset_validator_rejects_missing_and_renamed_null_records() -> None:
    base = _load_real_cross_dataset_json()

    # 1. Missing paired_bootstrap_comparisons
    missing = copy.deepcopy(base)
    del missing["persist_233_zero_shot"]["paired_bootstrap_comparisons"]
    ok, errors, n_valid = validate_persist_paired_bootstrap_comparisons(missing["persist_233_zero_shot"])
    assert not ok and n_valid == 0 and any("missing" in e for e in errors)

    # 2. Renamed every comparison key + null in every statistic field (external auditor exploit)
    renamed_null = copy.deepcopy(base)
    pbc = renamed_null["persist_233_zero_shot"]["paired_bootstrap_comparisons"]
    for grp_name in list(pbc.keys()):
        pbc[grp_name] = {
            f"renamed_pair_{idx}": {
                "n": None,
                "n_boot": None,
                "delta_pearson_r": None,
                "delta_pearson_ci95": None,
                "p_value_two_sided_pearson": None,
                "delta_spearman_rho": None,
                "delta_spearman_ci95": None,
                "p_value_two_sided_spearman": None,
            }
            for idx in range(len(pbc[grp_name]))
        }
    ok, errors, n_valid = validate_persist_paired_bootstrap_comparisons(renamed_null["persist_233_zero_shot"])
    assert not ok and n_valid == 0
    assert any("missing comparisons" in e for e in errors)
    assert any("unexpected/renamed comparisons" in e for e in errors)

    # 3. Single renamed key with otherwise valid stats must fail
    single_rename = copy.deepcopy(base)
    whole = single_rename["persist_233_zero_shot"]["paired_bootstrap_comparisons"]["whole_amplicon_n193_paired_bootstrap"]
    whole["ridge_vs_vienna_renamed"] = whole.pop("ridge_vs_vienna")
    ok, errors, n_valid = validate_persist_paired_bootstrap_comparisons(single_rename["persist_233_zero_shot"])
    assert not ok and n_valid == 11
    assert any("ridge_vs_vienna" in e for e in errors)


@pytest.mark.parametrize(
    "mutator_name,mutator",
    [
        (
            "null_delta",
            lambda e: e.__setitem__("delta_pearson_r", None),
        ),
        (
            "bool_delta",
            lambda e: e.__setitem__("delta_pearson_r", True),
        ),
        (
            "nan_delta",
            lambda e: e.__setitem__("delta_spearman_rho", float("nan")),
        ),
        (
            "inf_ci",
            lambda e: e.__setitem__("delta_pearson_ci95", [float("-inf"), 0.5]),
        ),
        (
            "pvalue_above_one",
            lambda e: e.__setitem__("p_value_two_sided_pearson", 1.5),
        ),
        (
            "pvalue_negative",
            lambda e: e.__setitem__("p_value_two_sided_spearman", -0.1),
        ),
        (
            "inverted_ci",
            lambda e: e.__setitem__("delta_pearson_ci95", [0.1, -0.1]),
        ),
        (
            "delta_outside_ci",
            lambda e: e.__setitem__("delta_pearson_ci95", [0.5, 0.6]),
        ),
        (
            "wrong_n_boot",
            lambda e: e.__setitem__("n_boot", 1000),
        ),
        (
            "wrong_sample_size",
            lambda e: e.__setitem__("n", 69),
        ),
        (
            "bool_sample_size",
            lambda e: e.__setitem__("n", True),
        ),
        (
            "inconsistent_delta",
            lambda e: e.update({"delta_pearson_r": 0.25, "delta_pearson_ci95": [0.20, 0.30]}),
        ),
    ],
)
def test_cross_dataset_validator_rejects_malformed_statistics(mutator_name: str, mutator) -> None:
    corrupted = _load_real_cross_dataset_json()
    entry = corrupted["persist_233_zero_shot"]["paired_bootstrap_comparisons"][
        "whole_amplicon_n193_paired_bootstrap"
    ]["ridge_vs_nullrecurrent"]
    mutator(entry)
    ok, errors, summary = validate_cross_dataset_zero_shot(corrupted)
    assert not ok, f"Validator failed to reject malformed fixture: {mutator_name}"
    assert summary["paired_valid"] is False
    assert summary["n_valid_pairs"] == 11
    assert len(errors) >= 1


def test_verifier_has_no_assert_statements_for_python_OB_safety() -> None:
    for rel in ("verify_thermorna.py", "src/thermorna/validation.py"):
        path = PROJECT_ROOT / rel
        tree = ast.parse(path.read_text(), filename=str(path))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert asserts == [], f"Found assert statements in {rel} at lines {asserts}; unsafe under python -OB"
