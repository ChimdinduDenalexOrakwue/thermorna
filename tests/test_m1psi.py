"""Unit and cross-validation tests for N1-methylpseudouridine (m1Psi) chemistry mode."""

from __future__ import annotations

import numpy as np
import pytest
import thermorna_rs

from thermorna.data import RAW_DATA_DIR, load_openvaccine_107


@pytest.mark.parametrize("temp_c", [24.0, 37.0, 50.0])
def test_canonical_bit_exact_and_vienna_parity(temp_c: float) -> None:
    RNA = pytest.importorskip("RNA")
    if not (RAW_DATA_DIR / "Kaggle_RYOS_trainset.csv").exists():
        pytest.skip("OpenVaccine raw dataset not present")
    df107 = load_openvaccine_107(sn_filter_only=True)
    seqs = df107["sequence"].iloc[:20].tolist()
    corrs = []
    for s in seqs:
        r_def = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-4, True)
        r_can = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-4, True, "canonical")
        assert r_def["chemistry"] == "canonical"
        assert r_can["chemistry"] == "canonical"
        assert r_def["mfe_dg"] == r_can["mfe_dg"]
        assert r_def["ensemble_dg"] == r_can["ensemble_dg"]
        assert r_def["aup"] == r_can["aup"]
        assert r_def["mfe_structure"] == r_can["mfe_structure"]
        assert np.array_equal(r_def["p_unpaired"], r_can["p_unpaired"])
        assert r_def["max_conservation_error"] <= 1e-13

        md = RNA.md()
        md.temperature = temp_c
        md.dangles = 2
        fc = RNA.fold_compound(s, md)
        _, mfe_v = fc.mfe()
        fc.exp_params_rescale(mfe_v)
        fc.pf()
        bpp_v = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
        p_unp_v = 1.0 - (bpp_v + bpp_v.T).sum(axis=1)
        corrs.append(float(np.corrcoef(np.asarray(r_def["p_unpaired"]), p_unp_v)[0, 1]))
    assert float(np.mean(corrs)) > 0.999


def test_m1psi_optical_melting_duplex_stabilization() -> None:
    """Verify Kierzek 2026 / Mauger 2019 / Dutta 2024 duplex stabilization trends at 37C."""
    duplex_hairpins = [
        ("UCAGUCAGUGAAAACUGACUGA", "(((((((((....)))))))))"),
        ("UCACUGAGUGAAAACUCAGUGA", "(((((((((....)))))))))"),
        ("UCAAUUAGUGAAAACUAAUUGA", "(((((((((....)))))))))"),
        ("UCAUUAAGUGAAAACUUAAUGA", "(((((((((....)))))))))"),
        ("UCAGUCAGUGAAAACUGGCUGA", "(((((((((....)))))))))"),
    ]
    for seq, ss in duplex_hairpins:
        dg_u = thermorna_rs.eval_structure(seq, ss, 37.0, "canonical")
        dg_m = thermorna_rs.eval_structure(seq, ss, 37.0, "m1psi")
        ddg = dg_m - dg_u
        assert -4.0 < ddg < -2.0, f"Unexpected m1Psi ddG={ddg:+.3f} on {seq}"


def test_m1psi_non_u_invariance() -> None:
    seq = "GGAAACGAAACGCCGAAACGGAA"
    for temp_c in [24.0, 37.0, 50.0]:
        ru = thermorna_rs.fold_partition_py(seq, temp_c, 0, 1e-4, True, "canonical")
        rm = thermorna_rs.fold_partition_py(seq, temp_c, 0, 1e-4, True, "m1psi")
        assert abs(ru["mfe_dg"] - rm["mfe_dg"]) < 1e-12
        assert abs(ru["ensemble_dg"] - rm["ensemble_dg"]) < 1e-12
        assert float(np.max(np.abs(np.asarray(ru["p_unpaired"]) - np.asarray(rm["p_unpaired"])))) < 1e-12


@pytest.mark.parametrize("temp_c", [37.0, 50.0])
def test_m1psi_7state_conservation_exact(temp_c: float) -> None:
    seqs = [
        "GCACUGAAACAGUGC",
        "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA",
        "GGAAAUUAUUAUUAUUAAAGAAUAAUAAUAAUAAUUUCCAAA",
        "GGAAAGAGAGCUUCGGCUCUCUAAAGGGAAACCCUUUGGGCGAAAGCCAAACCGGAAAGCCGGAAAAGAAACAACAACAACAAC",
    ]
    for seq in seqs:
        res = thermorna_rs.fold_partition_py(seq, temp_c, 0, 1e-4, True, "m1psi")
        assert res["chemistry"] == "m1psi"
        assert res["max_conservation_error"] <= 1e-13
        sum7 = (
            np.asarray(res["p_ext"])
            + np.asarray(res["p_hp"])
            + np.asarray(res["p_bulge"])
            + np.asarray(res["p_int"])
            + np.asarray(res["p_ml"])
            + np.asarray(res["p_paired_deep"])
            + np.asarray(res["p_paired_closing"])
        )
        assert float(np.max(np.abs(sum7 - 1.0))) <= 1e-13
        assert res["ensemble_dg"] <= res["mfe_dg"] + 1e-6


def test_m1psi_thermal_melting_and_invalid_chemistry() -> None:
    seq = "GGAAAUUAUUAUUAUUAAAGAAUAAUAAUAAUAAUUUCCAAA"
    r24 = thermorna_rs.fold_partition_py(seq, 24.0, 0, 1e-4, False, "m1psi")
    r37 = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, False, "m1psi")
    r50 = thermorna_rs.fold_partition_py(seq, 50.0, 0, 1e-4, False, "m1psi")
    assert r50["ensemble_dg"] > r37["ensemble_dg"] > r24["ensemble_dg"]
    assert r50["aup"] > r37["aup"] > r24["aup"]

    with pytest.raises(ValueError, match="Unknown chemistry"):
        thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, False, "invalid_mod")
