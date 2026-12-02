"""Strict schema and statistical consistency validators for ThermoRNA artifacts.

Uses explicit runtime checks (zero ``assert`` statements) so validation cannot be
bypassed under ``python -O`` / ``python -OB``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_N_BOOT = 5000
DELTA_CONSISTENCY_TOL = 1e-4

EXPECTED_PAIRED_ENTRY_KEYS = frozenset(
    {
        "n",
        "n_boot",
        "delta_pearson_r",
        "delta_pearson_ci95",
        "p_value_two_sided_pearson",
        "delta_spearman_rho",
        "delta_spearman_ci95",
        "p_value_two_sided_spearman",
    }
)

EXPECTED_PERSIST_PAIRED_COMPARISONS: Dict[str, Dict[str, Any]] = {
    "whole_amplicon_n193_paired_bootstrap": {
        "expected_n": 193,
        "metric_section": "in_solution_kdeg_pcr_sup",
        "metric_nested_key": "vs_kdeg_in_solution",
        "pairs": {
            "ridge_vs_nullrecurrent": (
                "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
                "Nullrecurrent SUP (Kaggle #1, Published)",
            ),
            "ridge_vs_kazuki2": (
                "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
                "Kazuki2 SUP (Kaggle #2, Published)",
            ),
            "ridge_vs_degscore21": (
                "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
                "DegScore 2.1 SUP (Published)",
            ),
            "ridge_vs_vienna": (
                "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
                "ViennaRNA SUP (Published)",
            ),
            "hybrid_50C_vs_nullrecurrent": (
                "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)",
                "Nullrecurrent SUP (Kaggle #1, Published)",
            ),
            "hybrid_50C_vs_vienna": (
                "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)",
                "ViennaRNA SUP (Published)",
            ),
            "ridge_vs_hybrid_50C": (
                "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
                "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)",
            ),
        },
    },
    "nluc_cds_n69_paired_bootstrap": {
        "expected_n": 69,
        "metric_section": "in_solution_nluc_cds_only",
        "metric_nested_key": None,
        "pairs": {
            "hybrid_pH10_vs_degscore21": (
                "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_pH10)",
                "DegScore 2.1 AUP (Published)",
            ),
            "hybrid_pH10_vs_kazuki2": (
                "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_pH10)",
                "Kazuki2 AUP (Kaggle #2, Published)",
            ),
            "hybrid_pH10_vs_nullrecurrent": (
                "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_pH10)",
                "Nullrecurrent AUP (Kaggle #1, Published)",
            ),
            "hybrid_50C_vs_degscore21": (
                "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_50C)",
                "DegScore 2.1 AUP (Published)",
            ),
            "hybrid_50C_vs_kazuki2": (
                "ThermoRNA-Hybrid AUP (Zero-Shot deg_Mg_50C)",
                "Kazuki2 AUP (Kaggle #2, Published)",
            ),
        },
    },
}

TOTAL_EXPECTED_PAIRED_COMPARISONS = sum(
    len(spec["pairs"]) for spec in EXPECTED_PERSIST_PAIRED_COMPARISONS.values()
)


def is_finite_real(value: Any) -> bool:
    """Return True iff value is a real finite int/float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_exact_int(value: Any) -> bool:
    """Return True iff value is an int (excluding bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _lookup_model_metric(
    persist_sec: Dict[str, Any],
    section_key: str,
    model_key: str,
    nested_key: Optional[str],
) -> Optional[Dict[str, Any]]:
    section = persist_sec.get(section_key)
    if not isinstance(section, dict):
        return None
    record = section.get(model_key)
    if not isinstance(record, dict):
        return None
    if nested_key is not None:
        record = record.get(nested_key)
        if not isinstance(record, dict):
            return None
    return record


def validate_persist_paired_bootstrap_comparisons(
    persist_sec: Any,
    *,
    expected_n_boot: int = EXPECTED_N_BOOT,
    delta_tol: float = DELTA_CONSISTENCY_TOL,
) -> Tuple[bool, List[str], int]:
    """Strictly validate ``persist_233_zero_shot.paired_bootstrap_comparisons``.

    Checks:
      (a) Exact expected group keys and exact 12 expected comparison names (7 whole-amplicon
          n=193 + 5 NLuc CDS n=69) with zero missing, renamed, or unexpected keys.
      (b) Every required field present (no missing or extra keys), non-null, real number
          (not bool), and finite.
      (c) Exact interval shape (``ci95_low <= delta <= ci95_high`` and width ``>= 0``),
          exact ``n_boot == 5000``, exact sample count (``193`` or ``69``), and valid
          p-value bounds (``0.0 <= p <= 1.0``).
      (d) Arithmetic consistency: both ``delta_pearson_r`` and ``delta_spearman_rho`` match
          the difference of the corresponding reported model metrics within ``delta_tol``.

    Returns ``(is_valid, errors, n_valid_pairs)``.
    """
    errors: List[str] = []
    n_valid_pairs = 0

    if not isinstance(persist_sec, dict):
        return False, ["persist_233_zero_shot is missing or not a JSON object"], 0

    if "paired_bootstrap_comparisons" not in persist_sec or persist_sec["paired_bootstrap_comparisons"] is None:
        return False, ["paired_bootstrap_comparisons missing"], 0

    paired_comps = persist_sec["paired_bootstrap_comparisons"]
    if not isinstance(paired_comps, dict) or not paired_comps:
        return False, ["paired_bootstrap_comparisons missing or empty"], 0

    expected_groups = set(EXPECTED_PERSIST_PAIRED_COMPARISONS.keys())
    actual_groups = set(paired_comps.keys())
    missing_groups = sorted(expected_groups - actual_groups)
    extra_groups = sorted(actual_groups - expected_groups)
    if missing_groups:
        errors.append(f"missing comparison groups: {missing_groups}")
    if extra_groups:
        errors.append(f"unexpected comparison groups: {extra_groups}")

    for grp_name, spec in EXPECTED_PERSIST_PAIRED_COMPARISONS.items():
        if grp_name not in paired_comps:
            continue
        grp_val = paired_comps[grp_name]
        if not isinstance(grp_val, dict):
            errors.append(f"{grp_name}: expected dict, got {type(grp_val).__name__}")
            continue

        expected_pairs: Dict[str, Tuple[str, str]] = spec["pairs"]
        expected_n: int = spec["expected_n"]
        section_key: str = spec["metric_section"]
        nested_key: Optional[str] = spec["metric_nested_key"]

        expected_pair_names = set(expected_pairs.keys())
        actual_pair_names = set(grp_val.keys())
        missing_pairs = sorted(expected_pair_names - actual_pair_names)
        extra_pairs = sorted(actual_pair_names - expected_pair_names)
        if missing_pairs:
            errors.append(f"{grp_name}: missing comparisons {missing_pairs}")
        if extra_pairs:
            errors.append(f"{grp_name}: unexpected/renamed comparisons {extra_pairs}")

        for comp_name, (model_a, model_b) in expected_pairs.items():
            if comp_name not in grp_val:
                continue
            entry = grp_val[comp_name]
            pair_errors: List[str] = []
            prefix = f"{grp_name}.{comp_name}"

            if not isinstance(entry, dict):
                errors.append(f"{prefix}: expected dict, got {type(entry).__name__}")
                continue

            entry_keys = set(entry.keys())
            missing_fields = sorted(EXPECTED_PAIRED_ENTRY_KEYS - entry_keys)
            extra_fields = sorted(entry_keys - EXPECTED_PAIRED_ENTRY_KEYS)
            if missing_fields:
                pair_errors.append(f"{prefix}: missing fields {missing_fields}")
            if extra_fields:
                pair_errors.append(f"{prefix}: unexpected fields {extra_fields}")

            n_val = entry.get("n")
            if not is_exact_int(n_val) or n_val != expected_n:
                pair_errors.append(f"{prefix}.n: expected exact int {expected_n}, got {n_val!r}")

            n_boot_val = entry.get("n_boot")
            if not is_exact_int(n_boot_val) or n_boot_val != expected_n_boot:
                pair_errors.append(
                    f"{prefix}.n_boot: expected exact int {expected_n_boot}, got {n_boot_val!r}"
                )

            metric_a = _lookup_model_metric(persist_sec, section_key, model_a, nested_key)
            metric_b = _lookup_model_metric(persist_sec, section_key, model_b, nested_key)
            if metric_a is None:
                pair_errors.append(f"{prefix}: missing reference model metric {section_key}[{model_a!r}]")
            if metric_b is None:
                pair_errors.append(f"{prefix}: missing reference model metric {section_key}[{model_b!r}]")

            if metric_a is not None:
                ma_n = metric_a.get("n")
                if not is_exact_int(ma_n) or ma_n != expected_n:
                    pair_errors.append(
                        f"{prefix}: reference model {model_a!r} has invalid n={ma_n!r} (expected {expected_n})"
                    )
            if metric_b is not None:
                mb_n = metric_b.get("n")
                if not is_exact_int(mb_n) or mb_n != expected_n:
                    pair_errors.append(
                        f"{prefix}: reference model {model_b!r} has invalid n={mb_n!r} (expected {expected_n})"
                    )

            stat_specs = (
                ("delta_pearson_r", "delta_pearson_ci95", "p_value_two_sided_pearson", "pearson_r"),
                ("delta_spearman_rho", "delta_spearman_ci95", "p_value_two_sided_spearman", "spearman_rho"),
            )
            for delta_key, ci_key, p_key, ref_key in stat_specs:
                delta_val = entry.get(delta_key)
                delta_ok = is_finite_real(delta_val) and (-2.0 <= float(delta_val) <= 2.0)
                if not delta_ok:
                    pair_errors.append(f"{prefix}.{delta_key}: expected finite real in [-2, 2], got {delta_val!r}")

                ci_val = entry.get(ci_key)
                if not isinstance(ci_val, (list, tuple)) or len(ci_val) != 2:
                    pair_errors.append(f"{prefix}.{ci_key}: expected 2-element interval, got {ci_val!r}")
                else:
                    ci_low, ci_high = ci_val[0], ci_val[1]
                    if not (is_finite_real(ci_low) and is_finite_real(ci_high)):
                        pair_errors.append(
                            f"{prefix}.{ci_key}: interval bounds must be finite reals, got {ci_val!r}"
                        )
                    else:
                        lo_f, hi_f = float(ci_low), float(ci_high)
                        if not (-2.0 <= lo_f <= 2.0 and -2.0 <= hi_f <= 2.0):
                            pair_errors.append(
                                f"{prefix}.{ci_key}: bounds out of [-2, 2]: [{lo_f}, {hi_f}]"
                            )
                        if lo_f > hi_f or (hi_f - lo_f) < 0.0:
                            pair_errors.append(
                                f"{prefix}.{ci_key}: inverted CI ({lo_f} > {hi_f})"
                            )
                        elif delta_ok and not (lo_f <= float(delta_val) <= hi_f):
                            pair_errors.append(
                                f"{prefix}.{ci_key}: delta {float(delta_val):.6f} outside CI [{lo_f:.6f}, {hi_f:.6f}]"
                            )

                p_val = entry.get(p_key)
                if not is_finite_real(p_val) or not (0.0 <= float(p_val) <= 1.0):
                    pair_errors.append(
                        f"{prefix}.{p_key}: expected finite real in [0.0, 1.0], got {p_val!r}"
                    )

                if delta_ok and metric_a is not None and metric_b is not None:
                    val_a = metric_a.get(ref_key)
                    val_b = metric_b.get(ref_key)
                    if not (is_finite_real(val_a) and is_finite_real(val_b)):
                        pair_errors.append(
                            f"{prefix}: reference {ref_key} non-numeric ({val_a!r}, {val_b!r})"
                        )
                    else:
                        expected_delta = float(val_a) - float(val_b)
                        diff = abs(float(delta_val) - expected_delta)
                        if diff > delta_tol:
                            pair_errors.append(
                                f"{prefix}.{delta_key}: reported {float(delta_val):.6f} != "
                                f"({float(val_a):.6f} - {float(val_b):.6f}) = {expected_delta:.6f} "
                                f"(diff={diff:.2e} > {delta_tol:.1e})"
                            )

            if pair_errors:
                errors.extend(pair_errors)
            else:
                n_valid_pairs += 1

    is_valid = len(errors) == 0 and n_valid_pairs == TOTAL_EXPECTED_PAIRED_COMPARISONS
    return is_valid, errors, n_valid_pairs


def validate_cross_dataset_zero_shot(cross_json: Any) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate Step 5 cross-dataset zero-shot summary JSON including all 12 paired bootstrap records."""
    errors: List[str] = []
    summary: Dict[str, Any] = {
        "n_valid_pairs": 0,
        "paired_valid": False,
        "paired_errors": [],
        "p_ridge_r": None,
        "p_ridge_rho": None,
        "p_hyb50_r": None,
        "p_hyb50_rho": None,
        "r_2a3_rho": None,
        "r_dms_rust37": None,
    }

    if not isinstance(cross_json, dict):
        return False, ["cross_dataset_zero_shot.json root is not a JSON object"], summary

    persist_sec = cross_json.get("persist_233_zero_shot")
    ribo_sec = cross_json.get("ribonanza_1000_zero_shot")
    if not isinstance(persist_sec, dict):
        errors.append("persist_233_zero_shot missing or not a JSON object")
    if not isinstance(ribo_sec, dict):
        errors.append("ribonanza_1000_zero_shot missing or not a JSON object")

    paired_valid, paired_errors, n_valid_pairs = validate_persist_paired_bootstrap_comparisons(persist_sec)
    summary["paired_valid"] = paired_valid
    summary["paired_errors"] = paired_errors
    summary["n_valid_pairs"] = n_valid_pairs
    errors.extend(paired_errors)

    if isinstance(persist_sec, dict):
        p_ridge = _lookup_model_metric(
            persist_sec,
            "in_solution_kdeg_pcr_sup",
            "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
            "vs_kdeg_in_solution",
        )
        p_hyb50 = _lookup_model_metric(
            persist_sec,
            "in_solution_kdeg_pcr_sup",
            "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_50C)",
            "vs_kdeg_in_solution",
        )
        if p_ridge is None:
            errors.append("missing PERSIST-seq Ridge SUP metric")
        else:
            r_val, rho_val = p_ridge.get("pearson_r"), p_ridge.get("spearman_rho")
            if is_finite_real(r_val) and is_finite_real(rho_val):
                summary["p_ridge_r"] = float(r_val)
                summary["p_ridge_rho"] = float(rho_val)
                if float(r_val) <= 0.77:
                    errors.append(f"PERSIST-seq Ridge pearson_r={float(r_val):.4f} <= 0.77")
            else:
                errors.append(f"PERSIST-seq Ridge metrics non-numeric: r={r_val!r}, rho={rho_val!r}")

        if p_hyb50 is None:
            errors.append("missing PERSIST-seq Hybrid-50C SUP metric")
        else:
            r_val, rho_val = p_hyb50.get("pearson_r"), p_hyb50.get("spearman_rho")
            if is_finite_real(r_val) and is_finite_real(rho_val):
                summary["p_hyb50_r"] = float(r_val)
                summary["p_hyb50_rho"] = float(rho_val)
                if float(r_val) <= 0.76:
                    errors.append(f"PERSIST-seq Hybrid-50C pearson_r={float(r_val):.4f} <= 0.76")
            else:
                errors.append(f"PERSIST-seq Hybrid-50C metrics non-numeric: r={r_val!r}, rho={rho_val!r}")

    if isinstance(ribo_sec, dict):
        r2a3 = _lookup_model_metric(ribo_sec, "2A3_MaP_zero_shot", "ThermoRNA-Hybrid (Zero-Shot)", None)
        rdms = _lookup_model_metric(ribo_sec, "DMS_MaP_AC_zero_shot", "ThermoRNA-Rust 37C p_unp", None)
        if r2a3 is None or not is_finite_real(r2a3.get("mean_spearman")):
            errors.append("Ribonanza 2A3 Hybrid mean_spearman missing or non-numeric")
        else:
            val = float(r2a3["mean_spearman"])
            summary["r_2a3_rho"] = val
            if val <= 0.42:
                errors.append(f"Ribonanza 2A3 Hybrid mean_spearman={val:.4f} <= 0.42")

        if rdms is None or not is_finite_real(rdms.get("mean_spearman")):
            errors.append("Ribonanza DMS Rust-37C mean_spearman missing or non-numeric")
        else:
            val = float(rdms["mean_spearman"])
            summary["r_dms_rust37"] = val
            if val <= 0.55:
                errors.append(f"Ribonanza DMS Rust-37C mean_spearman={val:.4f} <= 0.55")

    return len(errors) == 0, errors, summary
