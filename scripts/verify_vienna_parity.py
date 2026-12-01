"""Verify exact Turner-2004 thermodynamic parity and throughput of ThermoRNA Rust engine
against ViennaRNA 2.8.0 across real OpenVaccine 107-nt sequences at 24C, 37C, and 50C.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import RNA
import thermorna_rs

from thermorna.data import PROJECT_ROOT, load_openvaccine_107, load_persist_233, load_therapeutic_proteins


def main() -> None:
    df = load_openvaccine_107(sn_filter_only=True)
    seqs = df["sequence"].iloc[:100].tolist()

    report = {"n_sequences": len(seqs), "seq_length": len(seqs[0]), "temperatures": {}}

    for temp_c in [24.0, 37.0, 50.0]:
        mfe_diffs = []
        ens_diffs = []
        punp_maes = []
        punp_corrs = []
        bpp_corrs = []
        max_cons_err = 0.0
        eval_diffs = []

        t0 = time.perf_counter()
        vienna_results = []
        for s in seqs:
            md = RNA.md()
            md.temperature = temp_c
            md.dangles = 2
            fc = RNA.fold_compound(s, md)
            ss_mfe, mfe_dg = fc.mfe()
            fc.exp_params_rescale(mfe_dg)
            _, ens_dg = fc.pf()
            bpp_mat = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
            bpp_sym = bpp_mat + bpp_mat.T
            p_unp_v = 1.0 - bpp_sym.sum(axis=1)
            vienna_results.append((ss_mfe, mfe_dg, ens_dg, p_unp_v, bpp_mat))
        t_vienna = time.perf_counter() - t0

        t0 = time.perf_counter()
        rust_results = []
        for s in seqs:
            res = thermorna_rs.fold_partition_py(s, temp_c, 0, 1e-5, True)
            rust_results.append(res)
        t_rust_1t = time.perf_counter() - t0

        for s, vr, rr in zip(seqs, vienna_results, rust_results):
            ss_mfe, mfe_v, ens_v, p_unp_v, bpp_v = vr
            mfe_r = rr["mfe_dg"]
            ens_r = rr["ensemble_dg"]
            p_unp_r = np.asarray(rr["p_unpaired"], dtype=np.float64)
            # Check eval_structure on ViennaRNA's MFE structure
            eval_r = thermorna_rs.eval_structure(s, ss_mfe, temp_c)
            eval_diffs.append(abs(eval_r - mfe_v))
            mfe_diffs.append(abs(mfe_r - mfe_v))
            ens_diffs.append(abs(ens_r - ens_v))
            punp_maes.append(float(np.mean(np.abs(p_unp_r - p_unp_v))))
            punp_corrs.append(float(np.corrcoef(p_unp_r, p_unp_v)[0, 1]))
            max_cons_err = max(max_cons_err, float(rr["max_conservation_error"]))

            # Sparse BPP vs ViennaRNA BPP correlation
            n = len(s)
            bpp_r = np.zeros((n, n), dtype=np.float64)
            for i, j, p in rr["bpp_sparse"]:
                bpp_r[i, j] = p
            tri_idx = np.triu_indices(n, k=4)
            bpp_corrs.append(float(np.corrcoef(bpp_r[tri_idx], bpp_v[tri_idx])[0, 1]))

        t_rec = {
            "eval_structure_mean_abs_diff_kcal": round(float(np.mean(eval_diffs)), 5),
            "eval_structure_max_abs_diff_kcal": round(float(np.max(eval_diffs)), 5),
            "mfe_dg_mean_abs_diff_kcal": round(float(np.mean(mfe_diffs)), 5),
            "mfe_dg_max_abs_diff_kcal": round(float(np.max(mfe_diffs)), 5),
            "ensemble_dg_mean_abs_diff_kcal": round(float(np.mean(ens_diffs)), 5),
            "ensemble_dg_max_abs_diff_kcal": round(float(np.max(ens_diffs)), 5),
            "p_unpaired_mae": round(float(np.mean(punp_maes)), 6),
            "p_unpaired_mean_pearson_r": round(float(np.mean(punp_corrs)), 6),
            "bpp_matrix_mean_pearson_r": round(float(np.mean(bpp_corrs)), 6),
            "max_7state_conservation_error": float(f"{max_cons_err:.3e}"),
            "vienna_1t_sec": round(t_vienna, 4),
            "rust_1t_sec": round(t_rust_1t, 4),
            "rust_ms_per_seq_1t": round(1000.0 * t_rust_1t / len(seqs), 3),
        }
        report["temperatures"][f"{temp_c:.0f}C"] = t_rec

    # Also benchmark 4-thread Rust multi-temp batch extraction (24C + 37C + 50C simultaneously!)
    t0 = time.perf_counter()
    _ = thermorna_rs.extract_batch_multitemp_py(seqs, 0, 1e-3, 4)
    t_batch = time.perf_counter() - t0
    report["rust_4t_multitemp_3temps_100seqs_sec"] = round(t_batch, 4)
    report["rust_4t_multitemp_seqs_per_sec"] = round(len(seqs) / t_batch, 2)

    # Full-length mRNA banded scaling benchmarks (PERSIST-seq 1,098 nt & full SARS-CoV-2 Spike 3,819 nt)
    pc = load_persist_233()
    seq_persist = pc["RNA.sequence"].iloc[0]
    t0 = time.perf_counter()
    r_p = thermorna_rs.fold_partition_py(seq_persist, 37.0, 200, 1e-3, False)
    dt_p = time.perf_counter() - t0

    prots = load_therapeutic_proteins()
    spike_cds = thermorna_rs.design_cai_optimal_py(prots["SARS_CoV2_Spike"]["protein"])
    t0 = time.perf_counter()
    r_s = thermorna_rs.fold_partition_py(spike_cds, 37.0, 150, 1e-3, False)
    dt_s = time.perf_counter() - t0

    report["full_length_banded_scaling"] = {
        "persist_seq_mrna": {
            "length_nt": len(seq_persist),
            "max_span": 200,
            "runtime_ms": round(dt_p * 1000.0, 2),
            "ensemble_dg_37": round(float(r_p["ensemble_dg"]), 2),
            "aup_37": round(float(r_p["aup"]), 4),
            "max_7state_conservation_error": float(f"{r_p['max_conservation_error']:.3e}"),
        },
        "sars_cov2_spike_cds": {
            "length_nt": len(spike_cds),
            "max_span": 150,
            "runtime_ms": round(dt_s * 1000.0, 2),
            "ensemble_dg_37": round(float(r_s["ensemble_dg"]), 2),
            "aup_37": round(float(r_s["aup"]), 4),
            "max_7state_conservation_error": float(f"{r_s['max_conservation_error']:.3e}"),
        },
    }

    out_path = PROJECT_ROOT / "results" / "vienna_parity_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
