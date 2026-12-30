"""Generate publication-grade 220-DPI 4-panel summary figure for ThermoRNA v4.

Reads strictly from saved JSON/NPZ/CSV artifacts (zero hardcoded results, zero user paths).
Panels:
  A: PERSIST-seq Zero-Shot SUP Pearson r & Spearman rho Ablation Ladder vs v3 & wet-lab ceiling
  B: EternaBench-CM Zero-Shot 1M7 SHAPE Per-Construct & Pooled Ablation Ladder w/ 95% CIs
  C: 5'->3' Co-Tx Kinetic-Trap Physics & Length-Stratified Generalization across 504-1,588 nt
  D: PERSIST-seq Per-Construct Zero-Shot Parity Scatter & Paired 10,000-Bootstrap Deltas
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"p={p:.1e}"
    return f"p={p:.3f}"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "v4_thermorna_summary.json").read_text())
    per_npz = np.load(RESULTS_DIR / "v4_persist_predictions.npz")
    eb_npz = np.load(RESULTS_DIR / "v4_eternabench_predictions.npz")
    df_per = pd.read_csv(RESULTS_DIR / "v4_persist_per_construct.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
        }
    )

    fig = plt.figure(figsize=(16.0, 11.4), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28, left=0.115, right=0.975, top=0.905, bottom=0.065)

    # =========================================================================
    # PANEL A: PERSIST-seq Ablation Ladder vs v3 & Wet-Lab Ceiling
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ps = summary["persist_seq_zero_shot"]
    sup = ps["whole_amplicon_kdeg_sup"]
    r_ceil = float(ps["wet_lab_noise_ceiling_r_max"])

    bars_a = [
        ("ViennaRNA\n(Published)", "pub_vienna", "#94A3B8"),
        ("Nullrecurrent\n(Kaggle #1)", "pub_nullrecurrent", "#64748B"),
        ("v3 Archived\nHybrid (50C)", "v3_hybrid_fact_Mg50C_W0", "#3B82F6"),
        ("v3 Archived\nGBDT (W400)", "v3_best_gbdt_W400", "#1D4ED8"),
        ("v4 Co-Tx\nPhysics Only", "v4_cotx_only_Mg_Mean", "#F59E0B"),
        ("v4 Ribonanza\n(Eq-Only)", "v4_rib_eq_only_Mg_Mean", "#0EA5E9"),
        ("v4 Full\n(3-Seed Ens)", "v4_full_ens3_Mg_Mean", "#059669"),
        ("v4 Full\nConsensus", "v4_full_consensus_Mg_Mean", "#047857"),
    ]
    y_pos = np.arange(len(bars_a))
    r_vals = [float(sup[k]["pearson_r"]) for _, k, _ in bars_a]
    rho_vals = [float(sup[k]["spearman_rho"]) for _, k, _ in bars_a]
    err_lo = [float(sup[k]["pearson_r"]) - float(sup[k]["pearson_ci95"][0]) for _, k, _ in bars_a]
    err_hi = [float(sup[k]["pearson_ci95"][1]) - float(sup[k]["pearson_r"]) for _, k, _ in bars_a]
    colors_a = [c for _, _, c in bars_a]
    labels_a = [lbl for lbl, _, _ in bars_a]

    ax_a.barh(
        y_pos,
        r_vals,
        xerr=[err_lo, err_hi],
        color=colors_a,
        alpha=0.88,
        height=0.62,
        edgecolor="#1E293B",
        linewidth=0.6,
        error_kw={"ecolor": "#334155", "elinewidth": 1.0, "capsize": 2.5},
    )
    ax_a.axvline(r_ceil, color="#DC2626", linestyle="--", linewidth=1.6, zorder=5)
    ax_a.text(
        r_ceil,
        -0.78,
        f"Wet-lab ceiling r_max = {r_ceil:.4f}",
        color="#DC2626",
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=7,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FECACA", "alpha": 0.98},
    )
    # Place aligned annotations cleanly to the right of the ceiling line (zero overlap!)
    for idx_b, (rv, rhov) in enumerate(zip(r_vals, rho_vals)):
        ax_a.text(
            r_ceil + 0.012,
            idx_b,
            f"r={rv:.4f} (ρ={rhov:.3f})",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if idx_b in (3, 6, 7) else "normal",
            color="#0F172A",
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=8.2)
    ax_a.set_ylim(-1.15, len(bars_a) - 0.35)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.50, 1.09)
    ax_a.set_xlabel("PERSIST-seq Whole-Amplicon k_deg Pearson r (95% Bootstrap CI, n=193)")
    ax_a.set_title("A. PERSIST-seq Zero-Shot Ablation Ladder vs. v3 & Ceiling", pad=10)
    ax_a.grid(axis="x", linestyle=":", alpha=0.45)

    # =========================================================================
    # PANEL B: EternaBench-CM Per-Construct & Pooled Ablation Ladder
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    eb_m = summary["eternabench_cm_zero_shot"]["models"]
    eb_pv3 = summary["eternabench_cm_zero_shot"]["paired_vs_v3"]

    bars_b = [
        ("ViennaRNA\n37C p_unp", "v3_vienna37_punp", "#94A3B8"),
        ("v3 Archived\n(1M7 Head)", "v3_archived_baseline", "#1D4ED8"),
        ("v4 Co-Tx\nPhysics Only", "v4_cotx_only", "#F59E0B"),
        ("v4 Ribonanza\n(Eq-Only)", "v4_rib_eq_only", "#0EA5E9"),
        ("v4 Full\n(3-Seed Ens)", "v4_full_ens3", "#059669"),
    ]
    x_b = np.arange(len(bars_b))
    sp_b = [float(eb_m[k]["mean_spearman"]) for _, k, _ in bars_b]
    b_lo = [float(eb_m[k]["mean_spearman"]) - float(eb_m[k]["mean_ci95"][0]) for _, k, _ in bars_b]
    b_hi = [float(eb_m[k]["mean_ci95"][1]) - float(eb_m[k]["mean_spearman"]) for _, k, _ in bars_b]
    col_b = [c for _, _, c in bars_b]

    ax_b.bar(
        x_b,
        sp_b,
        yerr=[b_lo, b_hi],
        color=col_b,
        alpha=0.88,
        width=0.56,
        edgecolor="#1E293B",
        linewidth=0.7,
        capsize=3.5,
        error_kw={"ecolor": "#334155", "elinewidth": 1.1},
        label="Per-construct mean Spearman ρ (n=1,465)",
    )

    # Overlay pooled Spearman >0 where available
    px, py = [], []
    for i_b, (_, k, _) in enumerate(bars_b):
        if "pooled_spearman_gt0" in eb_m[k]:
            px.append(i_b)
            py.append(float(eb_m[k]["pooled_spearman_gt0"]))
    if px:
        ax_b.plot(
            px,
            py,
            marker="D",
            markersize=6.5,
            linestyle="None",
            color="#7C3AED",
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=6,
            label="Pooled Spearman ρ (>0 sites)",
        )

    # Overlay individual 3-seed markers on v4 Full bar
    seed_sps = [
        float(eb_m[f"v4_full_seed{s}"]["mean_spearman"]) for s in (42, 43, 44) if f"v4_full_seed{s}" in eb_m
    ]
    if seed_sps:
        ax_b.scatter(
            [4.0 - 0.14, 4.0, 4.0 + 0.14][: len(seed_sps)],
            seed_sps,
            s=28,
            color="#0F172A",
            zorder=7,
            label="Individual seeds (42/43/44)",
        )

    pooled_lookup = {ix: pv for ix, pv in zip(px, py)}
    for i_b, (val, hi) in enumerate(zip(sp_b, b_hi)):
        y_top = max(val + hi, pooled_lookup.get(i_b, 0.0)) + 0.011
        ax_b.text(
            i_b,
            y_top,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if i_b in (1, 4) else "normal",
        )

    p_full_v3 = eb_pv3["v4_full_ens3"]
    y_arrow_target = max(sp_b[4] + b_hi[4], pooled_lookup.get(4, 0.0)) + 0.032
    ax_b.annotate(
        f"v4 Full vs v3:\nΔρ = {p_full_v3['delta_mean_spearman']:+.4f}\n"
        f"[{p_full_v3['ci95'][0]:+.4f}, {p_full_v3['ci95'][1]:+.4f}]\n({_fmt_p(p_full_v3['p_value_two_sided'])})",
        xy=(4.0, y_arrow_target),
        xytext=(1.65, 0.785),
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ECFDF5", "edgecolor": "#6EE7B7"},
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.2},
    )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for lbl, _, _ in bars_b], fontsize=8.3)
    ax_b.set_ylim(0.50, 0.865)
    ax_b.set_ylabel("EternaBench-CM 1M7 SHAPE Correlation (Zero-Shot)")
    ax_b.set_title("B. EternaBench-CM Zero-Shot Ablation Ladder (n=1,465)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.45)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL C: 5'->3' Co-Tx Kinetic-Trap Physics & Length-Stratified Transfer
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    grp_colors = {
        "NLuc Eterna": "#059669",
        "NLuc Barna lab": "#3B82F6",
        "eGFP": "#D97706",
        "MEV": "#DC2626",
        "COV2 Eterna": "#7C3AED",
    }
    for grp, sub in df_per.groupby("expt_type"):
        ax_c.scatter(
            sub["full_len"],
            sub["mean_trap_abs_ratchet"],
            s=30,
            alpha=0.78,
            color=grp_colors.get(str(grp), "#475569"),
            edgecolor="white",
            linewidth=0.4,
            label=f"{grp} (n={len(sub)})",
        )

    r_tl = summary["cotx_physics_spec"]["persist_trap_vs_length_pearson_r"]
    rho_tl = summary["cotx_physics_spec"]["persist_trap_vs_length_spearman_rho"]
    ax_c.text(
        0.03,
        0.95,
        f"5'→3' Kinetic Trap vs. Length:\nPearson r = {r_tl:+.3f}, Spearman ρ = {rho_tl:+.3f}",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax_c.set_xlabel("PERSIST-seq Full Transcript Length (nt)")
    ax_c.set_ylabel("Mean 5'→3' Kinetic-Trap Discrepancy |p_cotx − p_eq37|")
    ax_c.set_title("C. 5'→3' Co-Tx Kinetic Trap Scaling & Length Tertiles")
    ax_c.set_ylim(0.035, 0.275)
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Inset: Length-stratified Pearson r comparison across tertiles
    ins_c = ax_c.inset_axes([0.57, 0.59, 0.41, 0.34])
    ls_dict = ps["length_stratified_sup"]
    strata_keys = list(ls_dict.keys())
    sx = np.arange(len(strata_keys))
    w_bar = 0.25
    v3_h_s = [float(ls_dict[k]["v3_hybrid_Mg50C_r"]) for k in strata_keys]
    v4_eq_s = [float(ls_dict[k]["v4_rib_eq_only_Mg_Mean_r"]) for k in strata_keys]
    v4_fl_s = [float(ls_dict[k]["v4_full_ens3_Mg_Mean_r"]) for k in strata_keys]
    ins_c.bar(sx - w_bar, v3_h_s, width=w_bar, color="#3B82F6", label="v3 Hyb")
    ins_c.bar(sx, v4_eq_s, width=w_bar, color="#0EA5E9", label="v4 Eq")
    ins_c.bar(sx + w_bar, v4_fl_s, width=w_bar, color="#059669", label="v4 Full")
    ins_c.axhline(0.0, color="#64748B", linewidth=0.7)
    ins_c.set_xticks(sx)
    ins_c.set_xticklabels(["Short", "Med", "Long"], fontsize=7.3)
    ins_c.set_ylabel("SUP r", fontsize=7.2)
    ins_c.set_title("Length Tertiles (SUP r)", fontsize=7.8, fontweight="bold", pad=3)
    ins_c.set_ylim(-0.52, 1.15)
    ins_c.tick_params(labelsize=6.8)
    ins_c.legend(loc="upper right", fontsize=6.4, ncol=3, frameon=True, framealpha=0.9, borderpad=0.25)
    ins_c.grid(axis="y", linestyle=":", alpha=0.4)

    # =========================================================================
    # PANEL D: PERSIST-seq Zero-Shot Scatter + Bootstrap Delta Inset
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    y_kdeg = per_npz["y_kdeg"].astype(np.float64)
    # Pick headline neural v4 Full vs wet-lab k_deg
    p_v4_full = per_npz["sup_v4_full_ens3_Mg_Mean"].astype(np.float64)
    r_v4 = float(sup["v4_full_ens3_Mg_Mean"]["pearson_r"])
    rho_v4 = float(sup["v4_full_ens3_Mg_Mean"]["spearman_rho"])

    for grp, sub in df_per.groupby("expt_type"):
        ax_d.scatter(
            sub["v4_full_ens3_sup"],
            sub["k_deg_per_hour"],
            s=32,
            alpha=0.80,
            color=grp_colors.get(str(grp), "#475569"),
            edgecolor="white",
            linewidth=0.4,
            label=str(grp),
        )

    slope, intercept = np.polyfit(p_v4_full, y_kdeg, 1)
    xs_line = np.linspace(p_v4_full.min(), p_v4_full.max(), 100)
    ax_d.plot(xs_line, slope * xs_line + intercept, color="#0F172A", linestyle="--", linewidth=1.4)
    ax_d.text(
        0.03,
        0.95,
        f"v4 Full (3-Seed Neural Ens)\nPearson r = {r_v4:.4f}  |  Spearman ρ = {rho_v4:.4f}\n"
        f"v4 Consensus r = {float(sup['v4_full_consensus_Mg_Mean']['pearson_r']):.4f}\n"
        f"Live +10.0 leakage Δ = {summary['live_label_perturbation_proof']['persist_seq_max_abs_delta_pred']:.2e}",
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ECFDF5", "edgecolor": "#6EE7B7"},
    )
    ax_d.set_xlabel("Predicted Whole-Amplicon Degradation Sum (v4 Full Neural SUP)")
    ax_d.set_ylabel("Wet-Lab In-Solution k_deg (hr⁻¹)")
    ax_d.set_title("D. PERSIST-seq Zero-Shot Parity & 10,000-Bootstrap Δ")
    ax_d.set_xlim(45, 470)
    ax_d.set_ylim(0.06, 1.02)
    ax_d.grid(True, linestyle=":", alpha=0.45)

    # Inset: 10,000-bootstrap paired delta distribution on EternaBench-CM (v4 Full - v3)
    ins_d = ax_d.inset_axes([0.59, 0.07, 0.38, 0.27])
    rng = np.random.default_rng(42)
    d_eb = eb_npz["sp_v4_full_ens3"].astype(np.float64) - eb_npz["v3_archived_1m7_sp"].astype(np.float64)
    idx_b = rng.integers(0, len(d_eb), size=(10000, len(d_eb)))
    boot_d = d_eb[idx_b].mean(axis=1)
    ins_d.hist(boot_d, bins=32, color="#059669", alpha=0.78, edgecolor="none")
    ins_d.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.0)
    ins_d.axvline(float(d_eb.mean()), color="#0F172A", linewidth=1.2)
    ins_d.set_title("EternaBench Δρ (v4−v3, 10k boot)", fontsize=7.3, fontweight="bold")
    ins_d.tick_params(labelsize=6.6)
    ins_d.set_yticks([])

    n_pre = summary["data_provenance_and_purge"]["pretraining_selection"]["n_train"]
    n_purged = summary["data_provenance_and_purge"]["overlap_purge"]["total_purged_sequences"]
    fig.suptitle(
        f"ThermoRNA v4: Ribonanza Pretraining (n={n_pre:,}, {n_purged:,} overlap-purged) + "
        f"5'→3' Co-Transcriptional Folding Physics",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = PLOTS_DIR / "v4_thermorna_summary.png"
    fig.savefig(
        out_png,
        dpi=220,
        facecolor="white",
        metadata={"Title": "ThermoRNA v4 Ribonanza Pretraining and Co-Transcriptional Folding Summary"},
    )
    plt.close(fig)
    print(f"Saved 220-DPI summary plot -> {out_png} ({out_png.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
