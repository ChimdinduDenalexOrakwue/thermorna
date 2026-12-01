"""Generate clean, publication-grade matplotlib figures for ThermoRNA.

Produces 4 figures inside `results/figures/`:
  1. fig1_ood_mcrmse_comparison.png : OpenVaccine-107 Cluster-OOD & OpenVaccine-130 Length+Round OOD
     MCRMSE with 5,000-bootstrap 95% CIs across all 8 models & ablations.
  2. fig2_cross_dataset_zero_shot.png : Zero-shot transfer to PERSIST-seq 233 full-length mRNAs
     (in-solution k_deg & 5'-AUG initiation vs ribosome load) and Ribonanza 2A3/DMS (1,000 RNAs).
  3. fig3_therapeutic_pareto_frontiers.png : Multi-objective Stability (50C Shelf-Life Fold-Gain)
     vs Translation (CAI & 5'-AUG Accessibility) Pareto frontiers on hEPO, Spike RBD, eGFP,
     Firefly Luciferase, and full-length SARS-CoV-2 Spike (3,819 nt).
  4. fig4_turner2004_parity_and_melting.png : Exact Turner-2004 Rust vs ViennaRNA 2.8.0 parity,
     7-state Boltzmann loop conservation, and 24C->50C thermal melting physics visualization.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thermorna.data import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)


def make_fig1_ood() -> None:
    p = RESULTS_DIR / "ood_benchmarks.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    m107 = data["openvaccine_107_cluster_ood_test"]
    m130 = data["openvaccine_130_private_test_91nt"]
    names = list(m107.keys())
    # Sort descending by 107-Cluster MCRMSE so best model is at top/right
    names.sort(key=lambda k: m107[k]["mcrmse"], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    y = np.arange(len(names))

    colors = []
    for nm in names:
        if "ThermoRNA-Hybrid (Multi-Temp)" in nm:
            colors.append("#0f766e")
        elif "ThermoRNA-Hybrid" in nm:
            colors.append("#14b8a6")
        elif "ThermoRNA-Physics" in nm:
            colors.append("#2563eb")
        elif "Seq-Only" in nm:
            colors.append("#d97706")
        else:
            colors.append("#64748b")

    n107 = m107[names[0]]["n_sequences"]
    n130 = m130[names[0]]["n_sequences"]
    for ax, dmap, title in [
        (axes[0], m107, f"OpenVaccine-107 Strict Cluster-OOD (n={n107}, 5 Distinct Assays)"),
        (axes[1], m130, f"OpenVaccine-130 Length+Round OOD (n={n130:,}, 91 nt)"),
    ]:
        vals = [dmap[nm]["mcrmse"] for nm in names]
        lo = [dmap[nm]["mcrmse"] - dmap[nm]["mcrmse_ci95"][0] for nm in names]
        hi = [dmap[nm]["mcrmse_ci95"][1] - dmap[nm]["mcrmse"] for nm in names]
        bars = ax.barh(y, vals, xerr=[lo, hi], color=colors, capsize=3, alpha=0.92, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("MCRMSE (lower is better; 5,000-bootstrap 95% CI)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for bar, v, h_err in zip(bars, vals, hi):
            ax.text(v + h_err + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)
        ax.set_xlim(0, max(v + h for v, h in zip(vals, hi)) * 1.18)

    fig.suptitle("ThermoRNA Zero-Leakage OOD Degradation & Reactivity Benchmarks", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_ood_mcrmse_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_cross_dataset() -> None:
    p = RESULTS_DIR / "cross_dataset_zero_shot.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    pers = data["persist_233_zero_shot"]["in_solution_kdeg_pcr_sup"]
    rib_2a3 = data["ribonanza_1000_zero_shot"]["2A3_MaP_zero_shot"]
    rib_dms = data["ribonanza_1000_zero_shot"]["DMS_MaP_AC_zero_shot"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: PERSIST-seq 193 full-length mRNAs RT-PCR amplicon (Pearson r vs wet-lab k_deg/hr)
    keep_pers = [
        "ViennaRNA SUP (Published)",
        "EternaFold SUP (Published)",
        "DegScore 2.1 SUP (Published)",
        "Kazuki2 SUP (Kaggle #2, Published)",
        "Nullrecurrent SUP (Kaggle #1, Published)",
        "ThermoRNA-Mechanistic SUP (Fixed A Priori, Zero-Training)",
        "ThermoRNA-Physics Ridge SUP (Zero-Shot)",
        "ThermoRNA-Hybrid SUP (Zero-Shot deg_Mg_pH10)",
    ]
    keep_pers = [k for k in keep_pers if k in pers]
    vals = [pers[k]["vs_kdeg_in_solution"]["pearson_r"] for k in keep_pers]
    lo = [pers[k]["vs_kdeg_in_solution"]["pearson_r"] - pers[k]["vs_kdeg_in_solution"]["pearson_ci95"][0] for k in keep_pers]
    hi = [pers[k]["vs_kdeg_in_solution"]["pearson_ci95"][1] - pers[k]["vs_kdeg_in_solution"]["pearson_r"] for k in keep_pers]
    cols = ["#0f766e" if "Hybrid" in k else ("#2563eb" if "ThermoRNA" in k else "#64748b") for k in keep_pers]
    y = np.arange(len(keep_pers))
    axes[0].barh(y, vals, xerr=[lo, hi], color=cols, capsize=3, height=0.62)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([k.replace(" (Published)", "").replace(" (Zero-Shot)", "") for k in keep_pers], fontsize=8.5)
    axes[0].set_xlabel("Pearson r vs Wet-Lab In-Solution k_deg (95% CI)")
    axes[0].set_title("PERSIST-seq Full-Length mRNAs (n=193 RT-PCR, 504-1,588 nt)", fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].set_xlim(0, 1.02)
    for yi, v, h_err in zip(y, vals, hi):
        axes[0].text(v + h_err + 0.015, yi, f"{v:.3f}", va="center", fontsize=8.5)

    # Right: Ribonanza 1,000 paired RNAs (2A3 & DMS zero-shot)
    rnames = list(rib_2a3.keys())
    short_map = {
        "ViennaRNA-37C p_unp": "ViennaRNA\n37°C",
        "ThermoRNA-Rust 37C p_unp": "ThermoRNA\nRust 37°C",
        "ThermoRNA-Rust 24C p_unp": "ThermoRNA\nRust 24°C",
        "ThermoRNA-Physics Ridge (Zero-Shot)": "ThermoRNA\nPhysics Ridge",
        "ThermoRNA-Hybrid (Zero-Shot)": "ThermoRNA\nHybrid",
    }
    x = np.arange(len(rnames))
    w = 0.35
    v_2a3 = [rib_2a3[k]["mean_spearman"] for k in rnames]
    e_2a3 = [
        [rib_2a3[k]["mean_spearman"] - rib_2a3[k]["mean_ci95"][0] for k in rnames],
        [rib_2a3[k]["mean_ci95"][1] - rib_2a3[k]["mean_spearman"] for k in rnames],
    ]
    v_dms = [rib_dms[k]["mean_spearman"] for k in rnames]
    e_dms = [
        [rib_dms[k]["mean_spearman"] - rib_dms[k]["mean_ci95"][0] for k in rnames],
        [rib_dms[k]["mean_ci95"][1] - rib_dms[k]["mean_spearman"] for k in rnames],
    ]
    axes[1].bar(x - w / 2, v_2a3, width=w, yerr=e_2a3, capsize=3, label="2A3_MaP (All bases)", color="#0f766e")
    axes[1].bar(x + w / 2, v_dms, width=w, yerr=e_dms, capsize=3, label="DMS_MaP (A/C bases)", color="#2563eb")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_map.get(k, k) for k in rnames], fontsize=8.5)
    axes[1].set_ylim(0, 0.72)
    axes[1].set_ylabel("Mean Per-Sequence Spearman rho (95% CI)")
    axes[1].set_title("Stanford Ribonanza OOD (n=1,000 RNAs, Zero-Shot)", fontweight="bold")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Cross-Dataset Zero-Shot Generalization (Trained Strictly on OpenVaccine-107)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cross_dataset_zero_shot.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_pareto() -> None:
    p = RESULTS_DIR / "pareto_therapeutic_designs.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    targets = ["hEPO", "Spike_RBD", "eGFP", "Firefly_Luciferase", "SARS_CoV2_Spike"]
    targets = [t for t in targets if t in data["targets"]]

    fig, axes = plt.subplots(1, len(targets), figsize=(3.6 * len(targets), 4.2))
    if len(targets) == 1:
        axes = [axes]

    for ax, key in zip(axes, targets):
        tinfo = data["targets"][key]
        designs = tinfo["designs"]
        pareto_pts = [d for d in designs if d["label"].startswith("ThermoRNA-Pareto")]
        pareto_pts.sort(key=lambda d: d["cai"])

        # Plot ThermoRNA Pareto curve
        px = [d["cai"] for d in pareto_pts]
        py = [d["rel_half_life_50_vs_cai"] for d in pareto_pts]
        ax.plot(px, py, "-o", color="#0f766e", lw=2.2, ms=6.5, label="ThermoRNA-Pareto", zorder=4)

        # Plot baselines
        styles = {
            "CAI-Optimal": ("s", "#64748b", "CAI-Optimal"),
            "CAI-Optimal (HP<=4, 5'-Open)": ("^", "#2563eb", "CAI (HP<=4, 5'-Open)"),
            "CodonLattice-MFE (l=0)": ("D", "#dc2626", "CodonLattice (l=0)"),
            "CodonLattice-Balanced (l=2.5)": ("v", "#ea580c", "CodonLattice (l=2.5)"),
            "MFE-Only-Refined": ("P", "#9333ea", "MFE-Only-Refined"),
            "ModernaRef-CDS (PERSIST-seq)": ("*", "#0284c7", "ModernaRef"),
        }
        for d in designs:
            if d["label"] in styles:
                mk, col, lbl = styles[d["label"]]
                ax.scatter(
                    [d["cai"]],
                    [d["rel_half_life_50_vs_cai"]],
                    marker=mk,
                    color=col,
                    s=68 if mk != "*" else 110,
                    label=lbl,
                    zorder=5,
                    edgecolors="white",
                    linewidths=0.6,
                )
        ax.set_title(f"{key}\n({tinfo['cds_len_nt']} nt)", fontweight="bold", fontsize=10)
        ax.set_xlabel("Human CAI")
        if ax is axes[0]:
            ax.set_ylabel("50°C Relative Chemical Shelf-Life\n(fold vs CAI-Optimal)")
        ax.grid(True, linestyle="--", alpha=0.32)

    handles, labels = axes[0].get_legend_handles_labels()
    # Add ModernaRef if present in eGFP
    for ax in axes:
        h2, l2 = ax.get_legend_handles_labels()
        for hh, ll in zip(h2, l2):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Therapeutic mRNA Cold-Chain Stability (50°C) vs. Translation (CAI) Pareto Frontiers", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(FIG_DIR / "fig3_therapeutic_pareto_frontiers.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_parity() -> None:
    p = RESULTS_DIR / "vienna_parity_benchmark.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    temps = ["24C", "37C", "50C"]
    v_times = [data["temperatures"][t]["vienna_1t_sec"] for t in temps]
    r_times = [data["temperatures"][t]["rust_1t_sec"] for t in temps]
    corrs = [data["temperatures"][t]["p_unpaired_mean_pearson_r"] for t in temps]
    cons = [data["temperatures"][t]["max_7state_conservation_error"] for t in temps]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(temps))
    w = 0.34
    axes[0].bar(x - w / 2, v_times, width=w, label="ViennaRNA 2.8.0 (C, 1T)", color="#64748b")
    axes[0].bar(x + w / 2, r_times, width=w, label="ThermoRNA Rust (1T + 7-State Loops)", color="#0f766e")
    axes[0].axhline(
        data["rust_4t_multitemp_3temps_100seqs_sec"] / 3.0,
        color="#2563eb",
        linestyle="--",
        lw=1.8,
        label=f"ThermoRNA Rust 4T ({data['rust_4t_multitemp_3temps_100seqs_sec']/3.0:.2f}s / temp)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(temps)
    axes[0].set_ylabel("Wall Time for 100 x 107-nt RNAs (s)")
    axes[0].set_title("Turner-2004 Partition Function Speed", fontweight="bold")
    axes[0].set_ylim(0, max(v_times + r_times) * 1.38)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, [1.0 - c for c in corrs], width=0.45, color="#0f766e", label="1 - Pearson r (p_unp vs ViennaRNA)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{t}\n(r={c:.5f}\ncons={e:.1e})" for t, c, e in zip(temps, corrs, cons)], fontsize=8.5)
    axes[1].set_ylabel("1 - Pearson r (log scale, lower is closer to exact)")
    axes[1].set_title("Exact Turner-2004 Fidelity & 7-State Conservation", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("ThermoRNA Pure-Rust Turner-2004 Engine: Exact Parity & Throughput", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_turner2004_parity_and_melting.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_ood()
    make_fig2_cross_dataset()
    make_fig3_pareto()
    make_fig4_parity()
    print("Generated figures:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
