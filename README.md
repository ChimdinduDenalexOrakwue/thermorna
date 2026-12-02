# ThermoRNA

[![Web App](https://img.shields.io/badge/web-thermorna.com-C84B31)](https://thermorna.com)
[![Checkpoints](https://img.shields.io/badge/checkpoints-v0.1.0--checkpoints-047857)](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733470.svg)](https://doi.org/10.5281/zenodo.24733470)
[![PyPI](https://img.shields.io/pypi/v/thermorna?color=2457C5)](https://pypi.org/project/thermorna/)
[![Rust Engine](https://img.shields.io/pypi/v/thermorna-rs?label=thermorna-rs&color=C84B31)](https://pypi.org/project/thermorna-rs/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

> **Try it live in your browser (zero install):** **[thermorna.com](https://thermorna.com)**

## The Problem in Plain English

Every mRNA therapeutic is a fragile molecular ribbon carrying a protein recipe inside an aqueous formulation. Unlike double-stranded DNA, RNA carries a reactive chemical hook (`2'-OH`) on every nucleotide: wherever the ribbon stays loose and unpaired, water and $\mathrm{Mg}^{2+}$ can cleave the strand via in-line transesterification. Yet naively folding the entire coding sequence into a super-tight hairpin creates an opposite liability: it locks up the `5'-AUG` start gate so human ribosomes struggle to initiate translation, elevates innate-immunity uridine/`UpA` motifs, and introduces long repeating homopolymer runs (`> 4 nt`) that impede DNA/RNA synthesis. **ThermoRNA** models both sides of that trade-off—computing exact multi-temperature Boltzmann loop ensembles to predict chemical degradation hotspots and designing synonymous codons under explicit manufacturability and initiation constraints while keeping the encoded protein 100% identical.

![ThermoRNA Multi-Temperature Hydrolysis & Synonymous mRNA Codon Design](docs/figures/thermorna_hero.svg)

---

## Why This Is Hard (And Where Standard AI Breaks)

Predicting RNA hydrolysis requires knowing the **entire thermal ensemble** of conformations an mRNA samples across ambient (`24°C`), physiological (`37°C`), and thermal-stress (`50°C`) temperatures—not just a single minimum-free-energy (MFE) snapshot. Classic baselines (`ViennaRNA` average unpaired probability, `AUP`; `DegScore 2.1`) collapse everything into a single 37°C snapshot, missing how weak hairpins unzip under thermal stress and overlooking exact loop geometry (`hairpin`, `bulge`, `internal`, `multiloop`, `exterior`).

Pure sequence neural networks face a different failure mode: mRNA degradation training sets are short (`107`-nt OpenVaccine hairpins), whereas real human therapeutic mRNAs span `579–4,440+` nucleotides. Sequence-only deep networks overfit short training motifs (`0.3389` MCRMSE at `1.05M` params and `0.3377` at `1.42M` params on held-out sequence clusters; `0.4668–0.4680` on longer `130`-nt sequences from a held-out round) and fail to extrapolate equilibrium base pairing across unseen kilobase transcripts. Meanwhile, naive MFE-only codon optimizers trap the `5'-AUG` start site (`−17.97 kcal/mol` on eGFP; `−14.45 kcal/mol` on Human CFTR) and introduce unmanufacturable homopolymer runs (`> 4 nt`).

---

## How It Works (The Core Breakthrough)

**ThermoRNA** couples an exact pure-Rust statistical-mechanics engine with multi-temperature degradation physics and a manufacturability-constrained synonymous codon designer:

1. **Memory-Safe Rust (`0 unsafe`) Exact Turner-2004 7-State Partition Function (`thermorna_rs`):** Rather than relying on Monte Carlo sampling or single-MFE snapshots, `thermorna_rs` analytically derives all **7 exact Boltzmann loop-context probabilities** ($p_{\text{ext}}, p_{\text{hp}}, p_{\text{bulge}}, p_{\text{int}}, p_{\text{ml}}, p_{\text{paired\_deep}}, p_{\text{paired\_closing}}$) at arbitrary temperatures (`24°C`, `37°C`, `50°C`) in one exact inside–outside pass—verified to **`≤ 1.42 × 10⁻¹⁴`** probability-sum error and **`r = 0.9998`** parity against `ViennaRNA 2.8.0`, running `24–29%` faster on 1 thread (`1.17 s` vs. `1.65 s` for 100 RNAs at `37°C`) and scaling cleanly via $O(N W^2)$ overflow-free banded folding to full-length **`4,440`-nt Human CFTR** (`2.64 s`, `cons_err = 1.77 × 10⁻¹³`).
2. **Exact Boltzmann Physics + Pair-Biased Graph Attention (`ThermoRNA-Physics` & `ThermoRNA-Hybrid`):** Feeding exact 7-state loop ensembles and base-pair probability (BPP) graphs into linear `Ridge`, `HistGBDT`, or a length-equivariant Pair-Biased Graph Transformer + Gated Dilated Conv1D slashes OOD degradation error by `~28%` vs. parameter-matched sequence-only deep learning.
3. **Non-Pathogen Synonymous Multi-Objective Codon Designer (`ThermoRNA-Pareto`):** Combines frame-0 stem-loop codon-block Turner-2004 dynamic programming, explicit **5'-AUG initiation decoupling** (empirically grounded on PERSIST-seq wet-lab ribosome-loading data: `n = 209`, `ρ = +0.1592`), and BPP-guided compensatory paired-codon (`A-U/G-U → G-C`) refinement under strict `Homopolymer ≤ 4 nt` manufacturability—guaranteeing **100% identical amino-acid translation**.

---

## Real-World Wet-Lab Benchmarks & Modeled Design Results

Every experimental benchmark below is audited on strictly held-out splits (`238` test RNAs across `89` sequence clusters; `0` shared 18-mers, max positional identity `0.4861`, two-sided 5,000-bootstrap tests) with zero synthetic data ([`results/ood_benchmarks.json`](results/ood_benchmarks.json), [`results/capacity_matched_ablation.json`](results/capacity_matched_ablation.json), [`results/cross_dataset_zero_shot.json`](results/cross_dataset_zero_shot.json), [`results/pareto_therapeutic_summary.csv`](results/pareto_therapeutic_summary.csv)):

- **`−44.0%` Lower Held-Out Degradation Error (Capacity-Matched):** On `OpenVaccine-107` Cluster-OOD (`238` RNAs across `89` clusters), flagship `ThermoRNA-Hybrid (Multi-Temp, 1.39M)` reaches **`0.2415` MCRMSE** (`r = 0.8662`, `ρ = 0.8501`)—cutting error by **`−44.0%`** vs. `ViennaRNA-AUP` (`0.4310`), **`−41.2%`** vs. `DegScore 2.1` (`0.4110`), **`−28.7%`** vs. `1.05M` `Seq-Only Neural` (`0.3389`), and **`−28.5%`** vs. `1.42M` `Seq-Only Neural` (`0.3377`; two-sided paired bootstrap `p = 4.0 × 10⁻⁴`). On `OpenVaccine-130` Length+Round OOD (`n = 1,172`), it reaches **`0.3677`** (`−25.7%` vs. `ViennaRNA-AUP` `0.4951`; strict zero-20mer `0.3681`).
- **Honest Capacity-Matched Multi-Temperature Ablation (`~1.03M` and `~1.39M`):** At `~1.03M` parameters, `ThermoRNA-Hybrid 37°C-Only` (`0.2425` / `0.3696`) and `Multi-Temp` (`0.2443` / `0.3699`) both beat `1.05M Seq-Only Neural` by `~28%` (`p = 4.0 × 10⁻⁴`). Directly comparing `Multi-Temp` vs. `37°C-Only` shows **no statistically significant MCRMSE difference** at either `1.03M` (`107: Δ = +0.00185, p = 0.070`; `130: Δ = +0.00032, p = 0.528`) or `1.39M` (`107: Δ = +0.00006, p = 0.941`; `130: Δ = −0.00063, p = 0.142`). Exact `37°C` 7-state Boltzmann loop physics + pair-biased graph topology drives the OOD gain, while multi-temperature partition functions supply direct thermal-melting profiles and `50°C` design objectives.
- **Zero-Shot Transfer on Full-Length PERSIST-seq Amplicon Degradation Rates (`n = 193`, `504–1,588 nt`):** Trained strictly on `1,112` short `107`-nt RNAs, `ThermoRNA-Physics Ridge` ranks `#1` on wet-lab amplicon degradation rate `k_deg/hr` (**`r = 0.7739`**, **`ρ = 0.6046`**) and `ThermoRNA-Hybrid (50°C)` ranks `#2` (`r = 0.7652`, `ρ = 0.5978`)—with overlapping Pearson CIs vs. published Kaggle `#1` `Nullrecurrent` (`r = 0.7596, p = 0.329/0.635`) and statistically significant Spearman rank gains (`Δρ = +0.0757, p = 0.040`; `Δρ = +0.0689, p = 0.036`). On constant-length `NLuc Eterna` (`n = 69`), `Hybrid (pH 10)` ranks 1st (`ρ = 0.6144, r = 0.6508`, overlapping CIs vs. `DegScore 2.1`/`Kazuki2`) while `Hybrid (50°C)` ranks **2nd by Spearman (`0.6083`) and 5th by Pearson (`0.6016`)**. On **Stanford Ribonanza** (`1,000` paired unseen RNAs), `ThermoRNA-Hybrid` leads `2A3_MaP` (`0.4376` vs. `0.4099`) while training-free `ThermoRNA-Rust 37°C` leads `DMS_MaP` (`0.5907`).

### Wet-Lab Held-Out Degradation & Zero-Shot Transfer Benchmarks

| Model | Params | 107-Cluster MCRMSE ↓ (`238` RNAs, `89` clusters) | 130-nt Held-Out MCRMSE ↓ (`n=1,172`) | PERSIST-seq `k_deg/hr` `r` / `ρ` ↑ (`n=193`) | Ribonanza `2A3` / `DMS` `ρ` ↑ |
|---|---:|---:|---:|---:|---:|
| `ViennaRNA` (Published) | — | 0.4310 | 0.4951 | 0.6599 / 0.5753 | 0.4099 / 0.5905 |
| `DegScore 2.1` (Published) | — | 0.4110 | 0.4863 | 0.7198 / 0.5620 | — |
| `Nullrecurrent` (Kaggle #1, Pub.) | — | — | — | 0.7596 / 0.5289 | — |
| `Seq-Only Neural (1.05M / 1.42M)` | 1.05M / 1.42M | 0.3389 / 0.3377 | 0.4668 / 0.4680 | — | — |
| **`ThermoRNA-Physics (Ridge)`** | 1.5k | 0.3099 | 0.4298 | **0.7739 / 0.6046** | 0.4085 / 0.4505 |
| **`ThermoRNA-Physics (HistGBDT)`** | trees | 0.2671 | 0.3939 | — | — |
| `ThermoRNA-Hybrid (37°C / MT, 1.03M)` | 1.03M | 0.2425 / 0.2443 | 0.3696 / 0.3699 | — | — |
| **`ThermoRNA-Hybrid (Multi-Temp, 1.39M)`** | 1.39M | **0.2415** *(37°C: 0.2414)* | **0.3677** *(37°C: 0.3683)* | 0.7652 / 0.5978 *(50°C)* | **0.4376** / 0.4797 |

*(Training-free Turner-2004 `ThermoRNA-Rust 37°C` reaches `0.5907` on Ribonanza `DMS_MaP`, and 29-weight Fixed A Priori `ThermoRNA-Mechanistic` reaches `r = 0.7283` on PERSIST-seq.)*

### Modeled In Silico Non-Pathogen Codon Design Outputs (`51/51` Verified, `Homopolymer ≤ 4 nt`)

*Important: All stability fold ratios below are **modeled computational estimates** (not wet-lab storage measurements); prospective experimental synthesis and accelerated stability assays are required.*

| Non-Pathogen Target Protein (Length, Rust Time) | Flagship Design | Modeled `50°C` Stability vs. CAI | Indep. `DegScore 2.1` Estimate | Human `CAI` | `5'-AUG ΔG` (kcal/mol) | `U% / UpA` |
|---|---|---:|---:|---:|---:|---:|
| **Human EPO (`hEPO`)** (`579 nt`, `18.9 s`) | `ThermoRNA-Pareto-ColdChain` | **1.38×** *(37°C: 1.39×)* | **1.10×** | 0.804 | **−6.53** *(vs −13.49 CAI)* | 18.1% / 10 |
| **Enhanced GFP (`eGFP`)** (`852 nt`, `13.9 s`) | `ThermoRNA-Pareto-UltraStable` | **1.28×** *(**1.64×** vs ModernaRef)* | **1.07×** *(1.24× vs ref)* | 0.827 | **−6.80** *(vs −17.97 MFE)* | 18.7% / 28 |
| **Firefly Luciferase** (`1,650 nt`, `21.8 s`) | `ThermoRNA-Pareto-ColdChain` | **1.17×** *(37°C: 1.18×)* | **1.05×** | 0.842 | **−2.53** *(vs −9.14 CAI)* | 20.0% / 33 |
| **Human Factor IX (`hFIX`)** (`1,383 nt`, `23.6 s`) | `ThermoRNA-Pareto-UltraStable` | **1.16×** *(37°C: 1.20×)* | **1.01×** | 0.814 | **−5.11** *(vs −11.06 CAI)* | 20.4% / 52 |
| **Human CFTR (`P13569`)** (`4,440 nt`, `91.5 s`) | `ThermoRNA-Pareto-ColdChain` | **1.11×** *(37°C: 1.12×)* | **1.02×** | 0.827 | **−3.23** *(vs −12.47 CAI)* | 22.1% / 127 |

> ### What It Does Not Do (Honest Limitations)
> - **Modeled in silico designs vs. wet-lab storage validation:** All `51` non-pathogen codon designs are computationally evaluated using Turner-2004 thermodynamics and independently checked with `ViennaRNA 2.8.0` and `DegScore 2.1`; prospective chemical synthesis, accelerated hydrolysis testing, and cellular expression assays remain essential before clinical use.
> - **Banded span trade-off on very long-range base pairs (`> 200 nt`):** Fast banded folding enables `2.64 s` `4,440`-nt Human CFTR folding (`W = 150`) and `0.81 s` `1,098`-nt PERSIST-seq folding (`W = 200`), omitting rare `> W` pairings (explaining lower raw training-free banded `AUP` on length-normalized PERSIST-seq `0.0946` vs. global ViennaRNA `0.2386`).
> - **Canonical uridine parameters vs. `m¹Ψ`:** `thermorna_rs` uses canonical unmodified Turner-2004 ribonucleotide parameters (`A/C/G/U`), not `N¹`-methylpseudouridine (`m¹Ψ`) parameters or LNP delivery dynamics.
> - **Upstream dataset audit note:** Round-1 rows inside `RYOS_FULL_23Jul2021.json.zip` duplicate magnesium-free columns into magnesium-assay columns (`corr = 1.000000`). `ThermoRNA` anchors on the verified 5-assay `Kaggle_RYOS_trainset.csv` (max raw cross-assay `r = 0.8717`) with a runtime anti-duplication guard.

---

## Try It Yourself (Quickstart)

### Install

```bash
# Recommended: install Python package + compiled pure-Rust extension via uv
uv add thermorna

# Or with pip
pip install thermorna

# Standalone memory-safe Rust CLI (from repo checkout)
cd rust && cargo run --release --no-default-features --bin thermorna-cli -- GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA 37.0 0
```

### 6-Line Python Example

```python
import thermorna_rs

seq = "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA"
res = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, True)
print(f"dG_ens={res['ensemble_dg']:.2f} kcal/mol  AUP={res['aup']:.4f}  cons_err={res['max_conservation_error']:.2e}")
```

### Model Checkpoints & Verification

All **9 PyTorch `.pt` checkpoints** (`3` flagship + `6` capacity-matched ablation models), `thermorna_physics_ridge.npz`, `ood_predictions.npz`, and exact `SHA256SUMS.txt` are published at:
- **[GitHub Release `v0.1.0-checkpoints`](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)**

```bash
# Memory-safe Rust (no unsafe) clippy + unit tests
cd rust && RAYON_NUM_THREADS=4 cargo clippy --no-default-features -- -D warnings && cargo test --release --no-default-features && cd ..

# Python + Rust unit test suite (14 tests; runs cleanly without external raw datasets)
RAYON_NUM_THREADS=4 uv run pytest -v tests/test_thermorna.py

# Standalone reproducibility verifier (downloads & SHA-256-verifies v0.1.0-checkpoints,
# runs live PyTorch re-inference + two-sided 5,000-bootstrap CIs, explicitly labels
# [LIVE RECOMPUTED] vs [ARCHIVED JSON VERIFIED])
python verify_thermorna.py
```

---

## Technical Architecture, Verification & Sister Projects

- **Verified artifacts & checkpoints:** [`results/vienna_parity_benchmark.json`](results/vienna_parity_benchmark.json), [`results/ood_benchmarks.json`](results/ood_benchmarks.json), [`results/capacity_matched_ablation.json`](results/capacity_matched_ablation.json), [`results/cross_dataset_zero_shot.json`](results/cross_dataset_zero_shot.json), [`results/pareto_therapeutic_designs.json`](results/pareto_therapeutic_designs.json), [`results/checkpoints/checkpoint_manifest.json`](results/checkpoints/checkpoint_manifest.json), [`results/checkpoints/SHA256SUMS.txt`](results/checkpoints/SHA256SUMS.txt), [`data/splits/dataset_manifest.json`](data/splits/dataset_manifest.json), and **[Release `v0.1.0-checkpoints`](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)**.
- **Source layout:** [`rust/`](rust/) (memory-safe Rust Turner-2004 engine & codon designer, no `unsafe`), [`src/thermorna/`](src/thermorna/) (data splits, features, neural models, two-sided 5,000-bootstrap metrics), [`scripts/`](scripts/) (reproducible benchmark runners), [`web/`](web/) (client-side workbench powering **[thermorna.com](https://thermorna.com)**), and standalone verifier [`verify_thermorna.py`](verify_thermorna.py).
- **Preprint (Zenodo):** [DOI: 10.5281/zenodo.24733470](https://doi.org/10.5281/zenodo.24733470) ([Zenodo Record 24733470](https://zenodo.org/records/24733470)).

### Sister Projects
- **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** ([thermoidp.com](https://thermoidp.com) · [DOI: 10.5281/zenodo.24708775](https://doi.org/10.5281/zenodo.24708775)) — First-principles disordered-protein clumping & AlphaFold-gated protein AI fusion.
- **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** ([thermoab.dev](https://thermoab.dev) · [DOI: 10.5281/zenodo.24727881](https://doi.org/10.5281/zenodo.24727881)) — Signed 3D axial electrostatics & physics-guided antibody developability.
- **[OpenADMET-PhysNet](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics)** ([DOI: 10.5281/zenodo.24733474](https://doi.org/10.5281/zenodo.24733474)) — Physics-grounded small-molecule drug safety and metabolism on tautomer-deduplicated benchmarks.

---

## Citation & License

If you use ThermoRNA, its pure-Rust Turner-2004 partition-function engine, or Pareto-optimal therapeutic mRNA designs, please cite:

> Chimdindu Denalex Orakwue (2026). *Exact Multi-Temperature RNA Partition-Function Biophysics, Loop-Hydrolysis Modeling, and Pareto-Optimal Therapeutic mRNA Codon Design*. Zenodo. https://doi.org/10.5281/zenodo.24733470

```bibtex
@misc{orakwue_2026_24733470,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {Exact Multi-Temperature RNA Partition-Function Biophysics,
                  Loop-Hydrolysis Modeling, and Pareto-Optimal Therapeutic
                  mRNA Codon Design},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733470},
  url          = {https://doi.org/10.5281/zenodo.24733470}
}
```

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT](LICENSE)
