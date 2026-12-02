# ThermoRNA

[![Web App](https://img.shields.io/badge/web-thermorna.com-C84B31)](https://thermorna.com)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733470.svg)](https://doi.org/10.5281/zenodo.24733470)
[![PyPI](https://img.shields.io/pypi/v/thermorna?color=2457C5)](https://pypi.org/project/thermorna/)
[![Rust Engine](https://img.shields.io/pypi/v/thermorna-rs?label=thermorna-rs&color=C84B31)](https://pypi.org/project/thermorna-rs/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

> **Try it live in your browser (zero install):** **[thermorna.com](https://thermorna.com)**

## The Problem in Plain English

Every mRNA vaccine or medicine is a fragile molecular ribbon carrying a protein recipe inside a tiny drop of water. Unlike double-stranded DNA, RNA has a reactive chemical hook (`2'-OH`) on every single rung: wherever the ribbon stays loose and unpaired, water molecules can snap the strand in half like tiny scissors. That self-destruction is why mRNA vaccines need ultra-cold deep freezers—yet naïvely tying the whole ribbon into a super-tight knot creates an opposite disaster: it locks up the `5'-AUG` start gate so human ribosomes cannot read the recipe, spikes innate-immunity alarms, and introduces long repeating letter runs that jam DNA/RNA synthesis. **ThermoRNA** solves both sides of that trade-off—predicting exactly which bases break at elevated temperatures and redesigning synonymous codons to extend shelf life while keeping the encoded protein 100% identical and easy to translate.

![ThermoRNA Multi-Temperature Hydrolysis & Synonymous mRNA Shelf-Life Design](docs/figures/thermorna_hero.svg)

---

## Why This Is Hard (And Where Standard AI Breaks)

Predicting RNA hydrolysis requires knowing the **entire thermal ensemble** of shapes an mRNA molecule breathes through at storage (`24°C`), body (`37°C`), and stress (`50°C`) temperatures—not just a single frozen minimum-free-energy (MFE) cartoon. Standard thermodynamic baselines (`ViennaRNA` average unpaired probability, `AUP`; `DegScore 2.1`) collapse everything into a single 37°C snapshot, missing how weak hairpins unzip first when a vial warms up and overlooking which exact loop geometry (`hairpin`, `bulge`, `internal`, `multiloop`, `external`) leaves a nucleotide exposed to in-line attack.

Pure sequence neural networks face a different failure mode: mRNA stability training sets are short (`107`-nt OpenVaccine fragments), whereas real therapeutic mRNAs span `500–3,819+` nucleotides. Sequence-only deep networks overfit short training motifs (`0.3389` mean columnwise RMSE, `MCRMSE`, on held-out sequence clusters; `0.4668` on longer `130`-nt sequences from a held-out experimental round) and cannot reliably extrapolate physical unfolding across unseen 10×-longer clinical transcripts. Even worse, naive MFE-only codon optimizers frequently fold the `5'-AUG` start site shut (`−17.97 kcal/mol` on eGFP) and produce unmanufacturable homopolymer runs (`> 4` identical nucleotides in a row).

---

## How It Works (The Core Breakthrough)

**ThermoRNA** couples an exact pure-Rust statistical-mechanics engine with multi-temperature degradation physics and a manufacturability-constrained codon designer:

1. **Memory-Safe Rust (no `unsafe`) Exact Turner-2004 7-State Partition Function (`thermorna_rs`):** Rather than relying on Monte Carlo sampling or single-MFE snapshots, `thermorna_rs` analytically derives all **7 exact Boltzmann loop-context probabilities** ($p_{\text{ext}}, p_{\text{hp}}, p_{\text{bulge}}, p_{\text{int}}, p_{\text{ml}}, p_{\text{paired\_deep}}, p_{\text{paired\_closing}}$) at any temperature (`24°C`, `37°C`, `50°C`) in one exact inside–outside pass—verified to **`≤ 1.42 × 10⁻¹⁴`** probability-sum error and **`r = 0.9998`** parity against `ViennaRNA 2.8.0` while running faster on 1 thread (`1.28 s` vs. `1.69 s` for 100 RNAs at `37°C`) and scaling cleanly via $O(N W^2)$ banded folding (limiting base-pair span to $\le W$ nucleotides) to full `3,819`-nt SARS-CoV-2 Spike (`1.90 s`, zero float64 overflow).
2. **Multi-Temperature Physics + Pair-Biased Graph Attention (`ThermoRNA-Physics` & `ThermoRNA-Hybrid`):** Feeding the exact 3-temperature 7-state loop ensemble and base-pair probability (BPP) matrices into linear `Ridge`, `HistGBDT`, or a Pair-Biased Graph Transformer + Gated Dilated Conv1D dramatically outperforms both classic thermodynamic baselines and pure neural models under strict held-out sequence-cluster and length out-of-distribution (OOD) splits.
3. **Synonymous Multi-Objective Trade-Off Codon Designer (`ThermoRNA-Pareto`):** Combines reading-frame-aligned stem-loop codon-block Turner-2004 dynamic programming, explicit **5'-AUG initiation decoupling** (empirically grounded on PERSIST-seq wet-lab ribosome-loading data: `n = 209`, `ρ = +0.1592`), and BPP-guided compensatory paired-codon (`A-U/G-U → G-C`) refinement under strict `Homopolymer ≤ 4 nt` manufacturability—guaranteeing **100% identical amino-acid translation**.

---

## Real-World Impact & Key Results

Every metric below is audited on strictly held-out splits (`0` shared 18-mers, max positional identity `0.4861`, 5,000 bootstraps) with zero synthetic data ([`results/ood_benchmarks.json`](results/ood_benchmarks.json), [`results/cross_dataset_zero_shot.json`](results/cross_dataset_zero_shot.json), [`results/pareto_therapeutic_summary.csv`](results/pareto_therapeutic_summary.csv)):

- **`−44.0%` Lower Held-Out Degradation Error:** On held-out `OpenVaccine-107` sequence clusters (`n = 238`), `ThermoRNA-Hybrid (Multi-Temp)` reaches **`0.2415` MCRMSE** (`r = 0.8662`, `ρ = 0.8501`)—cutting error by **`−44.0%`** vs. `ViennaRNA` average unpaired probability (`0.4310`), **`−41.2%`** vs. published `DegScore 2.1` (`0.4110`), and **`−28.7%`** vs. `Seq-Only Neural` (`0.3389`; every paired bootstrap `p = 2.0 × 10⁻⁴`). On longer `130`-nt sequences from a held-out experimental round (`n = 1,172`), it cuts error by **`−25.7%`** vs. `ViennaRNA` (`0.3677` vs. `0.4951`; strict zero-20mer `0.3681`).
- **`#1` Direct Transfer on Full-Length Therapeutic mRNAs (`PERSIST-seq`):** Trained strictly on `1,112` short `107`-nt RNAs with zero fine-tuning, `ThermoRNA-Physics Ridge` ranks **`#1` direct transfer** on wet-lab in-solution degradation across `193` full-length mRNAs (`504–1,588` nt; **`r = 0.7739`**, **`ρ = 0.6046`**), with `ThermoRNA-Hybrid (50°C)` `#2` (`r = 0.7652`, `ρ = 0.5978`)—surpassing published OpenVaccine Kaggle `#1` `Nullrecurrent` (`r = 0.7596`), `#2` `Kazuki2` (`0.7367`), `DegScore 2.1` (`0.7198`), and `ViennaRNA` (`0.6599`). On **Stanford Ribonanza** (`1,000` paired unseen RNAs), `ThermoRNA-Hybrid` leads `2A3_MaP` (`0.4376` vs. `0.4099`) while training-free (Turner-2004) `ThermoRNA-Rust 37°C` leads `DMS_MaP` (`0.5907`).
- **Synonymous Cold-Chain Shelf-Life Gains Across 5 Clinical & Reference Proteins (`51/51` Designs Verified):** Enforcing `100%` identical protein translation, `Homopolymer ≤ 4 nt`, high human Codon Adaptation Index (`CAI`, `0.80–0.91`), and an open `5'-AUG` initiation gate (`−0.9` to `−6.8 kcal/mol`), `ThermoRNA-Pareto` delivers **`1.38×`** 50°C shelf life on **human EPO (`hEPO`)** (`579 nt`), **`1.28×`** vs. CAI-Optimal and **`1.64×`** vs. the wet-lab PERSIST-seq **Moderna-style reference** coding sequence (`ModernaRef`) on **eGFP** (`852 nt`), **`1.20×`** on full-length **SARS-CoV-2 Spike** (`3,819 nt`), **`1.17×`** on **Firefly Luciferase** (`1,650 nt`), and **`1.12×`** on **Spike RBD** (`672 nt`)—independently corroborated by `DegScore 2.1` half-life (`1.05×–1.10×` vs. CAI; `1.24×` on eGFP vs. Moderna-style reference).

### Held-Out Degradation & Direct-Transfer Full-Length mRNA Benchmarks

| Model | 107-Cluster MCRMSE ↓ (`n=238`) | 130-nt Held-Out MCRMSE ↓ (`n=1,172`) | PERSIST-seq `k_deg/hr` `r` ↑ (`n=193`) | PERSIST-seq `ρ` ↑ | Ribonanza `2A3` / `DMS` `ρ` ↑ |
|---|---:|---:|---:|---:|---:|
| `ViennaRNA` (Published) | 0.4310 | 0.4951 | 0.6599 | 0.5753 | 0.4099 / 0.5905 |
| `DegScore 2.1` (Published) | 0.4110 | 0.4863 | 0.7198 | 0.5620 | — |
| `Nullrecurrent` (OpenVaccine Kaggle #1) | — | — | 0.7596 | 0.5289 | — |
| `Seq-Only Neural (Conv+Trans)` | 0.3389 | 0.4668 | — | — | — |
| **`ThermoRNA-Physics (Ridge)`** | 0.3099 | 0.4298 | **0.7739** | **0.6046** | 0.4085 / 0.4505 |
| **`ThermoRNA-Physics (HistGBDT)`** | 0.2671 | 0.3939 | — | — | — |
| **`ThermoRNA-Hybrid (Multi-Temp)`** | **0.2415** | **0.3677** | 0.7652 *(50°C)* | 0.5978 *(50°C)* | **0.4376** / 0.4797 |

*(Training-free (Turner-2004) `ThermoRNA-Rust 37°C` reaches `0.5907` on Ribonanza `DMS_MaP`, and training-free 29-weight `ThermoRNA-Mechanistic` reaches `r = 0.7283` on PERSIST-seq.)*

### Synonymous Therapeutic mRNA Trade-Off Summary (100% Exact Protein, `Homopolymer ≤ 4 nt`)

| Target Protein (Length, Rust Time) | Flagship Design | `t₁/₂ (37°C / 50°C)` vs. CAI | Indep. `DegScore 2.1` Half-Life | Human `CAI` | `5'-AUG ΔG` (kcal/mol) | `U% / UpA` *(cleavage-prone U–A)* |
|---|---|---:|---:|---:|---:|---:|
| **Human EPO (`hEPO`)** (`579 nt`, `10.3 s`) | `ThermoRNA-Pareto-ColdChain` | **1.39× / 1.38×** | **1.10×** | 0.804 | **−6.53** *(vs −13.49 CAI)* | 18.1% / 10 |
| **Enhanced GFP (`eGFP`)** (`852 nt`, `10.1 s`) | `ThermoRNA-Pareto-UltraStable` | **1.30× / 1.28×** *(**1.64×** vs Moderna ref)* | **1.07×** *(1.24× vs ref)* | 0.827 | **−6.80** *(vs −17.97 MFE)* | 18.7% / 28 |
| **SARS-CoV-2 Spike** (`3,819 nt`, `34.3 s`) | `ThermoRNA-Pareto-UltraStable` | **1.22× / 1.20×** | **1.05×** | 0.800 | **−0.98** *(vs −13.33 CAI)* | 23.1% / 146 |
| **Firefly Luciferase** (`1,650 nt`, `18.4 s`) | `ThermoRNA-Pareto-ColdChain` | **1.18× / 1.17×** | **1.05×** | 0.842 | **−2.53** *(vs −9.14 CAI)* | 20.0% / 33 |
| **Spike RBD** (`672 nt`, `9.8 s`) | `ThermoRNA-Pareto-ColdChain` | **1.13× / 1.12×** | 1.01× | 0.822 | **−1.38** *(vs −13.60 CAI)* | 21.7% / 31 |

> ### What It Does Not Do (Honest Limitations)
> - **Banded span trade-off on very long-range base pairs (`> 200 nt`):** Fast `W = 200` banded folding (capping base-pair span at 200 nt) enables `< 2 s` full-length Spike folding, but omits rare `> 200 nt` long-range pairings (explaining why raw training-free (Turner-2004) banded `AUP` scores `0.0946` vs. global ViennaRNA `0.2386` on length-normalized PERSIST-seq, though trained `ThermoRNA-Physics Ridge` and `ThermoRNA-Hybrid` still rank `#1` and `#2` overall on full-transcript degradation rate `k_deg/hr`).
> - **In-solution chemical stability vs. in-vivo modified nucleosides:** Our partition-function model uses unmodified canonical Turner-2004 ribonucleotide parameters (`A/C/G/U`), not `N¹`-methylpseudouridine (`m¹Ψ`) modifications or lipid-nanoparticle (LNP) delivery dynamics; wet-lab synthesis and cellular expression verification remain essential before clinical use.
> - **Upstream dataset audit note:** Round-1 rows inside the public OpenVaccine archive (`RYOS_FULL_23Jul2021.json.zip`) duplicate magnesium-free columns into magnesium-assay columns (`corr = 1.000000`). `ThermoRNA` therefore loads the verified 5-assay `Kaggle_RYOS_trainset.csv` with a runtime anti-duplication guard.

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

### Verification & Unit Tests

```bash
# Memory-safe Rust (no unsafe) clippy + unit tests (Turner-2004 parity, 7-state conservation, codon designer)
cd rust && RAYON_NUM_THREADS=4 cargo clippy --no-default-features -- -D warnings && cargo test --release --no-default-features && cd ..

# Python + Rust unit test suite (runs cleanly without external raw datasets)
RAYON_NUM_THREADS=4 uv run pytest -v tests/test_thermorna.py

# Standalone verifier script
python verify_thermorna.py
```

---

## Technical Architecture, Verification & Sister Projects

- **Verified data & figures:** [`results/vienna_parity_benchmark.json`](results/vienna_parity_benchmark.json), [`results/ood_benchmarks.json`](results/ood_benchmarks.json), [`results/cross_dataset_zero_shot.json`](results/cross_dataset_zero_shot.json), [`results/pareto_therapeutic_designs.json`](results/pareto_therapeutic_designs.json), [`results/figures/`](results/figures/), and SHA-256 dataset manifest [`data/splits/dataset_manifest.json`](data/splits/dataset_manifest.json).
- **Source layout:** [`rust/`](rust/) (memory-safe Rust Turner-2004 engine & codon designer, no `unsafe`), [`src/thermorna/`](src/thermorna/) (data splits, features, neural models, 5,000-bootstrap metrics), [`scripts/`](scripts/) (reproducible benchmark runners), [`web/`](web/) (client-side workbench powering **[thermorna.com](https://thermorna.com)**), and standalone verifier [`verify_thermorna.py`](verify_thermorna.py).
- **Preprint (Zenodo):** [DOI: 10.5281/zenodo.24733470](https://doi.org/10.5281/zenodo.24733470) ([Zenodo Record 24733470](https://zenodo.org/records/24733470)).

### Sister Projects
- **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** ([thermoidp.com](https://thermoidp.com) · [DOI: 10.5281/zenodo.24708775](https://doi.org/10.5281/zenodo.24708775)) — First-principles disordered-protein clumping & AlphaFold-gated protein AI fusion.
- **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** ([thermoab.dev](https://thermoab.dev) · [DOI: 10.5281/zenodo.24727881](https://doi.org/10.5281/zenodo.24727881)) — Signed 3D axial electrostatics & physics-guided antibody developability.
- **[OpenADMET-PhysNet](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics)** ([DOI: 10.5281/zenodo.24733474](https://doi.org/10.5281/zenodo.24733474)) — Physics-grounded small-molecule drug safety and metabolism on tautomer-deduplicated benchmarks.

---

## Citation & License

If you use ThermoRNA, its pure-Rust Turner-2004 partition-function engine, or Pareto-optimal therapeutic mRNA designs, please cite the Zenodo preprint:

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
