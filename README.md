# ThermoRNA

[![Web App](https://img.shields.io/badge/web-thermorna.com-C84B31)](https://thermorna.com)
[![Checkpoints](https://img.shields.io/badge/checkpoints-v0.1.0--checkpoints-047857)](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733469.svg)](https://doi.org/10.5281/zenodo.24733469)
[![PyPI](https://img.shields.io/pypi/v/thermorna?color=2457C5)](https://pypi.org/project/thermorna/)
[![Rust Engine](https://img.shields.io/pypi/v/thermorna-rs?label=thermorna-rs&color=C84B31)](https://pypi.org/project/thermorna-rs/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

> **Try it live in your browser (zero install):** **[thermorna.com](https://thermorna.com)**

## The Problem in Plain English

Every mRNA medicine is a fragile strand of genetic code floating in water. Unlike double-stranded DNA, each RNA letter carries a reactive chemical group (`2'-OH`). When a section of mRNA hangs loose in an open loop, water and magnesium ions (`Mg²⁺`) can snap the strand right there.

You might think the fix is simple: fold the whole strand as tightly as possible. That backfires for three reasons:
1. Tight knots near the `5'-AUG` start signal block cells from reading the mRNA.
2. Careless letter choices add extra `U` and `UpA` pairs that break fast and trigger cell stress.
3. Long streaks of the same letter (`> 4` in a row, like `AAAAA`) cause copying slips during lab synthesis.

**ThermoRNA** tackles both sides of this puzzle. It maps how an mRNA strand folds at `24°C`, `37°C`, and `50°C`, predicts where loops will break, and swaps matching three-letter codons to shield weak spots while keeping the protein 100% identical.

![ThermoRNA Multi-Temperature Hydrolysis & Non-Pathogen mRNA Codon Design](docs/figures/thermorna_hero.svg)

---

## Why Standard Tools Fall Short

An mRNA strand does not sit in one frozen shape. As heat rises from room temperature (`24°C`) to body heat (`37°C`) to heat stress (`50°C`), weak pairs unzip and expose new loops. Older baselines like `ViennaRNA` average unpaired probability (`AUP`) and `DegScore 2.1` look at a single `37°C` snapshot, so they miss how loops open under heat.

Sequence-only deep learning has a different problem. Public RNA breakdown datasets contain short strands (`107` bases), while real human mRNAs run `579` to `4,440+` bases long. Neural networks trained on raw letters memorize short patterns and lose accuracy on new RNA families (`0.3389` error at `1.05M` params; `0.3377` at `1.42M` params).

---

## How ThermoRNA Works

ThermoRNA pairs a fast physics engine with machine learning and a safe codon designer:

1. **Pure-Rust Folding Engine (`thermorna_rs`, zero `unsafe` code):** Most tools guess shapes by random sampling. Our engine computes the exact chance each base sits in **7 fold shapes** (deep stem, stem edge, hairpin loop, internal loop, bulge, junction, or open end) at `24°C`, `37°C`, and `50°C`. Those 7 chances sum to `1.0` within `1.42 × 10⁻¹⁴`, matching `ViennaRNA 2.8.0` (`r = 0.9998` at `37°C`) while running `24–29%` faster on 1 thread. Banded folding handles full-length `4,440`-base Human CFTR in `2.64 s`.
2. **Physics-Guided Breakdown Models (`ThermoRNA-Physics` & `ThermoRNA-Hybrid`):** We feed exact 7-state loop chances and base-pair graphs into linear `Ridge`, `HistGBDT`, or a graph neural net. This cuts error on unseen RNAs by `~28%` compared to size-matched sequence-only AI (`p = 4.0 × 10⁻⁴`).
3. **Non-Pathogen Codon Designer (`ThermoRNA-Pareto`):** Searches matching codons that build the exact same amino acids. It builds strong `G–C` paired stems along the body and keeps the `5'-AUG` start gate open (backed by lab ribosome data, `n = 209`, `ρ = +0.1592`). It also cuts `UpA` pairs and caps identical letters at `≤ 4` in a row.

---

## Key Results

### 1. Real Lab Benchmarks (Strict Held-Out Splits, Zero Synthetic Data)

We train strictly on `1,112` short RNAs (`89` clusters), tune on `239` RNAs (`90` clusters), and test on `238` unseen RNAs (`89` clusters, zero shared 18-base stretches, max identity `0.4861`). We then test untouched (zero-shot) on longer `130`-nt RNAs (`n = 1,172`), full-length `PERSIST-seq` lab mRNAs (`n = 193`), and `Stanford Ribonanza` RNAs (`n = 1,000`).

| Model | Params | 107-nt Unseen Error ↓ (MCRMSE) | 130-nt Unseen Error ↓ (MCRMSE) | PERSIST-seq Lab `k_deg/hr` `r` / `ρ` ↑ (`n=193`) | Ribonanza `2A3` / `DMS` `ρ` ↑ (`n=1,000`) |
|---|---:|---:|---:|---:|---:|
| `ViennaRNA` (Published) | — | 0.4310 | 0.4951 | 0.6599 / 0.5753 | 0.4099 / 0.5905 |
| `DegScore 2.1` (Published) | — | 0.4110 | 0.4863 | 0.7198 / 0.5620 | — |
| `Nullrecurrent` (Kaggle #1) | — | — | — | 0.7596 / 0.5289 | — |
| `Seq-Only Neural` | 1.05M / 1.42M | 0.3389 / 0.3377 | 0.4668 / 0.4680 | — | — |
| **`ThermoRNA-Physics (Ridge)`** | 1.5k | 0.3099 | 0.4298 | **0.7739 / 0.6046** | 0.4085 / 0.4505 |
| **`ThermoRNA-Physics (HistGBDT)`** | trees | 0.2671 | 0.3939 | — | — |
| `ThermoRNA-Hybrid (37°C / MT)` | 1.03M | 0.2425 / 0.2443 | 0.3696 / 0.3699 | — | — |
| **`ThermoRNA-Hybrid (Multi-Temp)`** | 1.39M | **0.2415** *(37°C: 0.2414)* | **0.3677** *(37°C: 0.3683)* | 0.7652 / 0.5978 *(50°C)* | **0.4376** / 0.4797 |

*Headline takeaways:*
- **44% lower error than ViennaRNA** (`0.2415` vs. `0.4310`) and **~28% lower error than size-matched sequence-only AI** (`p = 4.0 × 10⁻⁴`) on unseen `107`-nt RNA clusters.
- **What actually drives that gain:** At both `1.03M` and `1.39M` parameters, adding `37°C` 7-state loop physics and base-pair graphs explains the `~28%` drop. Adding `24°C/50°C` neural channels gives **no statistically clear MCRMSE change** over `37°C`-only (`p = 0.070–0.941`). Multi-temperature folding matters most for thermal melting curves and `50°C` codon design.
- **Zero-shot jump to full-length lab mRNAs:** Trained only on `107`-nt RNAs, `ThermoRNA-Physics Ridge` (`r = 0.7739`, `ρ = 0.6046`) and `ThermoRNA-Hybrid 50°C` (`r = 0.7652`, `ρ = 0.5978`) track `193` full-length `PERSIST-seq` mRNAs (`504–1,588` nt). Pearson CIs overlap with `Nullrecurrent` (`r = 0.7596`, `p = 0.329 / 0.635`), while Spearman rank gains are statistically significant (`p = 0.040 / 0.036`). Training-free `ThermoRNA-Rust 37°C` leads `Ribonanza DMS_MaP` (`0.5907`).

### 2. Modeled Codon Designs Across 5 Non-Pathogen Proteins (`51/51` Verified)

> **Important:** Every stability gain below is a **modeled computational estimate** compared with standard `CAI-Optimal` mRNA, **not proven freezer-free shelf life**. Prospective wet-lab synthesis and stability tests are still required. All 5 targets are benign human or reporter proteins (zero pathogens).

| Non-Pathogen Protein (Length, Rust Time) | Flagship Design | Modeled `50°C` Gain vs. CAI | External `ViennaRNA 2.8.0 → DegScore 2.1` | Human `CAI` | `5'-AUG ΔG` (kcal/mol) | `U% / UpA` |
|---|---|---:|---:|---:|---:|---:|
| **Human EPO (`hEPO`)** (`579 nt`, `18.9 s`) | `ThermoRNA-Pareto-ColdChain` | **1.38×** *(37°C: 1.39×)* | **1.10×** | 0.804 | **−6.53** *(vs −13.49 CAI)* | 18.1% / 10 |
| **Enhanced GFP (`eGFP`)** (`852 nt`, `13.9 s`) | `ThermoRNA-Pareto-UltraStable` | **1.28×** *(**1.64×** vs ModernaRef)* | **1.07×** *(1.24× vs ref)* | 0.827 | **−6.80** *(vs −17.97 MFE)* | 18.7% / 28 |
| **Human Factor IX (`hFIX`)** (`1,383 nt`, `23.6 s`) | `ThermoRNA-Pareto-UltraStable` | **1.16×** *(37°C: 1.20×)* | **1.01×** | 0.814 | **−5.11** *(vs −11.06 CAI)* | 20.4% / 52 |
| **Firefly Luciferase** (`1,650 nt`, `21.8 s`) | `ThermoRNA-Pareto-ColdChain` | **1.17×** *(37°C: 1.18×)* | **1.05×** | 0.842 | **−2.53** *(vs −9.14 CAI)* | 20.0% / 33 |
| **Human CFTR (`P13569`)** (`4,440 nt`, `91.5 s`) | `ThermoRNA-Pareto-ColdChain` | **1.11×** *(37°C: 1.12×)* | **1.02×** | 0.827 | **−3.23** *(vs −12.47 CAI)* | 22.1% / 127 |

Every flagship design keeps **100% identical amino acids** and obeys `Homopolymer ≤ 4 nt`.

---

## Honest Limits (What ThermoRNA Does Not Prove)

- **Computer estimates, not lab shelf-life proof:** All `51` codon designs are scored with Turner-2004 physics. We cross-check them with one external pipeline where `ViennaRNA 2.8.0` predicts the `37°C` MFE fold and Stanford `DegScore 2.1` turns its loop types into a single modeled half-life. Real lab synthesis, heat storage tests, and cell protein tests are still needed.
- **Unmodified RNA letters only:** The folding tables model standard `A/C/G/U` RNA, not chemically modified `N¹`-methylpseudouridine (`m¹Ψ`) or lipid nanoparticle shells.
- **Banded pair span on very long strands:** Fast folding on kilobase mRNAs (`W = 150` on CFTR, `W = 200` on PERSIST-seq) skips rare base pairs farther apart than `W` letters. That explains why raw banded `AUP` scores lower on length-normalized PERSIST-seq (`0.0946` vs. global ViennaRNA `0.2386`).
- **Upstream data audit:** Raw Round-1 rows in `RYOS_FULL_23Jul2021.json.zip` copy Mg-free columns into Mg assay columns (`corr = 1.000000`). ThermoRNA loads the clean 5-assay `Kaggle_RYOS_trainset.csv` (max cross-assay `r = 0.8717`) with an automatic runtime guard.

---

## Try It Yourself (Quickstart)

### Install

```bash
# Recommended: Python package + compiled pure-Rust engine via uv
uv add thermorna

# Or install with pip
pip install thermorna

# Standalone safe-Rust CLI (from repo checkout)
cd rust && cargo run --release --no-default-features --bin thermorna-cli -- GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA 37.0 0
```

### 6-Line Python Example

```python
import thermorna_rs

seq = "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA"
res = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, True)
print(f"dG_ens={res['ensemble_dg']:.2f} kcal/mol  AUP={res['aup']:.4f}  cons_err={res['max_conservation_error']:.2e}")
```

### Checkpoints & Reproducibility Commands

All **9 PyTorch `.pt` checkpoints** (`3` flagship + `6` size-matched ablation models), `thermorna_physics_ridge.npz`, `ood_predictions.npz`, and `SHA256SUMS.txt` live at **[GitHub Release `v0.1.0-checkpoints`](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)**.

```bash
# 1. Pure-Rust zero-unsafe clippy + unit tests
cd rust && RAYON_NUM_THREADS=4 cargo clippy --no-default-features -- -D warnings && cargo test --release --no-default-features && cd ..

# 2. Python + Rust unit tests (14 tests; runs without external raw datasets)
RAYON_NUM_THREADS=4 uv run pytest -v tests/test_thermorna.py

# 3. Full verifier (SHA-256 checks, live PyTorch re-inference, 5,000-bootstrap CIs)
python verify_thermorna.py
```

---

## Technical Details & Full Tables

<details>
<summary><strong>1. Rust Turner-2004 Parity vs. ViennaRNA 2.8.0 &amp; Full-Length Speed</strong></summary>

Checked across `100` real `OpenVaccine` `107`-nt RNAs (`Kaggle_RYOS_trainset.csv`, `dangles=2`, [`results/vienna_parity_benchmark.json`](results/vienna_parity_benchmark.json)):

| Temperature | `eval_structure` MAE (kcal/mol) | `dG_ens` MAE (kcal/mol) | `p_unpaired` MAE | `p_unpaired` Pearson $r$ | `BPP` Matrix Pearson $r$ | Max 7-State Sum Error | ViennaRNA 1T (100 seqs) | **ThermoRNA Rust 1T** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `24°C` | `0.11841` | `0.00963` | `0.000680` | `0.999733` | `0.999670` | `1.38e-14` | `1.6992 s` | **`1.2999 s`** |
| `37°C` | `0.00300` | `0.00726` | `0.000752` | `0.999799` | `0.999729` | `1.38e-14` | `1.6531 s` | **`1.1660 s`** |
| `50°C` | `0.10210` | `0.00527` | `0.000849` | `0.999853` | `0.999739` | `1.42e-14` | `1.5962 s` | **`1.1799 s`** |

- **7-state probability sum error:** `≤ 1.42 × 10⁻¹⁴` across all `10,700` positions (exact inside-outside math, zero Monte Carlo sampling).
- **4-thread multi-temperature batch speed (`24°C + 37°C + 50°C` together):** `0.8871 s` for `100 × 107`-nt RNAs (`112.72 seqs/s` = `338.2` exact partition functions per second).
- **Full-length mRNA banded scaling (zero float64 overflow):**
  - `1,098`-nt `PERSIST-seq` mRNA (`W = 200`): `813.15 ms`, `dG_ens = -356.96 kcal/mol`, `AUP = 0.4008`, `cons_err = 1.052e-13`.
  - `4,440`-nt Human CFTR CDS (`UniProt P13569`, `W = 150`): `2,635.99 ms` (`2.64 s`), `dG_ens = -1,825.65 kcal/mol`, `AUP = 0.3803`, `cons_err = 1.767e-13`.

![ThermoRNA Rust Parity and Speed](results/figures/fig4_turner2004_parity_and_melting.png)

</details>

<details>
<summary><strong>2. Strict Zero-Leakage Splits &amp; Size-Matched Ablation Table</strong></summary>

All 13 raw source files are SHA-256 hashed in [`data/splits/dataset_manifest.json`](data/splits/dataset_manifest.json). On `OpenVaccine-107`, we group any two strands into one cluster if they share `>= 0.50` identity, `>= 0.25` 6-mer overlap, or any 18-base stretch. That yields `268` clusters (`train = 1,112` in `89` clusters, `val = 239` in `90` clusters, `test = 238` in `89` clusters; max train-vs-test identity `0.4861`, max 6-mer Jaccard `0.1927`, `0` shared 18-mers). All `p`-values use two-sided paired 5,000-bootstrap tests (`p = 4.0e-4` when `0/5,000` samples cross zero; [`results/ood_benchmarks.json`](results/ood_benchmarks.json), [`results/capacity_matched_ablation.json`](results/capacity_matched_ablation.json)):

| Model | Params | 107-Cluster MCRMSE (95% CI) | 107 $r$ | 107 $\rho$ | 130-LenOOD MCRMSE (95% CI) | Zero-20mer (`n=1,126`) | 130 $r$ | Paired $\Delta$ vs Ref (`p`, 107 / 130) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ViennaRNA-AUP` | — | `0.4310 [0.4199, 0.4429]` | `0.4585` | `0.5849` | `0.4951 [0.4857, 0.5051]` | `0.4930` | `0.5120` | `-0.1896 / -0.1274` (`4e-4 / 4e-4`) |
| `DegScore-2.1 (Published)` | — | `0.4110 [0.4002, 0.4222]` | `0.5301` | `0.5734` | `0.4863 [0.4771, 0.4959]` | `0.4848` | `0.5092` | `-0.1695 / -0.1186` (`4e-4 / 4e-4`) |
| `DegScore-Refit (MFE Ridge)` | `1.3k` | `0.3352 [0.3256, 0.3456]` | `0.7184` | `0.6510` | `0.4568 [0.4478, 0.4660]` | `0.4558` | `0.5935` | `-0.0937 / -0.0891` (`4e-4 / 4e-4`) |
| **`ThermoRNA-Physics (Ridge)`** | `1.5k` | **`0.3099 [0.2999, 0.3210]`** | `0.7659` | `0.7337` | **`0.4298 [0.4209, 0.4389]`** | `0.4289` | `0.6578` | `-0.0684 / -0.0621` (`4e-4 / 4e-4`) |
| **`ThermoRNA-Physics (HistGBDT)`** | trees | **`0.2671 [0.2569, 0.2784]`** | `0.8341` | `0.8208` | **`0.3939 [0.3849, 0.4032]`** | `0.3936` | `0.7292` | `-0.0256 / -0.0262` (`4e-4 / 4e-4`) |
| `Seq-Only Neural (1.05M, d=144)` | `1.05M` | `0.3389 [0.3266, 0.3510]` | `0.7133` | `0.6110` | `0.4668 [0.4573, 0.4766]` | `0.4670` | `0.5627` | `-0.0945 / -0.0969` (`4e-4 / 4e-4`, vs 1.03M MT) |
| `ThermoRNA-Hybrid (37°C, 1T-GCN)` | `1.03M` | `0.2425 [0.2325, 0.2541]` | `0.8647` | `0.8455` | `0.3696 [0.3612, 0.3781]` | `0.3701` | `0.7655` | `+0.0019 / +0.0003` (`0.070 / 0.528`, n.s.) |
| `ThermoRNA-Hybrid (MT, 3T-GCN)` | `1.03M` | `0.2443 [0.2344, 0.2555]` | `0.8625` | `0.8454` | `0.3699 [0.3614, 0.3786]` | `0.3700` | `0.7633` | *1.03M Capacity-Matched Ref* |
| `Seq-Only Neural (1.42M, d=168)` | `1.42M` | `0.3377 [0.3257, 0.3497]` | `0.7139` | `0.6098` | `0.4680 [0.4585, 0.4778]` | `0.4679` | `0.5575` | `-0.0962 / -0.1003` (`4e-4 / 4e-4`, vs 1.39M MT) |
| `ThermoRNA-Hybrid (37°C-Only)` | `1.39M` | `0.2414 [0.2314, 0.2527]` | `0.8662` | `0.8493` | `0.3683 [0.3600, 0.3769]` | `0.3688` | `0.7682` | `+0.00006 / -0.00063` (`0.941 / 0.142`, n.s.) |
| **`ThermoRNA-Hybrid (Multi-Temp)`** | `1.39M` | **`0.2415 [0.2316, 0.2526]`** | **`0.8662`** | **`0.8501`** | **`0.3677 [0.3593, 0.3762]`** | **`0.3681`** | **`0.7691`** | *1.39M Flagship Ref* |

![OOD MCRMSE Comparison](results/figures/fig1_ood_mcrmse_comparison.png)

</details>

<details>
<summary><strong>3. Full PERSIST-seq &amp; Stanford Ribonanza Zero-Shot Tables</strong></summary>

Models trained strictly on `1,112` `OpenVaccine-107` RNAs and tested with zero retraining ([`results/cross_dataset_zero_shot.json`](results/cross_dataset_zero_shot.json)):

#### PERSIST-seq Full-Length mRNA Amplicon Breakdown (`n = 193` RT-PCR, `504–1,588` nt; Leppek et al. 2022)

| Model | Amplicon `k_deg/hr` Spearman (95% CI) | Amplicon `k_deg/hr` Pearson $r$ (95% CI) | Length-Norm `k_deg` Spearman | NLuc Eterna CDS (`n=69`) Spearman / Pearson |
|---|---:|---:|---:|---:|
| `ViennaRNA` (Published, Global) | `0.5753 [0.4450, 0.6911]` | `0.6599 [0.5224, 0.7716]` | `0.2386` | `0.5237 / 0.5131` |
| `EternaFold` (Published, Global) | `0.5568 [0.4238, 0.6762]` | `0.6778 [0.5481, 0.7859]` | `0.2984` | `0.4853 / 0.4674` |
| `DegScore 2.1` (Published) | `0.5620 [0.4328, 0.6752]` | `0.7198 [0.5997, 0.8168]` | `0.3497` | `0.5971 / 0.6179` |
| `Kazuki2` (Kaggle #2, Published) | `0.5366 [0.4029, 0.6544]` | `0.7367 [0.6218, 0.8298]` | `0.4589` | `0.5661 / 0.6247` |
| `Nullrecurrent` (Kaggle #1, Published) | `0.5289 [0.3933, 0.6494]` | `0.7596 [0.6684, 0.8295]` | `0.3910` | `0.5699 / 0.6024` |
| `ThermoRNA-Rust 37C` (Training-Free, `W=200`) | `0.5040 [0.3613, 0.6312]` | `0.6681 [0.5325, 0.7714]` | `0.0946` | `0.4574 / 0.4525` |
| **`ThermoRNA-Mechanistic` (Fixed A Priori, Zero-Training)** | `0.5656 [0.4348, 0.6816]` | `0.7283 [0.6160, 0.8108]` | `0.2316` | `0.5579 / 0.5573` |
| **`ThermoRNA-Physics Ridge` (Zero-Shot)** | **`0.6046 [0.4802, 0.7093]`** | **`0.7739 [0.6932, 0.8375]`** | `0.3747` | `0.4912 / 0.5312` |
| **`ThermoRNA-Hybrid` (`deg_Mg_pH10`, Zero-Shot)** | `0.5256 [0.3870, 0.6438]` | `0.7576 [0.6604, 0.8297]` | `0.4507` | **`0.6144 / 0.6508`** |
| **`ThermoRNA-Hybrid` (`deg_Mg_50C`, Zero-Shot)** | **`0.5978 [0.4709, 0.7071]`** | **`0.7652 [0.6681, 0.8382]`** | `0.4131` | `0.6083 / 0.6016` *(2nd ρ / 5th r)* |

- **Paired bootstrap uncertainty (`n = 193`):** Against `Nullrecurrent`, Pearson CIs overlap (`Ridge`: `Δr = +0.0143 [-0.0147, +0.0457], p = 0.329`; `Hybrid 50°C`: `Δr = +0.0056 [-0.0193, +0.0300], p = 0.635`), while Spearman rank gains are significant (`Ridge`: `Δρ = +0.0757 [+0.0035, +0.1522], p = 0.040`; `Hybrid 50°C`: `Δρ = +0.0689 [+0.0042, +0.1417], p = 0.036`). On `NLuc Eterna (n = 69)`, `Hybrid pH 10` ranks 1st (`ρ = 0.6144, r = 0.6508`, overlapping CIs vs `DegScore 2.1`/`Kazuki2`), while `Hybrid 50°C` ranks 2nd by Spearman (`0.6083`) and 5th by Pearson (`0.6016`).
- **5'-AUG start gate validation (`n = 209`):** Looser (less negative) $\Delta G_{5'}$ tracks higher wet-lab polysome `ribosome_load` (`Spearman = +0.1592 [+0.0244, +0.2939]`; `+0.1839` on `n = 77` synonymous CDS variants).

#### Stanford Ribonanza `2A3_MaP` & `DMS_MaP` (`n = 1,000` Paired Unseen RNAs, `115–206` nt)

| Model | `2A3_MaP` Mean Spearman (95% CI) | `2A3_MaP` Median | `DMS_MaP` (A/C) Mean Spearman (95% CI) | `DMS_MaP` Median |
|---|---:|---:|---:|---:|
| `ViennaRNA-37C p_unp` | `0.4099 [0.3999, 0.4197]` | `0.4359` | `0.5905 [0.5792, 0.6020]` | `0.6346` |
| **`ThermoRNA-Rust 37C p_unp` (Training-Free)** | `0.4099 [0.4001, 0.4198]` | `0.4370` | **`0.5907 [0.5794, 0.6022]`** | **`0.6362`** |
| `ThermoRNA-Rust 24C p_unp` (Training-Free) | `0.3973 [0.3871, 0.4075]` | `0.4276` | `0.5794 [0.5676, 0.5913]` | `0.6251` |
| `ThermoRNA-Physics Ridge` (Zero-Shot) | `0.4085 [0.4005, 0.4167]` | `0.4203` | `0.4505 [0.4394, 0.4621]` | `0.4746` |
| **`ThermoRNA-Hybrid` (Zero-Shot)** | **`0.4376 [0.4292, 0.4458]`** | **`0.4492`** | `0.4797 [0.4682, 0.4913]` | `0.5083` |

![Cross-Dataset Zero-Shot Generalization](results/figures/fig2_cross_dataset_zero_shot.png)

</details>

<details>
<summary><strong>4. Full Non-Pathogen Codon Design Comparison Table (5 Proteins, 51 Designs)</strong></summary>

All stability fold ratios below are **modeled computational estimates** (`100%` identical amino acids). Each design is cross-checked by one external pipeline where `ViennaRNA 2.8.0` predicts the `37°C` MFE structure and Stanford `DegScore 2.1` turns its loop types into a single modeled half-life ([`results/pareto_therapeutic_designs.json`](results/pareto_therapeutic_designs.json), [`results/pareto_therapeutic_summary.csv`](results/pareto_therapeutic_summary.csv)):

| Protein (Length, Rust Time) | Design Strategy | Modeled `t1/2 (37°C)` | Modeled `t1/2 (50°C)` | External `ViennaRNA 2.8.0 → DegScore 2.1` | `AUP 37°C / 50°C` | Human `CAI` | `5'-AUG dG` (kcal/mol) | `U% / UpA` | Homopolymer | Pareto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **hEPO** (`579 nt`, `18.9 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.354 / 0.372` | `1.000` | `-13.49` | `12.9% / 4` | `9` | no |
| | `CAI-Optimal (Homopolymer <= 4, 5'-Open)` | `0.99×` | `1.00×` | `1.01×` | `0.356 / 0.376` | `0.983` | `-6.53` | `14.5% / 4` | `4` | YES |
| | `MFE-Only-Refined` | `1.29×` | `1.28×` | `1.07×` | `0.259 / 0.274` | `0.761` | `-17.29` | `18.8% / 15` | `5` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.39×`** | **`1.38×`** | **`1.10×`** | **`0.251 / 0.265`** | `0.804` | **`-6.53`** | `18.1% / 10` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-HighCAI`** | `1.25×` | `1.25×` | `1.02×` | `0.282 / 0.297` | **`0.898`** | **`-7.93`** | `17.6% / 9` | **`4`** | **YES** |
| **eGFP** (`852 nt`, `13.9 s`) | `ModernaRef-CDS (PERSIST-seq)` | `0.81×` | `0.78×` | `0.86×` | `0.457 / 0.501` | `0.736` | `-6.00` | `24.3% / 55` | `4` | no |
| | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.427 / 0.450` | `1.000` | `-17.39` | `12.4% / 11` | `7` | no |
| | `MFE-Only-Refined` | `1.24×` | `1.24×` | `1.06×` | `0.322 / 0.337` | `0.807` | `-17.97` | `20.3% / 35` | `4` | no |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.30×`** | **`1.28×`** | **`1.07×`** | **`0.322 / 0.341`** | `0.827` | **`-6.80`** | `18.7% / 28` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-HighCAI`** | `1.16×` | `1.16×` | `1.05×` | `0.359 / 0.377` | **`0.915`** | **`-5.52`** | `16.7% / 22` | **`4`** | **YES** |
| **Human Factor IX (`hFIX`)** (`1,383 nt`, `23.6 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.400 / 0.420` | `1.000` | `-11.06` | `13.4% / 16` | `5` | no |
| | `MFE-Only-Refined` | `1.18×` | `1.13×` | `1.02×` | `0.312 / 0.343` | `0.793` | `-9.71` | `21.0% / 55` | `6` | no |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.20×`** | **`1.16×`** | **`1.01×`** | **`0.318 / 0.342`** | `0.814` | **`-5.11`** | `20.4% / 52` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-Balanced`** | `1.08×` | `1.06×` | `1.00×` | `0.359 / 0.384` | **`0.894`** | **`-5.11`** | `17.7% / 33` | **`4`** | **YES** |
| **Firefly Luciferase** (`1,650 nt`, `21.8 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.395 / 0.421` | `1.000` | `-9.14` | `14.1% / 19` | `6` | no |
| | `MFE-Only-Refined` | `1.22×` | `1.19×` | `1.05×` | `0.291 / 0.317` | `0.762` | `-9.32` | `22.4% / 55` | `6` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.18×`** | **`1.17×`** | **`1.05×`** | **`0.312 / 0.334`** | `0.842` | **`-2.53`** | `20.0% / 33` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-Balanced`** | `1.12×` | `1.12×` | **`1.05×`** | `0.331 / 0.352` | **`0.886`** | **`-4.93`** | `18.7% / 31` | **`4`** | **YES** |
| **Human CFTR** (`4,440 nt`, `91.5 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.380 / 0.402` | `1.000` | `-12.47` | `15.3% / 40` | `6` | no |
| | `MFE-Only-Refined` | `1.16×` | `1.12×` | `1.02×` | `0.294 / 0.319` | `0.757` | `-14.45` | `23.7% / 182` | `6` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.12×`** | **`1.11×`** | **`1.02×`** | **`0.310 / 0.331`** | `0.827` | **`-3.23`** | `22.1% / 127` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-Balanced`** | `1.10×` | `1.09×` | **`1.02×`** | `0.325 / 0.348` | **`0.878`** | **`-3.79`** | `20.6% / 104` | **`4`** | **YES** |

![Therapeutic Pareto Frontiers](results/figures/fig3_therapeutic_pareto_frontiers.png)

</details>

---

## Repository Layout & Sister Projects

- **Code & data:** [`rust/`](rust/) (safe Rust folding engine & codon designer), [`src/thermorna/`](src/thermorna/) (data splits, features, neural models, metrics), [`scripts/`](scripts/) (benchmark scripts), [`web/`](web/) (interactive app at **[thermorna.com](https://thermorna.com)**), and [`verify_thermorna.py`](verify_thermorna.py).
- **Preprint (Zenodo Concept DOI):** [DOI: 10.5281/zenodo.24733469](https://doi.org/10.5281/zenodo.24733469)

### Sister Projects
- **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** ([thermoidp.com](https://thermoidp.com) · [DOI: 10.5281/zenodo.24708774](https://doi.org/10.5281/zenodo.24708774)) — Disordered-protein clumping and AlphaFold-gated protein AI fusion.
- **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** ([thermoab.dev](https://thermoab.dev) · [DOI: 10.5281/zenodo.24727880](https://doi.org/10.5281/zenodo.24727880)) — 3D charge balance and physics-guided antibody developability.
- **[OpenADMET-PhysNet](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics)** ([DOI: 10.5281/zenodo.24733473](https://doi.org/10.5281/zenodo.24733473)) — Physics-grounded small-molecule drug safety and metabolism benchmarks.

---

## Citation & License

If you use ThermoRNA in your research, please cite:

> Chimdindu Denalex Orakwue (2026). *Exact Multi-Temperature RNA Partition-Function Biophysics, Loop-Hydrolysis Modeling, and Pareto-Optimal Therapeutic mRNA Codon Design*. Zenodo. https://doi.org/10.5281/zenodo.24733469

```bibtex
@misc{orakwue_2026_24733469,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {Exact Multi-Temperature RNA Partition-Function Biophysics,
                  Loop-Hydrolysis Modeling, and Pareto-Optimal Therapeutic
                  mRNA Codon Design},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733469},
  url          = {https://doi.org/10.5281/zenodo.24733469}
}
```

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT](LICENSE)
