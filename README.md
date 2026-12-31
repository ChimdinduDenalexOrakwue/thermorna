# ThermoRNA

[![Web App](https://img.shields.io/badge/web-thermorna.com-C84B31)](https://thermorna.com)
[![Checkpoints](https://img.shields.io/badge/checkpoints-v0.1.0--checkpoints-047857)](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733469.svg)](https://doi.org/10.5281/zenodo.24733469)
[![PyPI](https://img.shields.io/pypi/v/thermorna?color=2457C5)](https://pypi.org/project/thermorna/)
[![Rust Engine](https://img.shields.io/pypi/v/thermorna-rs?label=thermorna-rs&color=C84B31)](https://pypi.org/project/thermorna-rs/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/thermorna/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/LICENSE)

> **Try it live in your browser (zero install):** **[thermorna.com](https://thermorna.com)**.

## The Problem in Plain English

Every mRNA drug is a thin strand of genetic code floating in water. Unlike double-stranded DNA, each RNA letter carries a reactive chemical group (`2'-OH`). When a stretch of mRNA hangs loose in an open loop, water and magnesium ions (`Mg²⁺`) can snap the strand right there.

Folding the whole strand tightly backfires for three reasons.

1. Tight knots near the `5'-AUG` start signal block cells from reading the mRNA.
2. Careless letter choices add extra `U` and `UpA` pairs that break fast and trigger cell stress.
3. Long streaks of one letter (`> 4` in a row, like `AAAAA`) cause copy slips in the lab.

**ThermoRNA** solves both halves of this puzzle. It maps how linear and ring-shaped RNA strands fold at `24°C`, `37°C`, and `50°C`. It predicts where open loops break, and swaps matching three-letter codons to shield weak spots while keeping the protein `100%` identical.

![ThermoRNA Multi-Temperature Hydrolysis & Non-Pathogen mRNA Codon Design](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/thermorna/main/docs/figures/thermorna_hero.svg)

---

## Why Standard Tools Fall Short

An mRNA strand does not sit in one frozen shape. As heat rises from room heat (`24°C`) to body heat (`37°C`) to heat stress (`50°C`), weak pairs unzip and open new loops. Older tools like `ViennaRNA` and `DegScore 2.1` look at one `37°C` snapshot, so they miss how loops open under heat.

Sequence-only deep learning hits a different wall. Public RNA break datasets have short strands (`107` bases), while human mRNAs run `579` to `4,440+` bases long. Pure sequence nets memorize short patterns and lose accuracy on new RNA families (`0.3389` error at `1.05M` params; `0.3377` at `1.42M` params).

---

## How ThermoRNA Works

ThermoRNA pairs a fast Rust physics core with machine learning and a safe codon designer.

1. **Pure-Rust Folding Engine (`thermorna_rs`, zero `unsafe` code):** Most tools guess shapes by random sampling. Our engine finds exact base-pair chances and **7 fold shapes** (deep stem, stem edge, hairpin, bulge, internal loop, junction, and open end) at `24°C`, `37°C`, and `50°C`. Those 7 chances sum to `1.0` within `1.42 × 10⁻¹⁴`, matching `ViennaRNA 2.8.0` (`r = 0.9998` at `37°C`; worst-case diffs `0.70` MFE / `0.48` `dG_ens` kcal/mol). Single-thread Rust runs `24–29%` faster than cold-start ViennaRNA Python-wrapper wall time. That baseline includes SWIG `fc.bpp()` tuple-to-NumPy overhead, not pure C speed. Version `0.2.0` also adds `chemistry="m1psi"` (Kierzek et al. 2026 stacks) and `design_dfa_cfg_dp_py`. Banded folding handles `4,440`-base Human CFTR in `2.64 s`.
2. **Physics-Guided Models (`v3` & `v4` Ribonanza + Co-Tx):** We feed exact 7-state loop chances and base-pair graphs into linear `Ridge`, `HistGBDT`, and graph neural nets. In **v4** ([`v4_ribonanza_cotx/README.md`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/v4_ribonanza_cotx/README.md)), we pretrain a 3.85M graph model on `60,000` overlap-purged **Ribonanza** RNAs and add `5'→3'` co-transcriptional folding features.
3. **Non-Pathogen Codon Designer (`ThermoRNA-Pareto`):** Searches matching codons that build the exact same protein. It builds strong `G–C` paired stems along the body and keeps the `5'-AUG` start gate open (backed by lab ribosome data, `n = 209`, `ρ = +0.1592`). It also cuts `UpA` pairs and caps repeat letters at `≤ 4` in a row.

---

## Key Results

### 1. Real Lab Benchmarks (Strict Held-Out Splits, Zero Synthetic Data)

We train on `1,112` short RNAs (`89` clusters), tune on `239`, and test on `238` unseen RNAs (`0` shared 18-base stretches). We then test untouched (zero-shot) on `130`-nt RNAs (`n = 1,172`), full-length `PERSIST-seq` mRNAs (`n = 193`), `Stanford Ribonanza` (`n = 1,000`), and `EternaBench-CM` (`n = 1,465`).

| Model | Params | 107-nt Error ↓ (MCRMSE) | 130-nt Error ↓ (MCRMSE) | PERSIST-seq `r` / `ρ` ↑ (`n=193`) | Ribonanza `2A3` / `DMS` `ρ` ↑ | EternaBench-CM `ρ` ↑ (`n=1,465`) |
|---|---:|---:|---:|---:|---:|---:|
| `ViennaRNA` (Published) | — | 0.4310 | 0.4951 | 0.6599 / 0.5753 | 0.4099 / 0.5905 | — |
| `DegScore 2.1` (Published) | — | 0.4110 | 0.4863 | 0.7198 / 0.5620 | — | — |
| `Nullrecurrent` (Kaggle #1) | — | — | — | 0.7596 / 0.5289 | — | — |
| `Seq-Only Neural` | 1.42M | 0.3377 | 0.4680 | — | — | — |
| **`ThermoRNA-Physics (Ridge)`** | 1.5k | 0.3099 | 0.4298 | 0.7739 / 0.6046 | 0.4085 / 0.4505 | — |
| **`ThermoRNA-Physics (HistGBDT)`** | trees | 0.2671 | 0.3939 | **0.7839 / 0.6180** *(v3 W400)* | — | — |
| `ThermoRNA-Hybrid (v3 Multi-Temp)` | 1.39M | 0.2415 | 0.3677 | 0.7652 / 0.5978 *(50°C)* | 0.4376 / 0.4797 | 0.6747 |
| **`ThermoRNA-v4 (Ribonanza + Co-Tx, 3-Seed)`** | 3.85M | **0.2322** | **0.3568** | 0.7733 / 0.5566 *(s43: 0.7858)* | **0.6907 / 0.7370** | **0.7100** |

*Key takeaways:*
- **46% lower error than ViennaRNA (`v4` `0.2322` vs. `0.4310`):** In `v3`, adding `37°C` 7-state loop physics cuts error by `~28%` vs. size-matched sequence AI (`p = 4.0 × 10⁻⁴`). In `v4`, pretraining on `60,000` overlap-purged Ribonanza RNAs plus 3-seed blending lowers 107-nt error to **`0.2322`** and 130-nt error to **`0.3568`**.
- **Zero-shot jump on `EternaBench-CM` and `Ribonanza-1000`:** On strictly held-out `EternaBench-CM` (`n = 1,465`, `1M7 SHAPE`), `v4` jumps from `0.6747` to **`0.7100`** (`p = 2.0 × 10⁻⁴`). On held-out `Ribonanza-1000`, `2A3 / DMS` jumps to **`0.6907 / 0.7370`**.
- **Full-length lab mRNAs (`PERSIST-seq`, `n = 193`):** Trained only on short RNAs, `v3 HistGBDT (W400)` hits **`r = 0.7839`** (`89.7%` of the `0.8738` wet-lab ceiling). `ThermoRNA-Physics Ridge` hits `r = 0.7739, ρ = 0.6046`. Zero-parameter `5'→3'` co-transcriptional physics lifts raw `eq37` from `r = 0.6676` to **`0.6853`** (`ρ: 0.4911 → 0.5217`).
- **PERSIST-seq head selection:** No single neural head leads both cohorts without head selection. On all `193` mRNAs, `Hybrid 50°C` hits `r = 0.7652 / ρ = 0.5978`, while `Hybrid pH 10` trails `Nullrecurrent` (`r = 0.7576`). On constant-length `NLuc Eterna` (`n = 69`), `Hybrid pH 10` leads (`r = 0.6508 / ρ = 0.6144`), while `Hybrid 50°C` scores `r = 0.6016 / ρ = 0.6083`.

### 2. Modeled Codon Designs Across 5 Non-Pathogen Proteins (`51/51` Verified)

> **Important:** Every stability gain below is a **computer model estimate** compared with `CAI-Optimal` mRNA, **not proven freezer-free shelf life**. Wet-lab synthesis and storage tests are still needed. All 5 targets are benign human or reporter proteins (zero pathogens).

| Non-Pathogen Protein (Length, Rust Time) | Best Pareto Design | Modeled `50°C` Gain vs. CAI | External `ViennaRNA 2.8.0 → DegScore 2.1` | Human `CAI` | `5'-AUG ΔG` (kcal/mol) | `U% / UpA` |
|---|---|---:|---:|---:|---:|---:|
| **Human EPO (`hEPO`)** (`579 nt`, `18.9 s`) | `ThermoRNA-Pareto-ColdChain` | **1.38×** *(37°C: 1.39×)* | **1.10×** | 0.804 | **−6.53** *(vs −13.49 CAI)* | 18.1% / 10 |
| **Enhanced GFP (`eGFP`)** (`852 nt`, `13.9 s`) | `ThermoRNA-Pareto-UltraStable` | **1.28×** *(**1.64×** vs ModernaRef)* | **1.07×** *(1.24× vs ref)* | 0.827 | **−6.80** *(vs −17.97 MFE)* | 18.7% / 28 |
| **Human Factor IX (`hFIX`)** (`1,383 nt`, `23.6 s`) | `ThermoRNA-Pareto-UltraStable` | **1.16×** *(37°C: 1.20×)* | **1.01×** | 0.814 | **−5.11** *(vs −11.06 CAI)* | 20.4% / 52 |
| **Firefly Luciferase** (`1,650 nt`, `21.8 s`) | `ThermoRNA-Pareto-ColdChain` | **1.17×** *(37°C: 1.18×)* | **1.05×** | 0.842 | **−2.53** *(vs −9.14 CAI)* | 20.0% / 33 |
| **Human CFTR (`P13569`)** (`4,440 nt`, `91.5 s`) | `ThermoRNA-Pareto-ColdChain` | **1.11×** *(37°C: 1.12×)* | **1.02×** | 0.827 | **−3.23** *(vs −12.47 CAI)* | 22.1% / 127 |

Every Pareto design keeps **100% identical amino acids** and obeys `Homopolymer ≤ 4 nt`.

---

## Honest Limits (What ThermoRNA Does Not Prove)

- **Computer estimates, not lab shelf-life proof:** All `51` codon designs use Turner-2004 physics, cross-checked by `ViennaRNA 2.8.0` and `DegScore 2.1`. Real lab synthesis, heat storage, and cell tests are still needed.
- **Unmodified RNA benchmark tables:** The benchmark and codon tables above model standard `A/C/G/U` RNA, not lipid shells. Version `0.2.0` adds an experimental `chemistry="m1psi"` folding mode (Kierzek et al. 2026 stacks), which still needs lab decay tests.
- **PERSIST-seq head selection:** `Hybrid 50°C` leads whole-amplicon transfer (`n = 193`), while `Hybrid pH 10` leads constant-length `NLuc Eterna` (`n = 69`). Neither neural head leads both cohorts without selecting the head.
- **Passive hydrolysis vs. in-cell decay:** On `PERSIST-seq` in-cell mRNA decay (`n = 203`), models score only `r ≈ 0.206` because live cells clear mRNA via enzymes and translation, not just water hydrolysis.
- **Banded span on very long strands:** Fast banded folding (`W = 150` on CFTR, `W = 200` on PERSIST-seq) skips rare pairs farther apart than `W` bases.
- **Upstream data audit:** Raw Round-1 rows in `RYOS_FULL_23Jul2021.json.zip` copy Mg-free columns into Mg columns (`corr = 1.0`). ThermoRNA loads the clean 5-assay `Kaggle_RYOS_trainset.csv` with a runtime guard.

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

All **9 PyTorch `.pt` checkpoints**, `thermorna_physics_ridge.npz`, `ood_predictions.npz`, and `SHA256SUMS.txt` live at **[GitHub Release `v0.1.0-checkpoints`](https://github.com/ChimdinduDenalexOrakwue/thermorna/releases/tag/v0.1.0-checkpoints)**.

```bash
# 1. Pure-Rust zero-unsafe clippy + unit tests
cd rust && RAYON_NUM_THREADS=4 cargo clippy --no-default-features -- -D warnings && cargo test --release --no-default-features && cd ..

# 2. Python + Rust unit tests (canonical + m1Psi; runs without external raw datasets)
RAYON_NUM_THREADS=4 uv run pytest -v tests/test_thermorna.py tests/test_m1psi.py

# 3. Full verifier (SHA-256 checks, live PyTorch re-inference, 5,000-bootstrap CIs)
python verify_thermorna.py
```

---

## Technical Details & Full Tables

<details>
<summary><strong>1. Rust Turner-2004 Parity vs. ViennaRNA 2.8.0 &amp; Full-Length Speed</strong></summary>

Checked across `100` real `OpenVaccine` `107`-nt RNAs (`dangles=2`, [`results/vienna_parity_benchmark.json`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/results/vienna_parity_benchmark.json)). Timing compares single-thread Rust against **cold-start ViennaRNA 2.8.0 Python-wrapper wall time** (which includes SWIG `fc.bpp()` `108×108` tuple-to-NumPy conversion inside the loop, not pure C speed):

| Temperature | `eval_structure` MAE (kcal/mol) | `dG_ens` MAE (kcal/mol) | `p_unpaired` MAE | `p_unpaired` Pearson $r$ | `BPP` Matrix Pearson $r$ | Max 7-State Sum Error | ViennaRNA Py-Wrap 1T (100 seqs) | **ThermoRNA Rust 1T** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `24°C` | `0.11841` | `0.00963` | `0.000680` | `0.999733` | `0.999670` | `1.38e-14` | `1.6992 s` | **`1.2999 s`** |
| `37°C` | `0.00300` | `0.00726` | `0.000752` | `0.999799` | `0.999729` | `1.38e-14` | `1.6531 s` | **`1.1660 s`** |
| `50°C` | `0.10210` | `0.00527` | `0.000849` | `0.999853` | `0.999739` | `1.42e-14` | `1.5962 s` | **`1.1799 s`** |

- **Worst-case parity diffs:** Across all `100` RNAs, worst-case maximum diffs vs. `ViennaRNA 2.8.0` are **`0.70 kcal/mol`** for MFE and **`0.48 kcal/mol`** for ensemble `dG_ens`.
- **7-state probability sum error:** `≤ 1.42 × 10⁻¹⁴` across all `10,700` positions.
- **4-thread batch speed (`24°C + 37°C + 50°C`):** `0.8871 s` for `100 × 107`-nt RNAs (`338.2` exact partition functions per second).
- **Full-length banded speed (zero float64 overflow):** `1,098`-nt mRNA (`W = 200`) runs in `813.15 ms`; `4,440`-nt Human CFTR (`W = 150`) runs in `2.64 s`.

![ThermoRNA Rust Parity and Speed](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/thermorna/main/results/figures/fig4_turner2004_parity_and_melting.png)

</details>

<details>
<summary><strong>2. Strict Zero-Leakage Splits &amp; Size-Matched Ablation Table</strong></summary>

All 13 raw source files are SHA-256 hashed in [`data/splits/dataset_manifest.json`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/data/splits/dataset_manifest.json). On `OpenVaccine-107`, any two strands with `>= 0.50` identity, `>= 0.25` 6-mer overlap, or any shared 18-base stretch stay in the same cluster (`train = 1,112`, `val = 239`, `test = 238`). All `p`-values use two-sided paired 5,000-bootstrap tests ([`results/ood_benchmarks.json`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/results/ood_benchmarks.json), [`results/capacity_matched_ablation.json`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/results/capacity_matched_ablation.json)):

| Model | Params | 107-Cluster MCRMSE (95% CI) | 107 $r$ | 107 $\rho$ | 130-LenOOD MCRMSE (95% CI) | Zero-20mer (`n=1,126`) | 130 $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ViennaRNA-AUP` | — | `0.4310 [0.4199, 0.4429]` | `0.4585` | `0.5849` | `0.4951 [0.4857, 0.5051]` | `0.4930` | `0.5120` |
| `DegScore-2.1 (Published)` | — | `0.4110 [0.4002, 0.4222]` | `0.5301` | `0.5734` | `0.4863 [0.4771, 0.4959]` | `0.4848` | `0.5092` |
| `DegScore-Refit (MFE Ridge)` | `1.3k` | `0.3352 [0.3256, 0.3456]` | `0.7184` | `0.6510` | `0.4568 [0.4478, 0.4660]` | `0.4558` | `0.5935` |
| **`ThermoRNA-Physics (Ridge)`** | `1.5k` | **`0.3099 [0.2999, 0.3210]`** | `0.7659` | `0.7337` | **`0.4298 [0.4209, 0.4389]`** | `0.4289` | `0.6578` |
| **`ThermoRNA-Physics (HistGBDT)`** | trees | **`0.2671 [0.2569, 0.2784]`** | `0.8341` | `0.8208` | **`0.3939 [0.3849, 0.4032]`** | `0.3936` | `0.7292` |
| `Seq-Only Neural (1.42M)` | `1.42M` | `0.3377 [0.3257, 0.3497]` | `0.7139` | `0.6098` | `0.4680 [0.4585, 0.4778]` | `0.4679` | `0.5575` |
| `ThermoRNA-Hybrid (37°C-Only)` | `1.39M` | `0.2414 [0.2314, 0.2527]` | `0.8662` | `0.8493` | `0.3683 [0.3600, 0.3769]` | `0.3688` | `0.7682` |
| **`ThermoRNA-Hybrid (Multi-Temp)`** | `1.39M` | **`0.2415 [0.2316, 0.2526]`** | **`0.8662`** | **`0.8501`** | **`0.3677 [0.3593, 0.3762]`** | **`0.3681`** | **`0.7691`** |
| **`ThermoRNA-v4 (Ribonanza + Co-Tx, 3-Seed)`** | `3.85M` | **`0.2322`** | — | — | **`0.3568`** | — | — |

![OOD MCRMSE Comparison](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/thermorna/main/results/figures/fig1_ood_mcrmse_comparison.png)

</details>

<details>
<summary><strong>3. Full Non-Pathogen Codon Design Table (5 Proteins, 51 Designs)</strong></summary>

All stability ratios below are **modeled estimates** (`100%` identical amino acids), checked by `ViennaRNA 2.8.0` and `DegScore 2.1` ([`results/pareto_therapeutic_designs.json`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/results/pareto_therapeutic_designs.json)):

| Protein (Length, Rust Time) | Design Strategy | Modeled `t1/2 (37°C)` | Modeled `t1/2 (50°C)` | External `Vienna → DegScore` | Human `CAI` | `5'-AUG dG` | `U% / UpA` | Homopolymer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **hEPO** (`579 nt`, `18.9 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `1.000` | `-13.49` | `12.9% / 4` | `9` |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.39×`** | **`1.38×`** | **`1.10×`** | `0.804` | **`-6.53`** | `18.1% / 10` | **`4`** |
| **eGFP** (`852 nt`, `13.9 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `1.000` | `-17.39` | `12.4% / 11` | `7` |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.30×`** | **`1.28×`** | **`1.07×`** | `0.827` | **`-6.80`** | `18.7% / 28` | **`4`** |
| **Human Factor IX** (`1,383 nt`, `23.6 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `1.000` | `-11.06` | `13.4% / 16` | `5` |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.20×`** | **`1.16×`** | **`1.01×`** | `0.814` | **`-5.11`** | `20.4% / 52` | **`4`** |
| **Firefly Luciferase** (`1,650 nt`, `21.8 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `1.000` | `-9.14` | `14.1% / 19` | `6` |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.18×`** | **`1.17×`** | **`1.05×`** | `0.842` | **`-2.53`** | `20.0% / 33` | **`4`** |
| **Human CFTR** (`4,440 nt`, `91.5 s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `1.000` | `-12.47` | `15.3% / 40` | `6` |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.12×`** | **`1.11×`** | **`1.02×`** | `0.827` | **`-3.23`** | `22.1% / 127` | **`4`** |

![Therapeutic Pareto Curves](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/thermorna/main/results/figures/fig3_therapeutic_pareto_frontiers.png)

</details>

---

## Repository Layout & Sister Projects

- **Code & data:** [`rust/`](https://github.com/ChimdinduDenalexOrakwue/thermorna/tree/main/rust) (safe Rust folding engine), [`src/thermorna/`](https://github.com/ChimdinduDenalexOrakwue/thermorna/tree/main/src/thermorna) (splits, features, models), [`v4_ribonanza_cotx/`](https://github.com/ChimdinduDenalexOrakwue/thermorna/tree/main/v4_ribonanza_cotx) (v4 Ribonanza + co-transcriptional extension), [`web/`](https://github.com/ChimdinduDenalexOrakwue/thermorna/tree/main/web) (**[thermorna.com](https://thermorna.com)**), and [`verify_thermorna.py`](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/verify_thermorna.py).
- **Preprint (Zenodo Concept DOI):** [DOI: 10.5281/zenodo.24733469](https://doi.org/10.5281/zenodo.24733469).

### Sister Projects
- **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** ([thermoidp.com](https://thermoidp.com) · [DOI: 10.5281/zenodo.24708774](https://doi.org/10.5281/zenodo.24708774)) — Disordered-protein clumping and AlphaFold-gated protein AI fusion.
- **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** ([thermoab.dev](https://thermoab.dev) · [DOI: 10.5281/zenodo.24727880](https://doi.org/10.5281/zenodo.24727880)) — 3D charge balance and physics-guided antibody developability.
- **[OpenADMET-PhysNet](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics)** ([DOI: 10.5281/zenodo.24733473](https://doi.org/10.5281/zenodo.24733473)) — Physics-grounded small-molecule drug safety and metabolism benchmarks.

---

## Citation & License

> Chimdindu Denalex Orakwue (2026). *Exact Multi-Temperature RNA Partition-Function Biophysics, Loop-Hydrolysis Modeling, and Pareto-Optimal Therapeutic mRNA Codon Design*. Zenodo. https://doi.org/10.5281/zenodo.24733469

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/LICENSE).
