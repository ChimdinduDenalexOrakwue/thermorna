# ThermoRNA: First-Principles Multi-Temperature RNA Partition-Function, Loop-Hydrolysis & Therapeutic mRNA Pareto Codon Engine

Interactive web workbench: [thermorna.com](https://thermorna.com)

`ThermoRNA` — sibling RNA engine to [**ThermoIDP**](https://github.com/ChimdinduDenalexOrakwue/thermoidp) ([DOI: 10.5281/zenodo.24708775](https://doi.org/10.5281/zenodo.24708775)) and [**ThermoAb**](https://github.com/ChimdinduDenalexOrakwue/thermoab) — tackles the core stability-vs-translation trade-off of mRNA therapeutics: single-stranded RNA loops undergo spontaneous 2'-OH in-line nucleophilic hydrolysis that limits cold-chain shelf life, while naïve secondary-structure stabilization traps the 5'-AUG initiation region, spikes uridine/`UpA` innate-immunity motifs, or induces homopolymer synthesis defects.

`ThermoRNA` couples:
1. **A zero-`unsafe` pure-Rust exact Turner-2004 multi-temperature McCaskill partition-function engine (`thermorna_rs`)** with exact analytical **7-state Boltzmann loop-context decomposition** ($p_{\text{ext}}, p_{\text{hp}}, p_{\text{bulge}}, p_{\text{int}}, p_{\text{ml}}, p_{\text{paired\_deep}}, p_{\text{paired\_closing}}$) at arbitrary temperatures ($24^\circ\text{C}, 37^\circ\text{C}, 50^\circ\text{C}$) and $O(N W^2)$ banded scaling to $3{,}819\text{+}$ nt full-length mRNAs.
2. **Physics-informed degradation & reactivity predictors** (`ThermoRNA-Mechanistic` fixed *a priori* zero-training rate model, `ThermoRNA-Physics Ridge`, `ThermoRNA-Physics HistGBDT`, and `ThermoRNA-Hybrid` Multi-Temperature Pair-Biased Graph Transformer + Gated Dilated Conv1D) rigorously benchmarked on strict zero-leakage OOD splits and cross-dataset zero-shot wet-lab mRNA half-life and chemical-mapping corpora.
3. **A pure-Rust Multi-Objective Pareto Codon Designer (`ThermoRNA-Pareto`)** combining frame-0 disjoint stem-loop codon-block Turner-2004 DP seeding, explicit 5'-AUG initiation decoupling, and exact multi-temperature partition-function hotspot + BPP-guided compensatory paired-codon (`A-U/G-U -> G-C`) refinement under strict `max_homopolymer <= 4` manufacturability.

---

## 1. Pure-Rust Turner-2004 Thermodynamic Engine Parity & Speed

Validated across `100` real OpenVaccine `107`-nt RNA sequences (`Kaggle_RYOS_trainset.csv`) against `ViennaRNA 2.8.0` (`dangles=2`, `results/vienna_parity_benchmark.json`):

| Temperature | `eval_structure` MAE (kcal/mol) | `dG_ens` MAE (kcal/mol) | `p_unpaired` MAE | `p_unpaired` Pearson $r$ | `BPP` Matrix Pearson $r$ | Max 7-State Conservation Error | ViennaRNA 1T (100 seqs) | **ThermoRNA Rust 1T** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `24°C` | `0.11841` | `0.00963` | `0.000680` | `0.999733` | `0.999670` | `1.38e-14` | `1.4550 s` | **`1.2496 s`** |
| `37°C` | `0.00300` | `0.00726` | `0.000752` | `0.999799` | `0.999729` | `1.38e-14` | `1.6927 s` | **`1.2833 s`** |
| `50°C` | `0.10210` | `0.00527` | `0.000849` | `0.999853` | `0.999739` | `1.42e-14` | `1.6832 s` | **`1.2949 s`** |

*(Note: the `~0.10 kcal/mol` `eval_structure` difference at `24°C`/`50°C` reflects ViennaRNA integer `dcal/mol` rounding in MFE evaluation vs. `thermorna_rs` exact `f64` enthalpy-entropy rescaling; `dG_ens` matches to `<= 0.01 kcal/mol` across all three temperatures.)*

- **Exact 7-state conservation law (independent outside derivation, zero Monte Carlo sampling):**
  $$\max_{k} \left| p_{\text{ext}}(k) + p_{\text{hp}}(k) + p_{\text{bulge}}(k) + p_{\text{int}}(k) + p_{\text{ml}}(k) + p_{\text{paired}}(k) - 1.0 \right| \le 1.42 \times 10^{-14}$$
- **Multi-temperature batch throughput (4 threads, all 3 temperatures `24°C + 37°C + 50°C` simultaneously):** `0.7063 s` for `100` × `107`-nt RNAs (`141.58 seqs/s` = `424.7` exact partition functions/s).
- **Full-length mRNA banded scaling (`results/vienna_parity_benchmark.json`, zero float64 overflow):**
  - `1,098`-nt PERSIST-seq mRNA (`W = 200`): `809.02 ms`, `dG_ens = -356.96 kcal/mol`, `AUP = 0.4008`, `cons_err = 1.052e-13`.
  - Full `3,819`-nt SARS-CoV-2 Spike CDS (`W = 150`): `1897.56 ms`, `dG_ens = -1426.03 kcal/mol`, `AUP = 0.4027`, `cons_err = 1.015e-13`.

![ThermoRNA Rust Parity and Speed](results/figures/fig4_turner2004_parity_and_melting.png)

---

## 2. Primary Experimental Datasets & Anti-Leakage Audit

Zero synthetic data are used anywhere in training or evaluation. All raw primary datasets are hashed in `data/splits/dataset_manifest.json`:

1. **OpenVaccine Round-1 (`Kaggle_RYOS_trainset.csv`, `n = 1,589`, `SN_filter = 1`, `107` nt, 5 distinct experimental assays):** `reactivity`, `deg_Mg_pH10`, `deg_Mg_50C`, `deg_pH10`, `deg_50C` (`68` scored positions).
   - *Upstream Data Forensics Note:* Direct audit of `RYOS_FULL_23Jul2021.json.zip` revealed an upstream export defect in Round-1 rows where `deg_Mg_pH10`/`deg_Mg_50C` duplicated the Mg-free `deg_pH10`/`deg_50C` columns (`corr = 1.000000`, `max_diff = 0.0`). `load_openvaccine_107()` therefore loads the official `Kaggle_RYOS_trainset.csv` (all 5 assays genuinely distinct, cross-assay `corr <= 0.84`) with a runtime anti-duplication guard.
   - **Strict Sequence-Cluster OOD Split (`data/splits/openvaccine_107_cluster_splits.csv`):** Connected components on variable interiors `seq[5:77]` (excluding constant 5'/3' primers) merging any pair with positional identity `>= 0.50`, 6-mer Jaccard `>= 0.25`, or any shared 18-mer (`268` clusters; `train = 1,112`, `val = 239`, `test = 238`). Verified cross-split leakage:
     - `train` vs `test`: max positional identity = **`0.4861`**, max 6-mer Jaccard = **`0.1927`**, shared 18-mers = **`0`**.
     - `train` vs `val`: max positional identity = **`0.4861`**, max 6-mer Jaccard = **`0.2020`**, shared 18-mers = **`0`**.
2. **OpenVaccine Round-2 Length+Round OOD (`RYOS_FULL_23Jul2021.json.zip`, `test_filter = 1`, `n = 1,172`, `130` nt, `91` scored positions):** Official Kaggle private test ground truth (`reactivity`, `deg_Mg_pH10`, `deg_Mg_50C`), including a strict zero-20mer-overlap subset (`n = 1,126`).
3. **PERSIST-seq Full-Length Therapeutic mRNAs (`collated_predictions_all_models_233x.csv`, `n = 193` RT-PCR wet-lab `k_deg_per_hour` & `k_deg_normalize`; `persist_constructs.tsv`, `n = 233` polysome `ribosome_load`, lengths `504–1,588` nt; Leppek et al., *Nature Communications* 2022).**
4. **Stanford Ribonanza Chemical Mapping (`ribonanza_2a3_dms_1000seqs.csv`, `1,000` paired real RFAM/OpenKnot/RNAmake RNAs = `2,000` `2A3_MaP` + `DMS_MaP` profiles, lengths `115–206` nt).**

---

## 3. Strict Zero-Leakage OOD Benchmarks (5,000-Bootstrap 95% CIs)

All models are trained strictly on `train` (`n = 1,112`) with hyperparameter selection / early stopping strictly on `val` (`n = 239`), evaluated zero-leak on held-out `OpenVaccine-107 Cluster-OOD` (`n = 238`, 5 distinct assays) and `OpenVaccine-130 Length+Round OOD` (`n = 1,172`, 91 nt, 3 primary assays; `results/ood_benchmarks.json`):

| Model | 107-Cluster MCRMSE (95% CI) | 107 Pearson $r$ | 107 Spearman $\rho$ | 130-LenOOD MCRMSE (95% CI) | 130 Zero-20mer (`n=1,126`) | 130 Pearson $r$ | Paired $\Delta$ vs Hybrid (`p`, 107 / 130) |
|---|---:|---:|---:|---:|---:|---:|---|
| `ViennaRNA-AUP` | `0.4310 [0.4199, 0.4429]` | `0.4585` | `0.5849` | `0.4951 [0.4857, 0.5051]` | `0.4930` | `0.5120` | `-0.1896 / -0.1274` (`2e-4 / 2e-4`) |
| `DegScore-2.1 (Published)` | `0.4110 [0.4002, 0.4222]` | `0.5301` | `0.5734` | `0.4863 [0.4771, 0.4959]` | `0.4848` | `0.5092` | `-0.1695 / -0.1186` (`2e-4 / 2e-4`) |
| `Seq-Only Neural (Conv+Trans)` | `0.3389 [0.3266, 0.3510]` | `0.7133` | `0.6110` | `0.4668 [0.4573, 0.4766]` | `0.4670` | `0.5627` | `-0.0974 / -0.0991` (`2e-4 / 2e-4`) |
| `DegScore-Refit (MFE Ridge)` | `0.3352 [0.3256, 0.3456]` | `0.7184` | `0.6510` | `0.4568 [0.4478, 0.4660]` | `0.4558` | `0.5935` | `-0.0937 / -0.0891` (`2e-4 / 2e-4`) |
| **`ThermoRNA-Physics (Ridge)`** | **`0.3099 [0.2999, 0.3210]`** | `0.7659` | `0.7337` | **`0.4298 [0.4209, 0.4389]`** | `0.4289` | `0.6578` | `-0.0684 / -0.0621` (`2e-4 / 2e-4`) |
| **`ThermoRNA-Physics (HistGBDT)`** | **`0.2671 [0.2569, 0.2784]`** | `0.8341` | `0.8208` | **`0.3939 [0.3849, 0.4032]`** | `0.3936` | `0.7292` | `-0.0256 / -0.0262` (`2e-4 / 2e-4`) |
| `ThermoRNA-Hybrid (37°C-Only Ablation)` | `0.2414 [0.2314, 0.2527]` | `0.8662` | `0.8493` | `0.3683 [0.3600, 0.3769]` | `0.3688` | `0.7682` | `+0.0001 / -0.0006` (`0.53 / 0.071`) |
| **`ThermoRNA-Hybrid (Multi-Temp)`** | **`0.2415 [0.2316, 0.2526]`** | **`0.8662`** | **`0.8501`** | **`0.3677 [0.3593, 0.3762]`** | **`0.3681`** | **`0.7691`** | *Flagship* |

- **Direct Linear-Physics Ablation:** Replacing discrete 37°C MFE loops (`DegScore-Refit`) with our exact Rust multi-temperature 7-state Boltzmann loop decomposition (`ThermoRNA-Physics Ridge`) cuts MCRMSE by **`-0.0253`** (`p = 2.0e-4`) on 107-Cluster OOD and **`-0.0270`** (`p = 2.0e-4`) on 130-LenOOD — beating the matched-capacity `Seq-Only Neural` model on both splits (`0.3099` vs `0.3389` and `0.4298` vs `0.4668`).
- **Physics + Graph-Attention Synergy:** `ThermoRNA-Hybrid (Multi-Temp)` cuts MCRMSE by **`-44.0%`** vs `ViennaRNA-AUP` and **`-28.7%`** vs `Seq-Only Neural` on 107-Cluster OOD, and **`-25.7%`** vs `ViennaRNA-AUP` / **`-21.2%`** vs `Seq-Only Neural` on 130-LenOOD (`deg_Mg_50C` RMSE improves from `0.3411` on `37°C-Only` to **`0.3393`** with explicit `24°C/50°C` melting physics).

![OOD MCRMSE Comparison](results/figures/fig1_ood_mcrmse_comparison.png)

---

## 4. Zero-Shot Cross-Dataset Generalization (`PERSIST-seq` & `Ribonanza`)

Models trained strictly on `107`-nt OpenVaccine (`n = 1,112`) evaluated **zero-shot** with zero fine-tuning (`results/cross_dataset_zero_shot.json`):

### A. PERSIST-seq Full-Length Therapeutic mRNAs (`n = 193` RT-PCR, `504–1,588` nt)

*(Note: All `ThermoRNA` models on PERSIST-seq use fast banded `max_span = 200` Turner-2004 partition functions — which differs from global published ViennaRNA folding on long-range `>200` nt pairings, explaining raw `Rust 37C AUP (W=200)` `0.0946` vs global published `ViennaRNA AUP` `0.2386`, while our trained `ThermoRNA-Physics Ridge` and `ThermoRNA-Hybrid` on banded `W=200` features still outperform all global baselines on whole-amplicon `k_deg/hr` and constant-length `NLuc Eterna` CDS stability.)*

| Model | Whole-Amplicon `k_deg/hr` Spearman (95% CI) | Whole-Amplicon `k_deg/hr` Pearson $r$ (95% CI) | Length-Norm `k_deg` Spearman | NLuc Eterna CDS (`n=69`) Spearman / Pearson |
|---|---:|---:|---:|---:|
| `ViennaRNA` (Published, Global) | `0.5753 [0.4450, 0.6911]` | `0.6599 [0.5224, 0.7716]` | `0.2386` | `0.5237 / 0.5131` |
| `EternaFold` (Published, Global) | `0.5568 [0.4238, 0.6762]` | `0.6778 [0.5481, 0.7859]` | `0.2984` | `0.4853 / 0.4674` |
| `DegScore 2.1` (Published) | `0.5620 [0.4328, 0.6752]` | `0.7198 [0.5997, 0.8168]` | `0.3497` | `0.5971 / 0.6179` |
| `Kazuki2` (Kaggle #2, Published) | `0.5366 [0.4029, 0.6544]` | `0.7367 [0.6218, 0.8298]` | `0.4589` | `0.5661 / 0.6247` |
| `Nullrecurrent` (Kaggle #1, Published) | `0.5289 [0.3933, 0.6494]` | `0.7596 [0.6684, 0.8295]` | `0.3910` | `0.5699 / 0.6024` |
| `ThermoRNA-Rust 37C` (0-Param, `W=200`) | `0.5040 [0.3613, 0.6312]` | `0.6681 [0.5325, 0.7714]` | `0.0946` | `0.4574 / 0.4525` |
| **`ThermoRNA-Mechanistic` (Fixed A Priori, Zero-Training)** | `0.5656 [0.4348, 0.6816]` | `0.7283 [0.6160, 0.8108]` | `0.2316` | `0.5579 / 0.5573` |
| **`ThermoRNA-Physics Ridge` (Zero-Shot)** | **`0.6046 [0.4802, 0.7093]`** | **`0.7739 [0.6932, 0.8375]`** | `0.3747` | `0.4912 / 0.5312` |
| **`ThermoRNA-Hybrid` (`deg_Mg_pH10`, Zero-Shot)** | `0.5256 [0.3870, 0.6438]` | `0.7576 [0.6604, 0.8297]` | `0.4507` | **`0.6144 / 0.6508`** |
| **`ThermoRNA-Hybrid` (`deg_Mg_50C`, Zero-Shot)** | **`0.5978 [0.4709, 0.7071]`** | **`0.7652 [0.6681, 0.8382]`** | `0.4131` | **`0.6083 / 0.6016`** |

*(Note: `ThermoRNA-Mechanistic` uses 29 fixed a priori biophysical literature weights — 7 loop conformational weights, 2 neighbor flexibility weights, 4 base nucleophilicity weights, and 16 dinucleotide step modifiers — with zero training on experimental degradation datasets.)*

- **5'-AUG Initiation Physics Validation (`persist_constructs.tsv`, `n = 209`):** Higher (less negative) 5'-start ensemble free energy $\Delta G_{5'}$ (`[-15, +30]` nt around `AUG`) correlates significantly with higher wet-lab polysome `ribosome_load` (`Spearman = +0.1592 [+0.0244, +0.2939]` across all `n = 209` constructs; `+0.1839` across CDS variants `n = 77`), empirically grounding our 5'-initiation decoupling objective.

### B. Stanford Ribonanza `2A3_MaP` & `DMS_MaP` (`n = 1,000` Paired Unseen RNAs, Zero-Shot)

| Model | `2A3_MaP` Mean Spearman (95% CI) | `2A3_MaP` Median | `DMS_MaP` (A/C) Mean Spearman (95% CI) | `DMS_MaP` Median |
|---|---:|---:|---:|---:|
| `ViennaRNA-37C p_unp` | `0.4099 [0.3999, 0.4197]` | `0.4359` | `0.5905 [0.5792, 0.6020]` | `0.6346` |
| **`ThermoRNA-Rust 37C p_unp` (0-Param)** | `0.4099 [0.4001, 0.4198]` | `0.4370` | **`0.5907 [0.5794, 0.6022]`** | **`0.6362`** |
| `ThermoRNA-Rust 24C p_unp` (0-Param) | `0.3973 [0.3871, 0.4075]` | `0.4276` | `0.5794 [0.5676, 0.5913]` | `0.6251` |
| `ThermoRNA-Physics Ridge` (Zero-Shot) | `0.4085 [0.4005, 0.4167]` | `0.4203` | `0.4505 [0.4394, 0.4621]` | `0.4746` |
| **`ThermoRNA-Hybrid` (Zero-Shot)** | **`0.4376 [0.4292, 0.4458]`** | **`0.4492`** | `0.4797 [0.4682, 0.4913]` | `0.5083` |

*(Biophysical chemistry match: `2A3` probes 2'-OH ribose flexibility like 1M7/in-line hydrolysis where `ThermoRNA-Hybrid` significantly beats `ViennaRNA-37C` by `+0.0277`; `DMS` probes Watson-Crick base-edge N1/N3 accessibility on A/C bases, directly matching `ThermoRNA-Rust 37°C p_unp` at `0.5907`.)*

![Cross-Dataset Zero-Shot Generalization](results/figures/fig2_cross_dataset_zero_shot.png)

---

## 5. Multi-Objective Therapeutic mRNA Pareto Codon Design (`ThermoRNA-Pareto`)

Benchmarked across **5 real clinical & reference proteins** (`51` total designs, `100%` verified lossless amino-acid translation + independent `ViennaRNA 2.8.0` / official `DegScore 2.1` cross-check; `results/pareto_therapeutic_designs.json` & `results/pareto_therapeutic_summary.csv`).

*Baseline Definitions:* `CodonLattice-MFE (l=0)` and `CodonLattice-Balanced (l=2.5)` are our internal frame-0 disjoint stem-loop codon-block Turner-2004 DP proxies (NOT external published LinearDesign); `MFE-Only-Refined` applies the exact same Stage-2 local + BPP co-mutation budget optimizing pure 37°C ensemble $\Delta G$ with no 5'-AUG protection or `HP<=4` guard; `CAI-Optimal (HP<=4, 5'-Open)` repairs all homopolymers `>4` and unfolds the `5'-AUG` window from `CAI-Optimal`. 3-objective Pareto non-dominance (`Par`) is strictly restricted to manufacturable (`max_homopolymer <= 4`) designs.

| Protein (Length, Rust Time) | Design | `t1/2 (37°C)` vs CAI | `t1/2 (50°C)` vs CAI | Indep. `DegScore 2.1` HL | `AUP 37°C / 50°C` | Human `CAI` | `5'-AUG dG` (kcal/mol) | `U% / UpA` | Max HP | Feas. Par |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **hEPO** (`579 nt`, `10.3s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.354 / 0.372` | `1.000` | `-13.49` | `12.9% / 4` | `9` | no |
| | `CAI-Optimal (HP<=4, 5'-Open)` | `0.99×` | `1.00×` | `1.01×` | `0.356 / 0.376` | `0.983` | `-6.53` | `14.5% / 4` | `4` | YES |
| | `CodonLattice-MFE (l=0)` | `1.29×` | `1.29×` | `1.04×` | `0.266 / 0.280` | `0.781` | `-17.29` | `18.1% / 13` | `5` | no |
| | `MFE-Only-Refined` | `1.29×` | `1.28×` | `1.07×` | `0.259 / 0.274` | `0.761` | `-17.29` | `18.8% / 15` | `5` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.39×`** | **`1.38×`** | **`1.10×`** | **`0.251 / 0.265`** | `0.804` | **`-6.53`** | `18.1% / 10` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-HighCAI`** | `1.25×` | `1.25×` | `1.02×` | `0.282 / 0.297` | **`0.898`** | **`-7.93`** | `17.6% / 9` | **`4`** | **YES** |
| **Spike RBD** (`672 nt`, `9.8s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.385 / 0.407` | `1.000` | `-13.60` | `15.2% / 15` | `5` | no |
| | `CAI-Optimal (HP<=4, 5'-Open)` | `0.94×` | `0.95×` | `0.96×` | `0.404 / 0.424` | `0.984` | `-1.38` | `16.1% / 15` | `4` | YES |
| | `MFE-Only-Refined` | `1.20×` | `1.18×` | `1.04×` | `0.287 / 0.307` | `0.751` | `-5.18` | `25.9% / 38` | `5` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | `1.13×` | `1.12×` | `1.01×` | `0.332 / 0.357` | `0.822` | **`-1.38`** | `21.7% / 31` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-Balanced`** | `1.12×` | `1.10×` | `1.02×` | `0.346 / 0.373` | **`0.899`** | **`-2.81`** | `19.4% / 22` | **`4`** | **YES** |
| **eGFP** (`852 nt`, `10.1s`) | `ModernaRef-CDS (PERSIST-seq)` | `0.81×` | `0.78×` | `0.86×` | `0.457 / 0.501` | `0.736` | `-6.00` | `24.3% / 55` | `4` | no |
| | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.427 / 0.450` | `1.000` | `-17.39` | `12.4% / 11` | `7` | no |
| | `CAI-Optimal (HP<=4, 5'-Open)` | `0.98×` | `0.97×` | `0.98×` | `0.431 / 0.459` | `0.988` | `-4.44` | `12.7% / 12` | `4` | YES |
| | `MFE-Only-Refined` | `1.24×` | `1.24×` | `1.06×` | `0.322 / 0.337` | `0.807` | `-17.97` | `20.3% / 35` | `4` | no |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.30×`** | **`1.28×`** | **`1.07×`** | **`0.322 / 0.341`** | `0.827` | **`-6.80`** | `18.7% / 28` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-HighCAI`** | `1.16×` | `1.16×` | `1.05×` | `0.359 / 0.377` | **`0.915`** | **`-5.52`** | `16.7% / 22` | **`4`** | **YES** |
| **Firefly Luciferase** (`1,650 nt`, `18.4s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.395 / 0.421` | `1.000` | `-9.14` | `14.1% / 19` | `6` | no |
| | `CAI-Optimal (HP<=4, 5'-Open)` | `1.00×` | `1.00×` | `1.00×` | `0.393 / 0.418` | `0.996` | `-7.65` | `14.6% / 19` | `4` | YES |
| | `MFE-Only-Refined` | `1.22×` | `1.19×` | `1.05×` | `0.291 / 0.317` | `0.762` | `-9.32` | `22.4% / 55` | `6` | no |
| | **`ThermoRNA-Pareto-ColdChain`** | **`1.18×`** | **`1.17×`** | **`1.05×`** | **`0.312 / 0.334`** | `0.842` | **`-2.53`** | `20.0% / 33` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-Balanced`** | `1.12×` | `1.12×` | **`1.05×`** | `0.331 / 0.352` | **`0.886`** | **`-4.93`** | `18.7% / 31` | **`4`** | **YES** |
| **SARS-CoV-2 Spike** (`3,819 nt`, `34.3s`) | `CAI-Optimal` | `1.00×` | `1.00×` | `1.00×` | `0.403 / 0.433` | `1.000` | `-13.33` | `14.5% / 54` | `8` | no |
| | `CAI-Optimal (HP<=4, 5'-Open)` | `0.99×` | `1.00×` | `1.00×` | `0.404 / 0.431` | `0.995` | `-1.21` | `15.0% / 56` | `4` | YES |
| | `MFE-Only-Refined` | `1.21×` | `1.20×` | `1.04×` | `0.303 / 0.325` | `0.778` | `-5.15` | `23.2% / 171` | `6` | no |
| | **`ThermoRNA-Pareto-UltraStable`** | **`1.22×`** | **`1.20×`** | **`1.05×`** | **`0.303 / 0.328`** | `0.800` | **`-0.98`** | `23.1% / 146` | **`4`** | **YES** |
| | **`ThermoRNA-Pareto-ColdChain`** | `1.18×` | `1.17×` | `1.03×` | `0.317 / 0.341` | **`0.836`** | **`-0.93`** | `22.8% / 142` | **`4`** | **YES** |

![Therapeutic Pareto Frontiers](results/figures/fig3_therapeutic_pareto_frontiers.png)

---

## 6. Installation, Reproducibility & Zero-Trust Verification

### Installation (Rust Extension + Python Package)

```bash
git clone https://github.com/ChimdinduDenalexOrakwue/thermorna.git
cd thermorna

# 1. Build and install the pure-Rust Turner-2004 extension (requires Rust toolchain + uv)
uv venv
uv pip install maturin pytest
uv pip install -e .
uv run maturin develop --release --manifest-path rust/Cargo.toml

# Or install directly via git URLs:
# uv pip install "git+https://github.com/ChimdinduDenalexOrakwue/thermorna#subdirectory=rust"
# uv pip install "git+https://github.com/ChimdinduDenalexOrakwue/thermorna"
```

### Quickstart (Python & Standalone Rust CLI)

```python
import thermorna_rs

res = thermorna_rs.fold_partition_py("GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA", 37.0, 0, 1e-4, True)
print(f"dG_ens={res['ensemble_dg']:.3f} kcal/mol, AUP={res['aup']:.4f}, cons_err={res['max_conservation_error']:.2e}")
```

```bash
# Standalone zero-unsafe Rust CLI
cd rust && cargo run --release --no-default-features --bin thermorna-cli -- GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA 37.0 0
```

### Unit Tests & Full Benchmark Reproduction

Lightweight verified outputs (`results/*.json`, `results/*.csv`, `results/figures/*.png`, `results/checkpoints/thermorna_physics_ridge.npz`) and exact split manifests (`data/splits/`) are included directly in the repository. Large external raw datasets (`data/raw/`), feature caches (`data/cache/`), PyTorch checkpoints (`results/checkpoints/*.pt`), and raw prediction archives (`results/ood_predictions.npz`) are excluded from Git to keep the repo fast and lean (`~2 MB`).

```bash
# 1. Pure-Rust zero-unsafe clippy & unit tests (Turner-2004 parity, 7-state conservation, Pareto designer)
cd rust
RAYON_NUM_THREADS=4 cargo clippy --no-default-features -- -D warnings
RAYON_NUM_THREADS=4 cargo test --release --no-default-features -j 4
cd ..

# 2. Python + Rust unit test suite (runs cleanly without external raw datasets)
OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 uv run pytest -v tests/test_thermorna.py

# 3. (Optional) Full end-to-end verification & retraining from public primary corpora:
#    Download primary datasets matching SHA-256 checksums in data/splits/dataset_manifest.json
#    into data/raw/ (OpenVaccine/Eterna RYOS from DasLab/KaggleOpenVaccine, PERSIST-seq from
#    Leppek et al. Nature Comms 2022, Stanford Ribonanza 2A3/DMS, LinearDesign codon table & FASTAs),
#    install optional extras (`uv pip install -e ".[ml,vienna]"`), and run:
#    OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 uv run python verify_thermorna.py
```

### Project Layout
- `rust/` — Pure-Rust (`0 unsafe`) Turner-2004 partition function, 7-state loop-context engine, multi-temp hydrolysis profiler, Pareto codon designer (`PyO3`/`maturin` wheel + standalone `thermorna-cli`).
- `src/thermorna/` — Dataset loaders & strict cluster-OOD split generator (`data.py`), feature extraction (`features.py`), neural architectures (`models.py`), and sequence-clustered 5,000-bootstrap metrics (`metrics.py`).
- `scripts/` — Reproducible runners for parameter codegen, ViennaRNA parity, OOD benchmarks, PERSIST-seq/Ribonanza zero-shot evaluation, therapeutic Pareto design, and figure generation.
- `data/splits/` — Deterministic zero-leakage cluster split tables and raw dataset SHA-256 provenance manifest (`dataset_manifest.json`).
- `results/` — Verified benchmark JSONs, CSV summary tables, Ridge weights, and publication figures.
- `web/` — Interactive Vite + React + TypeScript web workbench ([thermorna.com](https://thermorna.com)) with client-side Turner-2004 partition-function folding.
- `tests/test_thermorna.py` & `verify_thermorna.py` — Independent unit & end-to-end verification suites.

---

## Sibling Projects & License

- **ThermoIDP** (Intrinsically Disordered Proteins & Amyloid Nucleation): [github.com/ChimdinduDenalexOrakwue/thermoidp](https://github.com/ChimdinduDenalexOrakwue/thermoidp) | [DOI: 10.5281/zenodo.24708775](https://doi.org/10.5281/zenodo.24708775)
- **ThermoAb** (First-Principles 1D/3D Therapeutic Antibody Developability Engine): [github.com/ChimdinduDenalexOrakwue/thermoab](https://github.com/ChimdinduDenalexOrakwue/thermoab)
- **License:** MIT (`LICENSE`).
