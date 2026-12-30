# ThermoRNA v4: Ribonanza Pretraining & 5'→3' Folding Physics

This folder adds two new ideas on top of **ThermoRNA v3** under a strict zero-leak test setup.

1. **Large-Scale Ribonanza Pretraining:** We train a 6-layer, `3.85M`-parameter graph model (`ThermoRNAv4Net`) on `60,000` public **Ribonanza** RNAs (`120,000` paired `2A3_MaP` and `DMS_MaP` profiles across `16` families). Every sequence that overlaps any test set is removed first. We then fine-tune on `OpenVaccine-107` (`1,112` train RNAs) with anchor replay.
2. **5'→3' Folding Physics (`cotx_features.py`):** Real RNAs fold piece by piece as cells write them from the `5'` end to the `3'` end. Our Rust engine (`thermorna_rs`, `37°C`) tracks that growing chain step by step (`ΔL = 30 nt`, `W_cotx = 150 nt`, active window `320 nt`). A zero-parameter helical ratchet (`γ = 3.0`) locks early stems and builds `16` node features, `4` kinetic-trap channels, and a 2D base-pair shift map (`P_cotx − P_eq37`).

![ThermoRNA v4 Summary](results/plots/v4_thermorna_summary.png)

---

## Summary & Honest Verdicts

| Benchmark (Strict Zero-Shot Held-Out) | v3 Baseline | v4 Co-Tx Only | v4 Ribonanza (Eq-Only) | **v4 Full (3-Seed Ens)** | Paired Δ vs. v3 (`p`-value) | Verdict |
|---|---:|---:|---:|---:|---|---|
| **EternaBench-CM** (`1M7 SHAPE`, `n=1,465`, mean `ρ` ↑) | `0.6747` | `0.6515` | `0.6992` | **`0.7100` `[0.6994, 0.7203]`** | **`+0.0352` (`p=2.0e-4`)** | **CLEAR GAIN** (all 17 rounds; pooled `ρ=0.7224`) |
| **OpenVaccine-107 Cluster-OOD** (`n=238`, MCRMSE ↓) | `0.24053` | `0.25243` | `0.24060` | **`0.23223`** | **`−0.00830` (−3.45% err)** | **CLEAR GAIN** (beats all v3 & single seeds) |
| **OpenVaccine-130 Length+Round OOD** (`n=1,172`, MCRMSE ↓) | `0.36807` | `0.37546` | `0.36597` | **`0.35682`** | **`−0.01125` (−3.06% err)** | **CLEAR GAIN** (stronger length transfer) |
| **Ribonanza-1000 Held-Out** (`2A3` / `DMS` `ρ` ↑, `n=1,000`) | `0.4328 / 0.5981` | `0.4263 / 0.5982` | `0.6815 / 0.7260` | **`0.6907 / 0.7370`** | **`+0.2579 / +0.1389`** | **LARGE GAIN** (overlap-purged families) |
| **PERSIST-seq SUP (`n=193`, `504–1,588 nt`, `r` / `ρ` ↑)** | `0.7705` (Hyb) / **`0.7839`** (GBDT) | `0.7498 / 0.5513` | `0.7585 / 0.5272` | `0.7733 / 0.5566` *(s43: `0.7858`)* | vs Hyb: `+0.0028` / vs GBDT: `−0.0106` | **HONEST PLATEAU** (synergy over R2/R3; below v3 GBDT) |
| **PERSIST-seq 0-Param Physics (`eq37` vs `cotx_ratchet`)** | `0.6676 / 0.4911` | — | — | **`0.6853 / 0.5217`** | `+0.0177 r (p=0.096)`, `+0.0306 ρ` | **POSITIVE SIGNAL** (zero fitted params) |
| **PERSIST-seq In-Cell Decay (`n=203`, `r` / `ρ`)** | `0.2476 / 0.3094` (Vienna) | `0.2129 / 0.2591` | `0.2059 / 0.2456` | `0.2064 / 0.2334` | Below Vienna | **HONEST NULL** (water snaps ≠ cell enzymes) |

---

## Key Takeaways

- **Strong gains on short RNA tests:** On strictly held-out `EternaBench-CM` (`n = 1,465`), `v4 Full` lifts mean Spearman rank score from `0.6747` to **`0.7100`** (`p = 2.0e-4`). Pooled Pearson (`r95`) rises from `0.5553` to **`0.6096`**. On `OpenVaccine-107` and `OpenVaccine-130`, error drops by `3.45%` and `3.06%`.
- **Honest split between pretraining and Co-Tx physics:** Short RNAs (`51–131 nt`) already fold near equilibrium. There, single-seed `v4 Full` (`0.6986`) matches single-seed `Eq-Only` (`0.6992`), so the jump to `0.7100` comes from 3-seed blending on top of Ribonanza pretraining. By contrast, on long `PERSIST-seq` mRNAs (`504–1,588 nt`), all three single Co-Tx seeds (`0.7649 / 0.7858 / 0.7603`, mean `0.7703`) beat single-seed `Eq-Only` (`0.7585`).
- **Zero-parameter 5'→3' physics helps on long strands:** With no training at all, the kinetic ratchet beats equilibrium `eq37` on every `PERSIST-seq` score (`r: 0.6853 vs. 0.6676`; `ρ: 0.5217 vs. 0.4911`; `AUP ρ: 0.1713 vs. 0.1143`). The kinetic-trap gap `|p_cotx − p_eq37|` grows with transcript length (`r = +0.2774`).
- **Why long mRNAs still plateau near `r = 0.77–0.78`:** The wet-lab noise ceiling is `r_max = 0.8738`. Our `3`-seed ensemble hits `0.7733` (`88.5%` of ceiling), slightly below archived `v3 Best HistGBDT` (`0.7839`, `p = 0.118`). Training strands (`107–177 nt`) are still `4–10×` shorter than full mRNAs (`504–1,588 nt`), so window stitching adds seed spread (`0.7603–0.7858`). In-cell decay (`n = 203`, `r ≈ 0.206`) is driven by cell enzymes and translation, not passive water hydrolysis.

---

## Strict Zero-Leakage Audit

We downloaded `train_data_QUICK_START.csv` (`550.74 MB`, `167,808` paired `2A3 + DMS` RNAs) from HuggingFace `TerminatorJ/RNA_chemical_ribonanza`. Before pretraining, we ran a hard 3-rule purge against all held-out sets (`PERSIST-seq`, `EternaBench-CM` variable cores, `OpenVaccine-107 val+test`, `OpenVaccine-130`, and `Ribonanza-1000`).

| Purge Rule | Sequences Removed |
|---|---:|
| Exact match (`PERSIST-seq` / `EternaBench-CM`) | `0` / `0` |
| Exact match (`OpenVaccine` / `Ribonanza-1000`) | `1,000` |
| Shared `≥ 20 nt` stretch — `PERSIST-seq` | `1,222` |
| Shared `≥ 20 nt` stretch — `EternaBench-CM` core | `2,127` |
| Shared `≥ 20 nt` stretch — `OpenVaccine` | `2,608` |
| Shared `≥ 20 nt` stretch — `Ribonanza-1000` | `38,861` |
| Identity `≥ 80%` — `PERSIST-seq` / `EternaBench-CM` | `55` / `2` |
| **Total Removed / Clean Pool Left** | **`45,875` / `121,933`** |
| **Surviving Exact or 20-mer Overlaps** | **`0` / `0` / `0`** |

- **Label-shift proof:** Adding `+10.0` to live `PERSIST-seq` and `EternaBench-CM` ground truths produces **`max |Δ pred| = 0.00e+00`** bit-for-bit.
- **Distinct 3-seed check:** Seeds `42`, `43`, and `44` have three unique weight SHA-256 hashes and pairwise L2 gaps of `160.3–160.7`.

---

## Detailed PERSIST-seq Table (`n = 193`, Ceiling `r_max = 0.8738`)

| Model | SUP Pearson `r` (95% CI) | SUP Spearman `ρ` | Length-Norm AUP `ρ` | NLuc Eterna (`n=69`) `r` / `ρ` | Ceiling Share |
|---|---:|---:|---:|---:|---:|
| `ViennaRNA` (Published) | `0.6599 [0.5207, 0.7707]` | `0.5753` | — | — | `75.5%` |
| `Nullrecurrent` (Kaggle #1) | `0.7596 [0.6674, 0.8295]` | `0.5289` | — | — | `86.9%` |
| `eq37_punp` (0-Param Equilibrium) | `0.6676 [0.5307, 0.7719]` | `0.4911` | `0.1143` | `0.4772 / 0.4790` | `76.4%` |
| `cotx_ratchet_punp` (0-Param 5'→3' Co-Tx) | `0.6853 [0.5526, 0.7862]` | `0.5217` | `0.1713` | `0.4912 / 0.5237` | `78.4%` |
| `v3 Archived Hybrid (50°C, Global W0)` | `0.7705 [0.6777, 0.8403]` | `0.5922` | `0.3896` | `0.6305 / 0.6044` | `88.2%` |
| `v3 Archived Best (HistGBDT W400)` | **`0.7839 [0.7000, 0.8471]`** | **`0.6180`** | `0.4357` | `0.6077 / 0.5420` | **`89.7%`** |
| `v4 Co-Tx Physics Only (Neural)` | `0.7498 [0.6522, 0.8239]` | `0.5513` | `0.3459` | `0.6233 / 0.5931` | `85.8%` |
| `v4 Co-Tx HistGBDT (Tabular)` | `0.7821 [0.6939, 0.8485]` | `0.6126` | `0.4128` | `0.5918 / 0.5493` | `89.5%` |
| `v4 Ribonanza Pretrained Eq-Only` | `0.7585 [0.6580, 0.8340]` | `0.5272` | `0.3988` | `0.5977 / 0.5884` | `86.8%` |
| `v4 Full Seed 42 / 43 / 44 (Mg_Mean)` | `0.7649 / 0.7858 / 0.7603` | `0.551 / 0.623 / 0.506` | `0.343 / 0.461 / 0.318` | `0.601 / 0.660 / 0.608` | `87.5–89.9%` |
| **`v4 Full 3-Seed Ens (Mg_Mean)`** | `0.7733 [0.6827, 0.8415]` | `0.5566` | `0.3643` | `0.6303 / 0.5923` | `88.5%` |
| `v4 Full 3-Seed Ens (Mg_pH10)` | `0.7686 [0.6777, 0.8372]` | `0.5339` | `0.3925` | **`0.6550`** `/ 0.5841` | `88.0%` |
| `v4 Full Consensus (0.90 Neural + 0.10 GBDT)` | `0.7742 [0.6841, 0.8421]` | `0.5602` | `0.3617` | `0.6254 / 0.5779` | `88.6%` |

---

## Run & Verify Locally

All large Ribonanza downloads and GPU training ran on a temporary Colab L4 VM. Only compact results (`~1.12 MiB`) live in this folder.

```bash
# 1. Rebuild the 4-panel summary figure from compact results
open_problems/thermorna/.venv/bin/python -B open_problems/thermorna/v4_ribonanza_cotx/scripts/plot_v4_summary.py

# 2. Run zero-trust v4 tests in both standard (-B) and optimized (-OB) modes
open_problems/thermorna/.venv/bin/python -B -m pytest -p no:cacheprovider -v open_problems/thermorna/v4_ribonanza_cotx/tests/test_v4_thermorna_cotx.py
PYTHONOPTIMIZE=1 open_problems/thermorna/.venv/bin/python -OB -m pytest -p no:cacheprovider -v open_problems/thermorna/v4_ribonanza_cotx/tests/test_v4_thermorna_cotx.py

# 3. Verify existing ThermoRNA tests stay green
open_problems/thermorna/.venv/bin/python -B -m pytest -p no:cacheprovider -q open_problems/thermorna/tests/
```
