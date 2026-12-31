# thermorna-rs

[![PyPI](https://img.shields.io/pypi/v/thermorna-rs?color=C84B31)](https://pypi.org/project/thermorna-rs/)
[![Web App](https://img.shields.io/badge/web-thermorna.com-C84B31)](https://thermorna.com)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733469.svg)](https://doi.org/10.5281/zenodo.24733469)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](https://github.com/ChimdinduDenalexOrakwue/thermorna/blob/main/LICENSE)

`thermorna-rs` is the pure-Rust RNA folding and codon design engine behind **[ThermoRNA](https://github.com/ChimdinduDenalexOrakwue/thermorna)**. All core physics code uses `#![forbid(unsafe_code)]`. Try the browser app at **[thermorna.com](https://thermorna.com)**.

## What It Computes

- **Exact 7-state partition function:** Finds exact base-pair chances and 7 loop states (deep stem, stem edge, hairpin, bulge, internal loop, junction, and open end) at `24°C`, `37°C`, and `50°C`.
- **Two RNA chemistries:** Runs unmodified `A/C/G/U` Turner-2004 rules (`chemistry="canonical"`) and `N¹`-methylpseudouridine nearest-neighbor stacks from Kierzek et al. 2026 (`chemistry="m1psi"`).
- **Banded full-length folding:** Scales in `O(N W²)` time with no float overflow. Full-length `4,440`-nt Human CFTR folds in `2.64 s`.
- **Synonymous codon design:** Exposes `design_dfa_cfg_dp_py`, global stem GC upgrades, and `run_pareto_design_suite_py`. Every Pareto design keeps identical proteins, open `5'-AUG` starts, and `Homopolymer ≤ 4`.

## Install

```bash
# Recommended: install via uv
uv add thermorna-rs

# Or install via pip
pip install thermorna-rs

# Full Python package (includes thermorna-rs)
uv add thermorna
```

## Quickstart

```python
import thermorna_rs

seq = "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA"

# Canonical unmodified RNA at 37°C
res = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, True, "canonical")
print(f"dG_ens={res['ensemble_dg']:.2f} kcal/mol  AUP={res['aup']:.4f}  err={res['max_conservation_error']:.2e}")

# Experimental m1Psi nearest-neighbor mode (Kierzek et al. 2026)
res_m1 = thermorna_rs.fold_partition_py(seq, 37.0, 0, 1e-4, True, "m1psi")
print(f"m1Psi dG_ens={res_m1['ensemble_dg']:.2f} kcal/mol  AUP={res_m1['aup']:.4f}")
```

## Parity & Scope Notes

- **Turner-2004 parity:** On `100` `OpenVaccine` `107`-nt RNAs vs. `ViennaRNA 2.8.0`, mean unpaired Pearson is `r = 0.9998` at `37°C`. All 7 loop chances sum to `1.0` within `1.42 × 10⁻¹⁴`. Worst-case single-RNA diffs are `0.70 kcal/mol` (MFE) and `0.48 kcal/mol` (`dG_ens`).
- **Timing note:** Single-thread Rust runs `24–29%` faster than cold-start `ViennaRNA 2.8.0` Python-wrapper wall time. That baseline includes SWIG `fc.bpp()` tuple-to-NumPy overhead, not pure C speed.
- **Modeled estimates only:** Codon stability ratios and `m1psi` energy shifts are computer estimates. Lab synthesis, heat storage, and cell assays are still needed.

## Links & Citation

- **Web App:** [thermorna.com](https://thermorna.com)
- **GitHub:** [github.com/ChimdinduDenalexOrakwue/thermorna](https://github.com/ChimdinduDenalexOrakwue/thermorna)
- **Preprint (Concept DOI):** [https://doi.org/10.5281/zenodo.24733469](https://doi.org/10.5281/zenodo.24733469)
- **License:** MIT
