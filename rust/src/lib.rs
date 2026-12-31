//! ThermoRNA Rust thermodynamic core, multi-objective Pareto mRNA designer,
//! and Python extension bindings.
//!
//! All core modules (`energy`, `mfe`, `partition`, `hydrolysis`, `designer`) enforce
//! `#![forbid(unsafe_code)]`.

#![cfg_attr(not(feature = "python"), forbid(unsafe_code))]
#![allow(clippy::needless_range_loop, clippy::int_plus_one, clippy::too_many_arguments)]

pub mod designer;
pub mod energy;
pub mod hydrolysis;
pub mod mfe;
pub mod partition;
pub mod turner2004_data;

#[cfg(feature = "python")]
mod py_bindings {
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    use crate::designer::{
        compute_cai, design_cai_5p_open_hp4, design_cai_optimal, design_codon_lattice_dp,
        refine_mfe_only_baseline, refine_pareto_candidate, run_pareto_design_suite,
        score_mrna_candidate, translate_cds, CandidateScore,
    };
    use crate::energy::{Chemistry, EnergyParams};
    use crate::hydrolysis::{
        extract_batch_multitemp, mechanistic_hydrolysis_profile, NUM_THERMO_FEATURES,
    };
    use crate::mfe::fold_mfe;
    use crate::partition::fold_partition;

    fn candidate_to_pydict<'py>(py: Python<'py>, c: CandidateScore) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("label", c.label)?;
        d.set_item("sequence", c.sequence)?;
        d.set_item("length", c.length)?;
        d.set_item("cai", c.cai)?;
        d.set_item("mfe_dg_37", c.mfe_dg_37)?;
        d.set_item("ensemble_dg_37", c.ensemble_dg_37)?;
        d.set_item("ensemble_dg_50", c.ensemble_dg_50)?;
        d.set_item("aup_37", c.aup_37)?;
        d.set_item("aup_50", c.aup_50)?;
        d.set_item("hyd_sum_37", c.hyd_sum_37)?;
        d.set_item("hyd_sum_50", c.hyd_sum_50)?;
        d.set_item("hyd_per_nt_37", c.hyd_per_nt_37)?;
        d.set_item("hyd_per_nt_50", c.hyd_per_nt_50)?;
        d.set_item("dg_5p_init", c.dg_5p_init)?;
        d.set_item("aup_5p_init", c.aup_5p_init)?;
        d.set_item("min_local_36nt_dg", c.min_local_36nt_dg)?;
        d.set_item("gc_frac", c.gc_frac)?;
        d.set_item("u_frac", c.u_frac)?;
        d.set_item("upa_count", c.upa_count)?;
        d.set_item("cpa_count", c.cpa_count)?;
        d.set_item("max_homopolymer", c.max_homopolymer)?;
        d.set_item("max_conservation_error", c.max_conservation_error)?;
        Ok(d)
    }

    fn parse_chemistry(chemistry: &str) -> PyResult<Chemistry> {
        Chemistry::from_str_opt(chemistry).map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (seq, structure, temp_c=37.0, chemistry="canonical"))]
    fn eval_structure(seq: &str, structure: &str, temp_c: f64, chemistry: &str) -> PyResult<f64> {
        let chem = parse_chemistry(chemistry)?;
        let params = EnergyParams::at_temperature_with_chemistry(temp_c, chem);
        params
            .eval_structure(seq, structure)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (seq, temp_c=37.0, max_span=0, chemistry="canonical"))]
    fn fold_mfe_py(
        seq: &str,
        temp_c: f64,
        max_span: usize,
        chemistry: &str,
    ) -> PyResult<(String, f64)> {
        let chem = parse_chemistry(chemistry)?;
        let params = EnergyParams::at_temperature_with_chemistry(temp_c, chem);
        let res = fold_mfe(seq, &params, max_span);
        Ok((res.structure, res.mfe_dg))
    }

    #[pyfunction]
    #[pyo3(signature = (seq, temp_c=37.0, max_span=0, bpp_cutoff=1e-4, compute_mfe=true, chemistry="canonical"))]
    fn fold_partition_py<'py>(
        py: Python<'py>,
        seq: &str,
        temp_c: f64,
        max_span: usize,
        bpp_cutoff: f64,
        compute_mfe: bool,
        chemistry: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let chem = parse_chemistry(chemistry)?;
        let params = EnergyParams::at_temperature_with_chemistry(temp_c, chem);
        let res = fold_partition(seq, &params, max_span, bpp_cutoff, compute_mfe);
        let hyd = mechanistic_hydrolysis_profile(seq, &res);
        let d = PyDict::new(py);
        d.set_item("chemistry", chem.as_str())?;
        d.set_item("length", res.length)?;
        d.set_item("temp_c", res.temp_c)?;
        d.set_item("max_span", res.max_span)?;
        d.set_item("ensemble_dg", res.ensemble_dg)?;
        d.set_item("mfe_dg", res.mfe_dg)?;
        d.set_item("mfe_structure", res.mfe_structure)?;
        d.set_item("aup", res.aup)?;
        d.set_item("ensemble_diversity", res.ensemble_diversity)?;
        d.set_item("max_conservation_error", res.max_conservation_error)?;
        d.set_item("p_unpaired", res.p_unpaired)?;
        d.set_item("p_paired", res.p_paired)?;
        d.set_item("p_ext", res.p_ext)?;
        d.set_item("p_hp", res.p_hp)?;
        d.set_item("p_bulge", res.p_bulge)?;
        d.set_item("p_int", res.p_int)?;
        d.set_item("p_ml", res.p_ml)?;
        d.set_item("p_paired_deep", res.p_paired_deep)?;
        d.set_item("p_paired_closing", res.p_paired_closing)?;
        d.set_item("entropy", res.entropy)?;
        d.set_item("expected_span", res.expected_span)?;
        d.set_item("p_pair_5p", res.p_pair_5p)?;
        d.set_item("p_pair_3p", res.p_pair_3p)?;
        d.set_item("bpp_sparse", res.bpp_sparse)?;
        d.set_item("hydrolysis_profile", hyd)?;
        Ok(d)
    }

    #[pyfunction]
    #[pyo3(signature = (seqs, max_span=0, bpp_cutoff=1e-3, num_threads=4))]
    fn extract_batch_multitemp_py<'py>(
        py: Python<'py>,
        seqs: Vec<String>,
        max_span: usize,
        bpp_cutoff: f64,
        num_threads: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let profiles = py.allow_threads(|| {
            extract_batch_multitemp(&seqs, max_span, bpp_cutoff, num_threads)
        });
        let mut out = Vec::with_capacity(profiles.len());
        for (seq, prof) in seqs.iter().zip(profiles.into_iter()) {
            let hyd24 = mechanistic_hydrolysis_profile(seq, &prof.t24);
            let hyd37 = mechanistic_hydrolysis_profile(seq, &prof.t37);
            let hyd50 = mechanistic_hydrolysis_profile(seq, &prof.t50);
            let d = PyDict::new(py);
            d.set_item("length", prof.length)?;
            d.set_item("num_features", NUM_THERMO_FEATURES)?;
            d.set_item("features", prof.features)?;
            d.set_item("ensemble_dg_24", prof.t24.ensemble_dg)?;
            d.set_item("ensemble_dg_37", prof.t37.ensemble_dg)?;
            d.set_item("ensemble_dg_50", prof.t50.ensemble_dg)?;
            d.set_item("aup_24", prof.t24.aup)?;
            d.set_item("aup_37", prof.t37.aup)?;
            d.set_item("aup_50", prof.t50.aup)?;
            d.set_item("max_conservation_error_37", prof.t37.max_conservation_error)?;
            d.set_item("bpp_24", prof.t24.bpp_sparse)?;
            d.set_item("bpp_37", prof.t37.bpp_sparse)?;
            d.set_item("bpp_50", prof.t50.bpp_sparse)?;
            d.set_item("hyd_24", hyd24)?;
            d.set_item("hyd_37", hyd37)?;
            d.set_item("hyd_50", hyd50)?;
            out.push(d);
        }
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (protein, max_span=150, n_refine_rounds=3))]
    fn run_pareto_design_suite_py<'py>(
        py: Python<'py>,
        protein: &str,
        max_span: usize,
        n_refine_rounds: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let suite = py.allow_threads(|| run_pareto_design_suite(protein, max_span, n_refine_rounds));
        let mut out = Vec::with_capacity(suite.len());
        for c in suite {
            out.push(candidate_to_pydict(py, c)?);
        }
        Ok(out)
    }

    #[pyfunction]
    #[pyo3(signature = (label, cds, protein, max_span=150, chemistry="canonical"))]
    fn score_mrna_candidate_py<'py>(
        py: Python<'py>,
        label: &str,
        cds: &str,
        protein: &str,
        max_span: usize,
        chemistry: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let chem = parse_chemistry(chemistry)?;
        let c = py.allow_threads(|| {
            let p37 = EnergyParams::at_temperature_with_chemistry(37.0, chem);
            let p50 = EnergyParams::at_temperature_with_chemistry(50.0, chem);
            score_mrna_candidate(label, cds, protein, &p37, &p50, max_span)
        });
        candidate_to_pydict(py, c)
    }

    #[pyfunction]
    fn translate_cds_py(seq: &str) -> String {
        translate_cds(seq)
    }

    #[pyfunction]
    fn compute_cai_py(cds: &str, protein: &str) -> f64 {
        compute_cai(cds, protein)
    }

    #[pyfunction]
    fn design_cai_optimal_py(protein: &str) -> String {
        design_cai_optimal(protein)
    }

    #[pyfunction]
    fn design_cai_5p_open_hp4_py(protein: &str) -> String {
        let p37 = EnergyParams::at_temperature(37.0);
        design_cai_5p_open_hp4(protein, &p37)
    }

    #[pyfunction]
    #[pyo3(signature = (init_cds, protein, n_rounds=3, max_span=150))]
    fn refine_mfe_only_baseline_py(
        init_cds: &str,
        protein: &str,
        n_rounds: usize,
        max_span: usize,
    ) -> String {
        let p37 = EnergyParams::at_temperature(37.0);
        refine_mfe_only_baseline(init_cds, protein, &p37, n_rounds, max_span)
    }

    #[pyfunction]
    #[pyo3(signature = (protein, lambda_cai=2.0, protect_5p=true, u_penalty_dcal=50.0, max_span_codons=32))]
    fn design_codon_lattice_dp_py(
        protein: &str,
        lambda_cai: f64,
        protect_5p: bool,
        u_penalty_dcal: f64,
        max_span_codons: usize,
    ) -> String {
        let p37 = EnergyParams::at_temperature(37.0);
        design_codon_lattice_dp(protein, &p37, lambda_cai, protect_5p, u_penalty_dcal, max_span_codons)
    }

    #[pyfunction]
    #[pyo3(signature = (protein, lambda_cai=0.0, protect_5p=true, base_hyd_dcal=320.0, unp_extra_dcal=140.0, beam_size=180, temp_c=45.0))]
    fn design_dfa_cfg_dp_py(
        py: Python<'_>,
        protein: &str,
        lambda_cai: f64,
        protect_5p: bool,
        base_hyd_dcal: f64,
        unp_extra_dcal: f64,
        beam_size: usize,
        temp_c: f64,
    ) -> String {
        py.allow_threads(|| {
            let params = EnergyParams::at_temperature(temp_c);
            crate::designer::dfa_cfg::design_dfa_cfg_dp(
                protein,
                &params,
                lambda_cai,
                protect_5p,
                base_hyd_dcal,
                unp_extra_dcal,
                beam_size,
            )
        })
    }

    #[pyfunction]
    #[pyo3(signature = (init_cds, protein, w_hyd37=1.2, w_hyd50=1.5, w_cai=0.5, w_u=0.5, n_rounds=3, max_span=150))]
    fn refine_pareto_candidate_py(
        init_cds: &str,
        protein: &str,
        w_hyd37: f64,
        w_hyd50: f64,
        w_cai: f64,
        w_u: f64,
        n_rounds: usize,
        max_span: usize,
    ) -> String {
        let p37 = EnergyParams::at_temperature(37.0);
        let p50 = EnergyParams::at_temperature(50.0);
        refine_pareto_candidate(
            init_cds, protein, &p37, &p50, w_hyd37, w_hyd50, w_cai, w_u, n_rounds, max_span,
        )
    }

    #[pymodule]
    fn thermorna_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("NUM_THERMO_FEATURES", NUM_THERMO_FEATURES)?;
        m.add_function(wrap_pyfunction!(eval_structure, m)?)?;
        m.add_function(wrap_pyfunction!(fold_mfe_py, m)?)?;
        m.add_function(wrap_pyfunction!(fold_partition_py, m)?)?;
        m.add_function(wrap_pyfunction!(extract_batch_multitemp_py, m)?)?;
        m.add_function(wrap_pyfunction!(run_pareto_design_suite_py, m)?)?;
        m.add_function(wrap_pyfunction!(score_mrna_candidate_py, m)?)?;
        m.add_function(wrap_pyfunction!(translate_cds_py, m)?)?;
        m.add_function(wrap_pyfunction!(compute_cai_py, m)?)?;
        m.add_function(wrap_pyfunction!(design_cai_optimal_py, m)?)?;
        m.add_function(wrap_pyfunction!(design_cai_5p_open_hp4_py, m)?)?;
        m.add_function(wrap_pyfunction!(design_codon_lattice_dp_py, m)?)?;
        m.add_function(wrap_pyfunction!(design_dfa_cfg_dp_py, m)?)?;
        m.add_function(wrap_pyfunction!(refine_mfe_only_baseline_py, m)?)?;
        m.add_function(wrap_pyfunction!(refine_pareto_candidate_py, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::designer::{run_pareto_design_suite, translate_cds};
    use super::energy::EnergyParams;
    use super::mfe::fold_mfe;
    use super::partition::fold_partition;

    #[test]
    fn test_eval_structure_turner2004_exact() {
        let p37 = EnergyParams::at_temperature(37.0);
        let cases = [
            ("CAAAG", "(...)", 5.40),
            ("AAAAU", "(...)", 6.40),
            ("CAACG", "(...)", 6.80),
            ("CAAAAG", "(....)", 4.10),
            ("CUUCGG", "(....)", 3.70),
            ("ACAGUGUU", "(......)", 2.30),
            ("CCCCCG", "(....)", 4.50),
            ("CGAAACG", "((...))", 3.00),
            ("ACGAAACG", ".((...))", 2.50),
            ("CGAAACGA", "((...)).", 1.90),
            ("ACGAAACGA", ".((...)).", 1.90),
            ("ACGAAACGC", ".((...)).", 1.90),
            ("CCGAAACGA", ".((...)).", 1.50),
            ("CAGAAACG", "(.(...))", 6.80),
            ("CAAGAAACG", "(..(...))", 8.20),
            ("CAGAAAUCG", "(.(...).)", 7.20),
            ("CAAGAAAUCG", "(..(...).)", 8.90),
            ("CAGAAAUACG", "(.(...)..)", 8.90),
            ("CAAGAAAUACG", "(..(...)..)", 7.90),
            ("CAAAGAAAUACG", "(...(...)..)", 9.20),
        ];
        for (seq, ss, expected) in cases {
            let got = p37.eval_structure(seq, ss).unwrap();
            assert!(
                (got - expected).abs() < 1e-6,
                "Mismatch on {seq} {ss}: got {got:.4}, expected {expected:.4}"
            );
        }
    }

    #[test]
    fn test_partition_conservation_law_exact() {
        let seqs = [
            "GGAAACGAAACGCCGAAACGGAA",
            "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA",
            "GGAAAGAGAGCUUCGGCUCUCUAAAGGGAAACCCUUUGGGCGAAAGCCAAACCGGAAAGCCGGAAAAGAAACAACAACAACAAC",
        ];
        for temp in [24.0, 37.0, 50.0] {
            let params = EnergyParams::at_temperature(temp);
            for seq in seqs {
                let res = fold_partition(seq, &params, 0, 1e-4, true);
                assert!(
                    res.max_conservation_error < 1e-11,
                    "Conservation violated at {temp}C on len={}: err={:.3e}",
                    seq.len(),
                    res.max_conservation_error
                );
                assert!(res.ensemble_dg <= res.mfe_dg + 1e-6);
                let eval_mfe = params.eval_structure(seq, &res.mfe_structure).unwrap();
                assert!(
                    (eval_mfe - res.mfe_dg).abs() < 1e-5,
                    "MFE traceback energy mismatch: eval={eval_mfe:.4} vs dp={:.4}",
                    res.mfe_dg
                );
            }
        }
    }

    #[test]
    fn test_mfe_banded_and_global_consistency() {
        let p37 = EnergyParams::at_temperature(37.0);
        let seq = "GGGCUUCGGCCCUUUGGGCUUCGGCCCUUU";
        let g = fold_mfe(seq, &p37, 0);
        let b = fold_mfe(seq, &p37, 50);
        assert!((g.mfe_dg - b.mfe_dg).abs() < 1e-6);
        assert_eq!(g.structure, b.structure);
    }

    #[test]
    fn test_pareto_designer_lossless_and_improves_stability() {
        let prot = "MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSRVLERYLLEAKEAENITTGCAEHCSLNENITVPDTKVNFYAWKRMEVGQQAVEVWQGLALLSEAVLRGQALLVNSSQPWEPLQLHVDKAVSGLRSLTTLLRALGAQKEAISPPDAASAAPLRTITADTFRKLFRVYSNFLRGKLKLYTGEACRTGDR";
        let suite = run_pareto_design_suite(prot, 120, 2);
        assert!(suite.len() >= 8);
        for c in &suite {
            assert_eq!(translate_cds(&c.sequence), prot);
            assert!(c.max_conservation_error < 1e-11);
        }
        let cai_opt = suite.iter().find(|c| c.label == "CAI-Optimal").unwrap();
        let best_thermo = suite
            .iter()
            .filter(|c| c.label.starts_with("ThermoRNA-Pareto"))
            .min_by(|a, b| a.hyd_per_nt_50.partial_cmp(&b.hyd_per_nt_50).unwrap())
            .unwrap();
        assert!(
            best_thermo.hyd_per_nt_50 < cai_opt.hyd_per_nt_50 * 0.85,
            "Expected >15% 50C hydrolysis reduction: thermo={} vs cai={}",
            best_thermo.hyd_per_nt_50,
            cai_opt.hyd_per_nt_50
        );
        assert!(best_thermo.max_homopolymer <= 4);
    }
}
