//! Standalone CLI for the ThermoRNA Rust thermodynamic engine.

#![forbid(unsafe_code)]

use std::env;
use thermorna_rs::energy::{Chemistry, EnergyParams};
use thermorna_rs::hydrolysis::mechanistic_hydrolysis_profile;
use thermorna_rs::partition::fold_partition;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: thermorna-cli <RNA_SEQ> [temp_c=37.0] [max_span=0] [chemistry=canonical|m1psi]"
        );
        std::process::exit(1);
    }
    let seq = &args[1];
    let temp_c: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(37.0);
    let max_span: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let chem_str = args.get(4).map(String::as_str).unwrap_or("canonical");
    let chem = match Chemistry::from_str_opt(chem_str) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };
    let params = EnergyParams::at_temperature_with_chemistry(temp_c, chem);
    let res = fold_partition(seq, &params, max_span, 1e-4, true);
    let hyd = mechanistic_hydrolysis_profile(seq, &res);
    let hyd_sum: f64 = hyd.iter().sum();
    println!(
        "{{\"chemistry\":\"{}\",\"length\":{},\"temp_c\":{:.2},\"mfe_dg\":{:.4},\"ensemble_dg\":{:.4},\"aup\":{:.6},\"hyd_sum\":{:.6},\"max_conservation_error\":{:.3e},\"mfe_structure\":\"{}\"}}",
        chem.as_str(),
        res.length,
        res.temp_c,
        res.mfe_dg,
        res.ensemble_dg,
        res.aup,
        hyd_sum,
        res.max_conservation_error,
        res.mfe_structure
    );
}
