//! Multi-temperature thermodynamic feature extraction and first-principles
//! in-line attack hydrolysis physics for mRNA sequences.

#![forbid(unsafe_code)]

use crate::energy::{encode_sequence, EnergyParams};
use crate::partition::{fold_partition, PartitionResult};
use rayon::prelude::*;

/// Number of per-nucleotide multi-temperature thermodynamic features returned by
/// `extract_multitemp_features`.
pub const NUM_THERMO_FEATURES: usize = 36;

/// Complete multi-temperature thermodynamic profile (24°C, 37°C, 50°C) for one RNA sequence.
#[derive(Clone, Debug)]
pub struct MultiTempProfile {
    pub length: usize,
    pub t24: PartitionResult,
    pub t37: PartitionResult,
    pub t50: PartitionResult,
    /// Flattened `[length * NUM_THERMO_FEATURES]` row-major feature matrix.
    pub features: Vec<f32>,
}

/// Extract exact multi-temperature (24°C, 37°C, 50°C) partition-function features
/// for a single RNA sequence.
///
/// Per-nucleotide feature vector (36 channels):
///   0..11  (T=24°C): p_unp, p_ext, p_hp, p_bulge, p_int, p_ml, p_paired_deep, p_paired_closing, entropy, norm_span, p_pair_5p, p_pair_3p
///   12..23 (T=37°C): same 12 exact Boltzmann channels at physiological 37°C
///   24..31 (T=50°C): p_unp, p_ext, p_hp, p_bulge, p_int, p_ml, p_paired_deep, entropy
///   32..35 (Thermal melting physics):
///          32: delta_unp_50_24 = p_unp(50C) - p_unp(24C)
///          33: delta_unp_50_37 = p_unp(50C) - p_unp(37C)
///          34: delta_deep_24_50 = p_paired_deep(24C) - p_paired_deep(50C)
///          35: local_melting_sensitivity = entropy(50C) - entropy(24C)
pub fn extract_multitemp_profile(
    seq: &str,
    p24: &EnergyParams,
    p37: &EnergyParams,
    p50: &EnergyParams,
    max_span: usize,
    bpp_cutoff: f64,
    compute_mfe_37: bool,
) -> MultiTempProfile {
    let t24 = fold_partition(seq, p24, max_span, bpp_cutoff, false);
    let t37 = fold_partition(seq, p37, max_span, bpp_cutoff, compute_mfe_37);
    let t50 = fold_partition(seq, p50, max_span, bpp_cutoff, false);
    let n = t37.length;
    let span_norm = (n.max(1) as f64).min(if max_span == 0 { n as f64 } else { max_span as f64 });

    let mut features = vec![0.0_f32; n * NUM_THERMO_FEATURES];
    for i in 0..n {
        let base = i * NUM_THERMO_FEATURES;
        // 24C (room temp SHAPE / pH10 assay)
        features[base] = t24.p_unpaired[i] as f32;
        features[base + 1] = t24.p_ext[i] as f32;
        features[base + 2] = t24.p_hp[i] as f32;
        features[base + 3] = t24.p_bulge[i] as f32;
        features[base + 4] = t24.p_int[i] as f32;
        features[base + 5] = t24.p_ml[i] as f32;
        features[base + 6] = t24.p_paired_deep[i] as f32;
        features[base + 7] = t24.p_paired_closing[i] as f32;
        features[base + 8] = t24.entropy[i] as f32;
        features[base + 9] = (t24.expected_span[i] / span_norm) as f32;
        features[base + 10] = t24.p_pair_5p[i] as f32;
        features[base + 11] = t24.p_pair_3p[i] as f32;

        // 37C (physiological)
        features[base + 12] = t37.p_unpaired[i] as f32;
        features[base + 13] = t37.p_ext[i] as f32;
        features[base + 14] = t37.p_hp[i] as f32;
        features[base + 15] = t37.p_bulge[i] as f32;
        features[base + 16] = t37.p_int[i] as f32;
        features[base + 17] = t37.p_ml[i] as f32;
        features[base + 18] = t37.p_paired_deep[i] as f32;
        features[base + 19] = t37.p_paired_closing[i] as f32;
        features[base + 20] = t37.entropy[i] as f32;
        features[base + 21] = (t37.expected_span[i] / span_norm) as f32;
        features[base + 22] = t37.p_pair_5p[i] as f32;
        features[base + 23] = t37.p_pair_3p[i] as f32;

        // 50C (cold-chain thermal stress)
        features[base + 24] = t50.p_unpaired[i] as f32;
        features[base + 25] = t50.p_ext[i] as f32;
        features[base + 26] = t50.p_hp[i] as f32;
        features[base + 27] = t50.p_bulge[i] as f32;
        features[base + 28] = t50.p_int[i] as f32;
        features[base + 29] = t50.p_ml[i] as f32;
        features[base + 30] = t50.p_paired_deep[i] as f32;
        features[base + 31] = t50.entropy[i] as f32;

        // Thermal unfolding differential physics
        features[base + 32] = (t50.p_unpaired[i] - t24.p_unpaired[i]) as f32;
        features[base + 33] = (t50.p_unpaired[i] - t37.p_unpaired[i]) as f32;
        features[base + 34] = (t24.p_paired_deep[i] - t50.p_paired_deep[i]) as f32;
        features[base + 35] = (t50.entropy[i] - t24.entropy[i]) as f32;
    }

    MultiTempProfile {
        length: n,
        t24,
        t37,
        t50,
        features,
    }
}

/// First-principles biophysical in-line hydrolysis propensity score per nucleotide
/// (zero-training fixed a priori mechanistic formula using 29 biophysical literature
/// weights derived from Breaker & Soukup 1999 / Wayment-Steele 2021 in-line attack
/// geometry: 7 conformational loop-state weights, 2 neighbor flexibility weights,
/// 4 base nucleophilicity weights, and 16 dinucleotide step modifiers).
///
/// Higher score = faster chemical degradation; expected relative half-life ~ 1 / sum(k_i).
pub fn mechanistic_hydrolysis_profile(seq: &str, pf: &PartitionResult) -> Vec<f64> {
    let (_, enc) = encode_sequence(seq);
    let n = enc.len();
    let mut rates = vec![0.0_f64; n];

    // Intrinsic nucleotide inline-attack susceptibility (U >> A > C > G; pyrimidine-A hyper-labile)
    const BASE_SUSCEPT: [f64; 5] = [1.0, 1.05, 0.90, 0.65, 1.45]; // N, A, C, G, U
    // 3'-neighbor leaving-group / stacking modifier (UA and CA steps are classic hotspots)
    const DINUC_MOD: [[f64; 5]; 5] = [
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.05, 0.95, 0.85, 1.00], // A-x
        [1.0, 1.35, 0.85, 0.80, 0.95], // C-x (CA elevated)
        [1.0, 0.90, 0.75, 0.70, 0.85], // G-x (G-rich rigid)
        [1.0, 1.65, 1.05, 1.00, 1.20], // U-x (UA strongly hyper-labile!)
    ];

    for i in 0..n {
        let b = enc[i] as usize;
        let b_next = if i + 1 < n { enc[i + 1] as usize } else { 0 };
        // Conformational in-line accessibility weighted by exact Boltzmann loop state:
        // Hairpin/bulge/internal loops have highest backbone torsional freedom for 180° in-line attack;
        // deep A-form duplex is locked in C3'-endo (~0.04 residual breathing).
        let conf_access = 1.00 * pf.p_hp[i]
            + 1.15 * pf.p_bulge[i]
            + 1.10 * pf.p_int[i]
            + 0.95 * pf.p_ml[i]
            + 0.85 * pf.p_ext[i]
            + 0.22 * pf.p_paired_closing[i]
            + 0.04 * pf.p_paired_deep[i];
        // Backbone phosphodiester bond (i -> i+1) also depends on 3'-neighbor flexibility
        let neighbor_unp = if i + 1 < n {
            0.70 + 0.30 * pf.p_unpaired[i + 1]
        } else {
            0.85
        };
        rates[i] = conf_access * neighbor_unp * BASE_SUSCEPT[b] * DINUC_MOD[b][b_next];
    }
    rates
}

/// Parallel multi-temperature extraction across a batch of RNA sequences using a bounded
/// Rayon thread pool (`num_threads <= 4` enforced cleanly).
pub fn extract_batch_multitemp(
    seqs: &[String],
    max_span: usize,
    bpp_cutoff: f64,
    num_threads: usize,
) -> Vec<MultiTempProfile> {
    let threads = num_threads.clamp(1, 4);
    let p24 = EnergyParams::at_temperature(24.0);
    let p37 = EnergyParams::at_temperature(37.0);
    let p50 = EnergyParams::at_temperature(50.0);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("failed to build bounded rayon pool");

    pool.install(|| {
        seqs.par_iter()
            .map(|s| extract_multitemp_profile(s, &p24, &p37, &p50, max_span, bpp_cutoff, false))
            .collect()
    })
}
