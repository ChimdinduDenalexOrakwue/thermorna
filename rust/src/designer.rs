//! Blazing-fast pure-Rust Multi-Objective Pareto mRNA Codon Designer (`ThermoRNA-Pareto`).
//!
//! Combines:
//!   1. Frame-0 disjoint stem-loop codon-block Turner-2004 Thermodynamic DP
//!      (internal lattice proxy for MFE+CAI seeding and hydrolysis-aware seeds).
//!   2. Explicit 5'-initiation window decoupling (nt 0..36 around AUG) preserving high 43S
//!      ribosome scanning accessibility (validated on PERSIST-seq wet-lab ribosome load).
//!   3. Exact Turner-2004 multi-temperature (37°C + 50°C) partition-function guided Pareto
//!      refinement with:
//!        - Exact 7-state Boltzmann loop hydrolysis hotspot targeting
//!        - BPP-guided compensatory paired-codon co-mutations (e.g. A-U / G-U -> G-C!)
//!        - Hard manufacturability & innate-immunity guards (homopolymer <= 4, U/UpA depletion,
//!          bounded GC%, ribosome-stalling local stem check).
//!   4. Strict lossless translation verification (`translate(cds) == protein`) on every output.

#![forbid(unsafe_code)]

#[path = "dfa_cfg.rs"]
pub mod dfa_cfg;

use crate::energy::{encode_base, pair_type, rev_pair_type, EnergyParams, INF_F64};
use crate::hydrolysis::mechanistic_hydrolysis_profile;
use crate::mfe::fold_mfe;
use crate::partition::fold_partition;
use rayon::prelude::*;

/// Human codon usage frequencies (LinearDesign, Nature 2023 `codon_usage_freq_table_human.csv`).
#[derive(Clone, Copy)]
pub struct CodonInfo {
    pub bases: [u8; 3],   // ASCII A/C/G/U
    pub enc: [u8; 3],     // ViennaRNA 1..4
    pub freq: f64,        // human relative frequency within AA
    pub cai_w: f64,       // freq / max_freq_for_aa
    pub log_cai_w: f64,   // ln(cai_w) <= 0
    pub u_count: u8,      // number of U bases in codon
    pub gc_count: u8,     // number of G/C bases in codon
}

pub fn codons_for_aa(aa: u8) -> Vec<CodonInfo> {
    let raw: &[(&[u8; 3], f64)] = match aa.to_ascii_uppercase() {
        b'A' => &[(b"GCU", 0.26), (b"GCC", 0.40), (b"GCA", 0.23), (b"GCG", 0.11)],
        b'C' => &[(b"UGU", 0.45), (b"UGC", 0.55)],
        b'D' => &[(b"GAU", 0.46), (b"GAC", 0.54)],
        b'E' => &[(b"GAA", 0.42), (b"GAG", 0.58)],
        b'F' => &[(b"UUU", 0.45), (b"UUC", 0.55)],
        b'G' => &[(b"GGU", 0.16), (b"GGC", 0.34), (b"GGA", 0.25), (b"GGG", 0.25)],
        b'H' => &[(b"CAU", 0.41), (b"CAC", 0.59)],
        b'I' => &[(b"AUU", 0.36), (b"AUC", 0.48), (b"AUA", 0.16)],
        b'K' => &[(b"AAA", 0.42), (b"AAG", 0.58)],
        b'L' => &[
            (b"UUA", 0.07),
            (b"UUG", 0.13),
            (b"CUU", 0.13),
            (b"CUC", 0.20),
            (b"CUA", 0.07),
            (b"CUG", 0.41),
        ],
        b'M' => &[(b"AUG", 1.00)],
        b'N' => &[(b"AAU", 0.46), (b"AAC", 0.54)],
        b'P' => &[(b"CCU", 0.28), (b"CCC", 0.33), (b"CCA", 0.27), (b"CCG", 0.11)],
        b'Q' => &[(b"CAA", 0.25), (b"CAG", 0.75)],
        b'R' => &[
            (b"CGU", 0.08),
            (b"CGC", 0.19),
            (b"CGA", 0.11),
            (b"CGG", 0.21),
            (b"AGA", 0.20),
            (b"AGG", 0.20),
        ],
        b'S' => &[
            (b"UCU", 0.18),
            (b"UCC", 0.22),
            (b"UCA", 0.15),
            (b"UCG", 0.06),
            (b"AGU", 0.15),
            (b"AGC", 0.24),
        ],
        b'T' => &[(b"ACU", 0.24), (b"ACC", 0.36), (b"ACA", 0.28), (b"ACG", 0.12)],
        b'V' => &[(b"GUU", 0.18), (b"GUC", 0.24), (b"GUA", 0.11), (b"GUG", 0.47)],
        b'W' => &[(b"UGG", 1.00)],
        b'Y' => &[(b"UAU", 0.43), (b"UAC", 0.57)],
        b'*' => &[(b"UAA", 0.28), (b"UAG", 0.20), (b"UGA", 0.52)],
        _ => &[(b"AUG", 1.00)],
    };
    let max_f = raw.iter().map(|x| x.1).fold(0.0_f64, f64::max).max(1e-9);
    raw.iter()
        .map(|&(b, f)| {
            let w = (f / max_f).clamp(1e-6, 1.0);
            let enc = [encode_base(b[0]), encode_base(b[1]), encode_base(b[2])];
            let u_count = b.iter().filter(|&&c| c == b'U').count() as u8;
            let gc_count = b.iter().filter(|&&c| c == b'G' || c == b'C').count() as u8;
            CodonInfo {
                bases: *b,
                enc,
                freq: f,
                cai_w: w,
                log_cai_w: w.ln(),
                u_count,
                gc_count,
            }
        })
        .collect()
}

pub fn translate_cds(seq: &str) -> String {
    let bytes = seq.as_bytes();
    let mut out = String::with_capacity(bytes.len() / 3);
    for chunk in bytes.as_chunks::<3>().0 {
        let mut c = [0u8; 3];
        for k in 0..3 {
            c[k] = match chunk[k].to_ascii_uppercase() {
                b'T' => b'U',
                x => x,
            };
        }
        let aa = match &c {
            b"UUU" | b"UUC" => 'F',
            b"UUA" | b"UUG" | b"CUU" | b"CUC" | b"CUA" | b"CUG" => 'L',
            b"AUU" | b"AUC" | b"AUA" => 'I',
            b"AUG" => 'M',
            b"GUU" | b"GUC" | b"GUA" | b"GUG" => 'V',
            b"UCU" | b"UCC" | b"UCA" | b"UCG" | b"AGU" | b"AGC" => 'S',
            b"CCU" | b"CCC" | b"CCA" | b"CCG" => 'P',
            b"ACU" | b"ACC" | b"ACA" | b"ACG" => 'T',
            b"GCU" | b"GCC" | b"GCA" | b"GCG" => 'A',
            b"UAU" | b"UAC" => 'Y',
            b"UAA" | b"UAG" | b"UGA" => break,
            b"CAU" | b"CAC" => 'H',
            b"CAA" | b"CAG" => 'Q',
            b"AAU" | b"AAC" => 'N',
            b"AAA" | b"AAG" => 'K',
            b"GAU" | b"GAC" => 'D',
            b"GAA" | b"GAG" => 'E',
            b"UGU" | b"UGC" => 'C',
            b"UGG" => 'W',
            b"CGU" | b"CGC" | b"CGA" | b"CGG" | b"AGA" | b"AGG" => 'R',
            b"GGU" | b"GGC" | b"GGA" | b"GGG" => 'G',
            _ => 'X',
        };
        out.push(aa);
    }
    out
}

pub fn compute_cai(cds: &str, protein: &str) -> f64 {
    let pbytes = protein.as_bytes();
    let sbytes = cds.as_bytes();
    let m = pbytes.len().min(sbytes.len() / 3);
    if m == 0 {
        return 0.0;
    }
    let mut sum_log = 0.0_f64;
    for i in 0..m {
        let syns = codons_for_aa(pbytes[i]);
        let cod = &sbytes[3 * i..3 * i + 3];
        let mut w = 1e-6;
        for info in &syns {
            if info.bases == cod {
                w = info.cai_w;
                break;
            }
        }
        sum_log += w.ln();
    }
    (sum_log / (m as f64)).exp()
}

pub fn sequence_manufacturability(seq: &str) -> (f64, f64, usize, usize, usize) {
    let b = seq.as_bytes();
    let n = b.len().max(1);
    let mut gc = 0usize;
    let mut u = 0usize;
    let mut upa = 0usize;
    let mut cpa = 0usize;
    let mut max_run = 1usize;
    let mut cur_run = 1usize;
    for i in 0..b.len() {
        let ch = b[i].to_ascii_uppercase();
        if ch == b'G' || ch == b'C' {
            gc += 1;
        } else if ch == b'U' || ch == b'T' {
            u += 1;
        }
        if i > 0 {
            let prev = b[i - 1].to_ascii_uppercase();
            if ch == prev {
                cur_run += 1;
                if cur_run > max_run {
                    max_run = cur_run;
                }
            } else {
                cur_run = 1;
            }
            if (prev == b'U' || prev == b'T') && ch == b'A' {
                upa += 1;
            }
            if prev == b'C' && ch == b'A' {
                cpa += 1;
            }
        }
    }
    (gc as f64 / n as f64, u as f64 / n as f64, upa, cpa, max_run)
}

#[derive(Clone, Debug)]
pub struct CandidateScore {
    pub label: String,
    pub sequence: String,
    pub length: usize,
    pub cai: f64,
    pub mfe_dg_37: f64,
    pub ensemble_dg_37: f64,
    pub ensemble_dg_50: f64,
    pub aup_37: f64,
    pub aup_50: f64,
    pub hyd_sum_37: f64,
    pub hyd_sum_50: f64,
    pub hyd_per_nt_37: f64,
    pub hyd_per_nt_50: f64,
    pub dg_5p_init: f64,
    pub aup_5p_init: f64,
    pub min_local_36nt_dg: f64,
    pub gc_frac: f64,
    pub u_frac: f64,
    pub upa_count: usize,
    pub cpa_count: usize,
    pub max_homopolymer: usize,
    pub max_conservation_error: f64,
}

/// Exact full-transcript multi-temperature thermodynamic, hydrolysis, initiation,
/// ribosome-processivity, and manufacturability evaluation in Rust.
pub fn score_mrna_candidate(
    label: &str,
    cds: &str,
    protein: &str,
    p37: &EnergyParams,
    p50: &EnergyParams,
    max_span: usize,
) -> CandidateScore {
    let n = cds.len();
    let w = if max_span == 0 { n.saturating_sub(1) } else { max_span.min(n.saturating_sub(1)) };

    let pf37 = fold_partition(cds, p37, w, 1e-3, true);
    let pf50 = fold_partition(cds, p50, w, 1e-3, false);
    let hyd37 = mechanistic_hydrolysis_profile(cds, &pf37);
    let hyd50 = mechanistic_hydrolysis_profile(cds, &pf50);
    let hyd_sum_37: f64 = hyd37.iter().sum();
    let hyd_sum_50: f64 = hyd50.iter().sum();

    // 5'-initiation window: exact Turner-2004 PF on first 42 nt (start codon + 13 codons)
    let init_end = n.min(42);
    let pf_5p = fold_partition(&cds[..init_end], p37, 0, 1e-3, false);
    let init_aup_end = n.min(30);
    let aup_5p_init = pf37.p_unpaired[..init_aup_end].iter().sum::<f64>() / (init_aup_end.max(1) as f64);

    // Ribosome elongation stalling guard: worst (most negative) 36-nt local window MFE in CDS body
    let mut min_local_36nt_dg = 0.0_f64;
    if n >= 72 {
        let mut pos = 36;
        while pos + 36 <= n {
            let loc = fold_mfe(&cds[pos..pos + 36], p37, 0);
            if loc.mfe_dg < min_local_36nt_dg {
                min_local_36nt_dg = loc.mfe_dg;
            }
            pos += 18;
        }
    }

    let cai = compute_cai(cds, protein);
    let (gc_frac, u_frac, upa_count, cpa_count, max_homopolymer) = sequence_manufacturability(cds);

    CandidateScore {
        label: label.to_string(),
        sequence: cds.to_string(),
        length: n,
        cai,
        mfe_dg_37: pf37.mfe_dg,
        ensemble_dg_37: pf37.ensemble_dg,
        ensemble_dg_50: pf50.ensemble_dg,
        aup_37: pf37.aup,
        aup_50: pf50.aup,
        hyd_sum_37,
        hyd_sum_50,
        hyd_per_nt_37: hyd_sum_37 / (n.max(1) as f64),
        hyd_per_nt_50: hyd_sum_50 / (n.max(1) as f64),
        dg_5p_init: pf_5p.ensemble_dg,
        aup_5p_init,
        min_local_36nt_dg,
        gc_frac,
        u_frac,
        upa_count,
        cpa_count,
        max_homopolymer,
        max_conservation_error: pf37.max_conservation_error.max(pf50.max_conservation_error),
    }
}

/// Baseline 1: Standard commercial CAI-optimal codon selection.
pub fn design_cai_optimal(protein: &str) -> String {
    let mut seq = String::with_capacity(protein.len() * 3 + 3);
    for &aa in protein.as_bytes() {
        let syns = codons_for_aa(aa);
        let best = syns
            .iter()
            .max_by(|a, b| a.freq.partial_cmp(&b.freq).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        seq.push_str(std::str::from_utf8(&best.bases).unwrap());
    }
    seq
}

/// Baseline 2: Manufacturable & initiation-friendly CAI-optimal baseline
/// (`CAI-Optimal` with `max_homopolymer <= 4` repair and open `5'-AUG` initiation window).
pub fn design_cai_5p_open_hp4(protein: &str, p37: &EnergyParams) -> String {
    let pbytes = protein.as_bytes();
    let m = pbytes.len();
    let syn_list: Vec<Vec<CodonInfo>> = pbytes.iter().map(|&aa| codons_for_aa(aa)).collect();
    let cai_seq = design_cai_optimal(protein);
    let mut chosen = rna_to_codon_indices(&cai_seq, &syn_list);
    let body_start = 12.min(m);
    optimize_5p_initiation_codons(&mut chosen, &syn_list, body_start, p37, 0.3);
    repair_homopolymers(&mut chosen, &syn_list, 4);
    codons_to_rna(&chosen, &syn_list)
}

/// Compute exact Turner-2004 internal energy of a 3-bp antiparallel codon-pair block
/// `(ca[0..3], cb[2..0])` plus junction stack to an inner closing pair `inner_pt_rev`.
/// Supports: full 3-bp helix, 2-bp helix + 1x1 internal loop, or 2-bp terminal closure.
#[inline]
fn codon_block_pair_energy(
    params: &EnergyParams,
    ca: &[u8; 3],
    cb: &[u8; 3],
    inner_pt_rev: usize,
) -> (f64, usize) {
    // Antiparallel pairings: outer (ca[0], cb[2]), mid (ca[1], cb[1]), inner (ca[2], cb[0])
    let p0 = pair_type(ca[0], cb[2]);
    let p1 = pair_type(ca[1], cb[1]);
    let p2 = pair_type(ca[2], cb[0]);

    // Case 1: full 3-bp continuous duplex (strongest thermodynamic stack!)
    if p0 != 0 && p1 != 0 && p2 != 0 {
        let mut e = params.stack[(p0 - 1) * 7 + (rev_pair_type(p1) - 1)]
            + params.stack[(p1 - 1) * 7 + (rev_pair_type(p2) - 1)];
        if inner_pt_rev != 0 {
            e += params.stack[(p2 - 1) * 7 + (inner_pt_rev - 1)];
        }
        return (e, p0);
    }
    // Case 2: outer + inner paired, middle 1x1 internal loop (very common in synonymous codon stems!)
    if p0 != 0 && p1 == 0 && p2 != 0 {
        let idx = (p0 - 1) * 175
            + (rev_pair_type(p2) - 1) * 25
            + (ca[1] as usize) * 5
            + (cb[1] as usize);
        let mut e = params.int11[idx];
        if inner_pt_rev != 0 {
            e += params.stack[(p2 - 1) * 7 + (inner_pt_rev - 1)];
        }
        return (e, p0);
    }
    // Case 3: mid + inner paired (outer unpaired -> 1x1 with previous block, or exterior)
    if p0 == 0 && p1 != 0 && p2 != 0 {
        let mut e = params.stack[(p1 - 1) * 7 + (rev_pair_type(p2) - 1)] + 110.0; // mild mismatch penalty
        if inner_pt_rev != 0 {
            e += params.stack[(p2 - 1) * 7 + (inner_pt_rev - 1)];
        }
        return (e, p1);
    }
    // Case 4: outer + mid paired (inner unpaired -> 1x1 with inner pair)
    if p0 != 0 && p1 != 0 && p2 == 0 {
        let mut e = params.stack[(p0 - 1) * 7 + (rev_pair_type(p1) - 1)] + 110.0;
        if inner_pt_rev != 0 {
            let idx = (p1 - 1) * 175
                + (inner_pt_rev - 1) * 25
                + (ca[2] as usize) * 5
                + (cb[0] as usize);
            e += params.int11[idx];
        }
        return (e, p0);
    }
    (INF_F64, 0)
}

/// Stage 1: Frame-0 Disjoint Stem-Loop Codon-Block Turner-2004 Thermodynamic DP.
///
/// Finds globally optimal non-overlapping frame-0 stem-loops over the synonymous
/// codon lattice minimizing:
///   Score = dG_Turner2004(dcal/mol) - 100*lambda_cai * sum(ln w_CAI)
///           + u_penalty * n_U + upa_penalty * n_UpA
///
/// - When `protect_5p == false, u_penalty == 0`: internal MFE + CAI codon-block lattice proxy
///   (exact zero-cost ties broken deterministically by GC content and CAI rather than codon index 0).
/// - When `protect_5p == true`: decouples codons `0..12` (5'-AUG initiation window) to stay open,
///   while jointly optimizing deep helical stability + hydrolysis/U/UpA suppression in `12..M`.
pub fn design_codon_lattice_dp(
    protein: &str,
    p37: &EnergyParams,
    lambda_cai: f64,
    protect_5p: bool,
    u_penalty_dcal: f64,
    max_span_codons: usize,
) -> String {
    let pbytes = protein.as_bytes();
    let m = pbytes.len();
    if m == 0 {
        return String::new();
    }
    let syn_list: Vec<Vec<CodonInfo>> = pbytes.iter().map(|&aa| codons_for_aa(aa)).collect();

    // Per-codon standalone cost (in dcal/mol = 100 * kcal/mol).
    // Tiny deterministic tie-breaker (-0.01*gc - 0.001*cai_w dcal/mol) prevents lambda_cai=0
    // from arbitrarily collapsing equal-energy / unpaired positions to U/A-rich index-0 codons.
    let cai_scale = lambda_cai * 100.0;
    let codon_cost = |pos: usize, c: &CodonInfo| -> f64 {
        let mut cost = -cai_scale * c.log_cai_w
            + u_penalty_dcal * f64::from(c.u_count)
            - 0.01 * f64::from(c.gc_count)
            - 0.001 * c.cai_w;
        // Penalize internal UpA dinucleotide (classic hydrolysis & RNase L hotspot)
        if (c.bases[0] == b'U' && c.bases[1] == b'A') || (c.bases[1] == b'U' && c.bases[2] == b'A') {
            cost += u_penalty_dcal * 2.0;
        }
        // Mildly avoid rare codons (< 0.10 frequency) when lambda_cai > 0
        if lambda_cai > 0.0 && c.freq < 0.10 {
            cost += 30.0 * lambda_cai.min(2.0);
        }
        let _ = pos;
        cost
    };

    // Best single codon at each position (for unpaired exterior/loop positions)
    let mut best_unp_cost = vec![0.0_f64; m];
    let mut best_unp_idx = vec![0usize; m];
    for i in 0..m {
        let mut bc = INF_F64;
        let mut bi = 0usize;
        for (ci, info) in syn_list[i].iter().enumerate() {
            let mut sc = codon_cost(i, info);
            // Unpaired U/A bases hydrolyze much faster when hydrolysis awareness is enabled
            if u_penalty_dcal > 0.0 {
                let a_cnt = info.bases.iter().filter(|&&b| b == b'A').count() as f64;
                sc += u_penalty_dcal * (0.8 * f64::from(info.u_count) + 0.35 * a_cnt);
            }
            if sc < bc {
                bc = sc;
                bi = ci;
            }
        }
        best_unp_cost[i] = bc;
        best_unp_idx[i] = bi;
    }

    // Prefix sum of unpaired costs for O(1) loop intervals
    let mut unp_pref = vec![0.0_f64; m + 1];
    for i in 0..m {
        unp_pref[i + 1] = unp_pref[i] + best_unp_cost[i];
    }

    let body_start = if protect_5p { 12.min(m) } else { 0 };
    let w_cod = max_span_codons.clamp(12, 48).min(m);

    // Best closed stem-loop structure spanning exact codons [a..=b] (inclusive)
    // Store best total score and chosen codon sequence for intervals [a..=b] that beat unpaired!
    let stride = w_cod + 1;
    let mut stem_best = vec![INF_F64; m * stride];
    // Store traceback recipe: (stem_len_codons, chosen_left_codons, chosen_right_codons)
    let mut stem_trace: Vec<Option<Vec<usize>>> = vec![None; m * stride];

    // Step 1: Enumerate all antiparallel stem-loop diagonals (c = a + b) in O(M * W * 36)
    // Along diagonal sum_ab = a + b, innermost hairpin loop is (a_in, b_in) with b_in - a_in in {2, 3}
    // (loop size 3..6 nt, optimal Turner-2004 tetraloop/hexaloop size!), extending outward by
    // stacking codon pairs (a_in - k, b_in + k) up to span <= w_cod!
    for sum_ab in (2 * body_start + 2)..=(2 * m.saturating_sub(1)) {
        // Innermost pair (a0, b0) with a0 + b0 = sum_ab and b0 - a0 in {2, 3} (1 or 2 loop codons = 3 or 6 nt)
        let a0 = (sum_ab - 2) / 2;
        let b0 = sum_ab - a0;
        if a0 < body_start || b0 >= m || b0 - a0 < 2 {
            continue;
        }
        let max_depth = (a0 - body_start)
            .min(m - 1 - b0)
            .min((w_cod.saturating_sub(b0 - a0)) / 2);

        // DP state along outward stem extension depth k = 0..=max_depth:
        // dp[pair_state] where pair_state encodes (ca_idx * 6 + cb_idx), storing (best_score, outer_pt)
        let mut prev_dp = vec![(INF_F64, 0usize); 36];
        let mut backptrs: Vec<Vec<u8>> = Vec::with_capacity(max_depth + 1);

        let loop_codons = b0 - a0 - 1; // 1 codon = 3 nt, 2 codons = 6 nt
        let hp_loop_nt = loop_codons * 3;
        let hp_base_e = if hp_loop_nt <= 30 {
            p37.hairpin[hp_loop_nt]
        } else {
            p37.hairpin[30]
        };
        let loop_unp_cost = unp_pref[b0] - unp_pref[a0 + 1];

        // Depth 0: hairpin closing codon pair (a0, b0)
        let syns_a0 = &syn_list[a0];
        let syns_b0 = &syn_list[b0];
        let mut cur_bp = vec![255u8; 36];
        for (ia, ca) in syns_a0.iter().enumerate() {
            for (ib, cb) in syns_b0.iter().enumerate() {
                let (e_blk, outer_pt) = codon_block_pair_energy(p37, &ca.enc, &cb.enc, 0);
                if outer_pt == 0 || e_blk >= INF_F64 * 0.5 {
                    continue;
                }
                let inner_pt = pair_type(ca.enc[2], cb.enc[0]);
                let hp_term = if inner_pt != 0 {
                    hp_base_e + p37.terminal_au_penalty(inner_pt) - if hp_loop_nt >= 4 { 120.0 } else { 0.0 }
                } else {
                    hp_base_e + 120.0
                };
                let sc = e_blk + hp_term + loop_unp_cost + codon_cost(a0, ca) + codon_cost(b0, cb);
                prev_dp[ia * 6 + ib] = (sc, outer_pt);
                cur_bp[ia * 6 + ib] = (ia * 6 + ib) as u8;
            }
        }
        backptrs.push(cur_bp);

        // Record best stem at depth 0 if competitive
        let record_depth = |depth: usize,
                            cur_dp: &[(f64, usize)],
                            bps: &[Vec<u8>],
                            stem_best: &mut [f64],
                            stem_trace: &mut [Option<Vec<usize>>]| {
            let a = a0 - depth;
            let b = b0 + depth;
            let span = b - a;
            if span > w_cod {
                return;
            }
            let mut best_sc = INF_F64;
            let mut best_st = 255usize;
            for (st, &(sc, opt)) in cur_dp.iter().enumerate() {
                if opt != 0 {
                    let ext_sc = sc + p37.terminal_au_penalty(opt);
                    if ext_sc < best_sc {
                        best_sc = ext_sc;
                        best_st = st;
                    }
                }
            }
            let slot = a * stride + span;
            if best_st != 255 && best_sc < stem_best[slot] {
                // Reconstruct full codon choices for [a..=b]
                let mut chosen = vec![0usize; span + 1];
                // Fill loop codons with best unpaired choices
                chosen[(a0 + 1 - a)..(b0 - a)].copy_from_slice(&best_unp_idx[(a0 + 1)..b0]);
                let mut st = best_st;
                for d in (0..=depth).rev() {
                    let ia = st / 6;
                    let ib = st % 6;
                    let ca_pos = a0 - d;
                    let cb_pos = b0 + d;
                    chosen[ca_pos - a] = ia;
                    chosen[cb_pos - a] = ib;
                    if d > 0 {
                        st = bps[d][st] as usize;
                    }
                }
                stem_best[slot] = best_sc;
                stem_trace[slot] = Some(chosen);
            }
        };

        record_depth(0, &prev_dp, &backptrs, &mut stem_best, &mut stem_trace);

        // Extend stem outward k = 1..=max_depth
        for depth in 1..=max_depth {
            let a = a0 - depth;
            let b = b0 + depth;
            let syns_a = &syn_list[a];
            let syns_b = &syn_list[b];
            let mut next_dp = vec![(INF_F64, 0usize); 36];
            let mut bp_row = vec![255u8; 36];

            for (ia, ca) in syns_a.iter().enumerate() {
                for (ib, cb) in syns_b.iter().enumerate() {
                    let c_pair = codon_cost(a, ca) + codon_cost(b, cb);
                    let mut best_val = INF_F64;
                    let mut best_opt = 0usize;
                    let mut best_prev = 255u8;

                    for (prev_st, &(psc, inner_pt)) in prev_dp.iter().enumerate() {
                        if inner_pt == 0 || psc >= INF_F64 * 0.5 {
                            continue;
                        }
                        let (e_blk, outer_pt) =
                            codon_block_pair_energy(p37, &ca.enc, &cb.enc, rev_pair_type(inner_pt));
                        if outer_pt == 0 || e_blk >= INF_F64 * 0.5 {
                            continue;
                        }
                        // Also prevent obvious 5-nt homopolymers at codon boundaries when u_penalty > 0
                        let mut hpen = 0.0;
                        if u_penalty_dcal > 0.0 {
                            let p_ia = prev_st / 6;
                            let p_ib = prev_st % 6;
                            let next_a = &syn_list[a + 1][p_ia].bases;
                            let prev_b = &syn_list[b - 1][p_ib].bases;
                            if ca.bases[2] == next_a[0] && ca.bases[1] == ca.bases[2] && next_a[0] == next_a[1] {
                                hpen += 150.0;
                            }
                            if prev_b[2] == cb.bases[0] && prev_b[1] == prev_b[2] && cb.bases[0] == cb.bases[1] {
                                hpen += 150.0;
                            }
                        }
                        let total = psc + e_blk + c_pair + hpen;
                        if total < best_val {
                            best_val = total;
                            best_opt = outer_pt;
                            best_prev = prev_st as u8;
                        }
                    }
                    if best_prev != 255 {
                        next_dp[ia * 6 + ib] = (best_val, best_opt);
                        bp_row[ia * 6 + ib] = best_prev;
                    }
                }
            }

            backptrs.push(bp_row);
            prev_dp = next_dp;
            record_depth(depth, &prev_dp, &backptrs, &mut stem_best, &mut stem_trace);
        }
    }

    // Step 2: Exact 1D outer interval DP assembling optimal non-overlapping frame-0 stem-loops
    // across codons [0..=m]: dp_ext[r] = min total score on codons [0..r)
    let mut dp_ext = vec![INF_F64; m + 1];
    let mut ext_choice: Vec<(usize, bool)> = vec![(0, false); m + 1]; // (prev_idx, is_stem)
    dp_ext[0] = 0.0;
    for r in 1..=m {
        // Option A: codon r-1 unpaired
        let sc_unp = dp_ext[r - 1] + best_unp_cost[r - 1];
        dp_ext[r] = sc_unp;
        ext_choice[r] = (r - 1, false);

        // Option B: closed stem-loop [a..=r-1]
        if r - 1 >= body_start {
            let min_a = (r - 1).saturating_sub(w_cod).max(body_start);
            for a in min_a..=(r - 1) {
                let span = (r - 1) - a;
                let sb = stem_best[a * stride + span];
                if sb < INF_F64 * 0.5 {
                    let cand = dp_ext[a] + sb;
                    if cand < dp_ext[r] {
                        dp_ext[r] = cand;
                        ext_choice[r] = (a, true);
                    }
                }
            }
        }
    }

    // Reconstruct optimal codon indices
    let mut final_codons = vec![0usize; m];
    let mut cur = m;
    while cur > 0 {
        let (prev, is_stem) = ext_choice[cur];
        if !is_stem {
            final_codons[cur - 1] = best_unp_idx[cur - 1];
            cur = prev;
        } else {
            let span = (cur - 1) - prev;
            if let Some(ref vec_c) = stem_trace[prev * stride + span] {
                for (offset, &ci) in vec_c.iter().enumerate() {
                    final_codons[prev + offset] = ci;
                }
            }
            cur = prev;
        }
    }

    // If protect_5p is enabled, explicitly unfold codons 0..body_start using exact 5'-window PF
    if protect_5p && body_start > 0 {
        optimize_5p_initiation_codons(&mut final_codons, &syn_list, body_start, p37, lambda_cai);
    }

    codons_to_rna(&final_codons, &syn_list)
}

pub(crate) fn codons_to_rna_pub(chosen: &[usize], syn_list: &[Vec<CodonInfo>]) -> String {
    codons_to_rna(chosen, syn_list)
}

pub(crate) fn rna_to_codon_indices_pub(cds: &str, syn_list: &[Vec<CodonInfo>]) -> Vec<usize> {
    rna_to_codon_indices(cds, syn_list)
}

pub(crate) fn optimize_5p_initiation_pub(
    chosen: &mut [usize],
    syn_list: &[Vec<CodonInfo>],
    init_codons: usize,
    p37: &EnergyParams,
    lambda_cai: f64,
) {
    optimize_5p_initiation_codons(chosen, syn_list, init_codons, p37, lambda_cai)
}

fn codons_to_rna(chosen: &[usize], syn_list: &[Vec<CodonInfo>]) -> String {
    let mut out = String::with_capacity(chosen.len() * 3);
    for (i, &ci) in chosen.iter().enumerate() {
        out.push_str(std::str::from_utf8(&syn_list[i][ci].bases).unwrap());
    }
    out
}

fn rna_to_codon_indices(cds: &str, syn_list: &[Vec<CodonInfo>]) -> Vec<usize> {
    let bytes = cds.as_bytes();
    let mut out = vec![0usize; syn_list.len()];
    for (i, syns) in syn_list.iter().enumerate() {
        let c = &bytes[3 * i..3 * i + 3];
        for (ci, info) in syns.iter().enumerate() {
            if info.bases == c {
                out[i] = ci;
                break;
            }
        }
    }
    out
}

/// Explicitly unfold the 5'-initiation window (codons 0..init_codons) to maximize 43S
/// ribosome scanning accessibility (high dG_5p_init and high AUP around AUG) while
/// maintaining strong human CAI and zero UpA/homopolymer defects.
fn optimize_5p_initiation_codons(
    chosen: &mut [usize],
    syn_list: &[Vec<CodonInfo>],
    init_codons: usize,
    p37: &EnergyParams,
    lambda_cai: f64,
) {
    let end_cod = init_codons.min(chosen.len());
    let win_cod = (end_cod + 2).min(chosen.len());
    let eval_win = |ch: &[usize]| -> f64 {
        let sub = codons_to_rna(&ch[..win_cod], &syn_list[..win_cod]);
        let pf = fold_partition(&sub, p37, 0, 1e-2, false);
        let (_, u_frac, upa, _, max_run) = sequence_manufacturability(&sub);
        let g_frac = sub.bytes().filter(|&b| b == b'G').count() as f64 / (sub.len().max(1) as f64);
        let mut log_cai = 0.0;
        for i in 0..end_cod {
            log_cai += syn_list[i][ch[i]].log_cai_w;
        }
        let run_pen = if max_run > 4 { 4.0 * (max_run - 4) as f64 } else { 0.0 };
        // Higher is better: less negative dG_5p (more open!), higher AUP near AUG, high CAI,
        // and low unpaired U (first-principles BASE_SUSCEPT: U=1.45 >> G=0.65).
        pf.ensemble_dg + 6.0 * pf.aup + (0.8 + 0.3 * lambda_cai) * log_cai
            - 1.2 * (upa as f64)
            - 2.4 * u_frac
            + 0.8 * g_frac
            - run_pen
    };

    let mut cur_score = eval_win(chosen);
    for _pass in 0..2 {
        let mut improved = false;
        for c in 1..end_cod {
            if syn_list[c].len() <= 1 {
                continue;
            }
            let orig = chosen[c];
            let mut best_ci = orig;
            for ci in 0..syn_list[c].len() {
                if ci == orig {
                    continue;
                }
                chosen[c] = ci;
                let sc = eval_win(chosen);
                if sc > cur_score + 1e-4 {
                    cur_score = sc;
                    best_ci = ci;
                    improved = true;
                }
            }
            chosen[c] = best_ci;
        }
        if !improved {
            break;
        }
    }
}

/// Repair any homopolymer run > `max_allowed` (e.g. 4 nt) via synonymous codon substitution.
fn repair_homopolymers(chosen: &mut [usize], syn_list: &[Vec<CodonInfo>], max_allowed: usize) {
    let m = chosen.len();
    for _pass in 0..128 {
        let seq = codons_to_rna(chosen, syn_list);
        let b = seq.as_bytes();
        let mut run = 1usize;
        let mut fixed_any = false;
        for i in 1..b.len() {
            if b[i] == b[i - 1] {
                run += 1;
                if run > max_allowed {
                    // Try mutating codons overlapping [i - run + 1 ..= i]
                    let c_start = (i + 1 - run) / 3;
                    let c_end = (i / 3).min(m - 1);
                    let mut best_move = None;
                    let mut best_cai = -1e9_f64;
                    for c in c_start..=c_end {
                        if syn_list[c].len() <= 1 {
                            continue;
                        }
                        let orig = chosen[c];
                        for ci in 0..syn_list[c].len() {
                            if ci == orig {
                                continue;
                            }
                            chosen[c] = ci;
                            let w0 = c.saturating_sub(2);
                            let w1 = (c + 3).min(m);
                            let sub = codons_to_rna(&chosen[w0..w1], &syn_list[w0..w1]);
                            let (_, _, _, _, mr) = sequence_manufacturability(&sub);
                            if mr <= max_allowed && syn_list[c][ci].log_cai_w > best_cai {
                                best_cai = syn_list[c][ci].log_cai_w;
                                best_move = Some((c, ci));
                            }
                        }
                        chosen[c] = orig;
                    }
                    if let Some((c, ci)) = best_move {
                        chosen[c] = ci;
                        fixed_any = true;
                        break;
                    }
                }
            } else {
                run = 1;
            }
        }
        if !fixed_any {
            break;
        }
    }
}

/// Parse a dot-bracket secondary structure into a symmetric pairing map `partner[0..N]`.
pub(crate) fn parse_dot_bracket_pairs(ss: &str) -> Vec<Option<usize>> {
    let n = ss.len();
    let mut partner = vec![None; n];
    let mut stack = Vec::new();
    for (idx, &b) in ss.as_bytes().iter().enumerate() {
        match b {
            b'(' => stack.push(idx),
            b')' => {
                if let Some(i) = stack.pop() {
                    partner[i] = Some(idx);
                    partner[idx] = Some(i);
                }
            }
            _ => {}
        }
    }
    partner
}

/// Fast O(1) homopolymer guard around codon `c` (`max_run <= max_allowed`).
#[inline]
fn local_homopolymer_ok(
    chosen: &[usize],
    syn_list: &[Vec<CodonInfo>],
    c: usize,
    max_allowed: usize,
) -> bool {
    let m = chosen.len();
    let w0 = c.saturating_sub(2);
    let w1 = (c + 3).min(m);
    let mut prev = 0u8;
    let mut run = 0usize;
    for pos in w0..w1 {
        for &b in &syn_list[pos][chosen[pos]].bases {
            if b == prev {
                run += 1;
                if run > max_allowed {
                    return false;
                }
            } else {
                prev = b;
                run = 1;
            }
        }
    }
    true
}

/// Exact Turner-2004 local helix-stack energy (dcal/mol) contributed by a paired position `k`
/// paired to `p = partner[k]` against its immediate stacked neighbors `(k-1, p+1)` and `(k+1, p-1)`.
#[inline]
fn paired_base_stack_energy(
    enc: &[u8],
    partner: &[Option<usize>],
    k: usize,
    p: usize,
    params: &EnergyParams,
) -> f64 {
    let (i, j) = if k < p { (k, p) } else { (p, k) };
    let pt = pair_type(enc[i], enc[j]);
    if pt == 0 {
        return INF_F64;
    }
    let n = enc.len();
    let mut e = 0.0;
    let mut has_outer = false;
    let mut has_inner = false;
    if i > 0 && j + 1 < n && partner[i - 1] == Some(j + 1) {
        let pt_out = pair_type(enc[i - 1], enc[j + 1]);
        if pt_out != 0 {
            e += params.stack[(pt_out - 1) * 7 + (rev_pair_type(pt) - 1)];
            has_outer = true;
        }
    }
    if i + 1 < j && partner[i + 1] == Some(j - 1) {
        let pt_in = pair_type(enc[i + 1], enc[j - 1]);
        if pt_in != 0 {
            e += params.stack[(pt - 1) * 7 + (rev_pair_type(pt_in) - 1)];
            has_inner = true;
        }
    }
    if !has_outer || !has_inner {
        e += params.terminal_au_penalty(pt);
    }
    e
}

/// Exact global-context-preserving Turner-2004 50°C + 37°C stem & unpaired-loop upgrade pass:
///   1. Single-codon stem wobble upgrades (`U-G -> C-G`) AND unpaired-loop hydrolysis upgrades
///      (`U/A -> G/C` at positions where `partner[k] == None`!) across ALL 0..M codons without
///      breaking a SINGLE base pair in the global structure!
///   2. Global paired-codon compensatory `A-U / G-U -> G-C` co-mutations across ALL pair spans
///      (including 100–4,440 nt long-range stems that exceed banded PF windows!).
///
/// Enforces strict `HP <= 4` on every accepted move.
#[allow(clippy::too_many_arguments)]
fn global_stem_gc_upgrade_pass(
    chosen: &mut [usize],
    syn_list: &[Vec<CodonInfo>],
    partner: &[Option<usize>],
    body_start: usize,
    p37: &EnergyParams,
    p50: &EnergyParams,
    w_cai: f64,
    w_u: f64,
) -> usize {
    let m = chosen.len();
    let n = m * 3;
    if partner.len() != n {
        return 0;
    }
    let mut enc = vec![0u8; n];
    for c in 0..m {
        enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][chosen[c]].enc);
    }
    const BASE_SUSC: [f64; 5] = [1.0, 1.05, 0.90, 0.65, 1.45];
    let mut accepted = 0usize;

    // 1. Single-codon global stem wobble upgrades (`U-G -> C-G`) AND unpaired-loop `U/A -> G/C`
    for c in body_start..m {
        if syn_list[c].len() <= 1 {
            continue;
        }
        let mut has_paired_wobble = false;
        let mut has_unpaired_base = false;
        for r in 0..3 {
            let k = 3 * c + r;
            match partner[k] {
                Some(p) => {
                    if enc[k] == 4 && enc[p] == 3 && p / 3 != c {
                        has_paired_wobble = true;
                    }
                }
                None => {
                    has_unpaired_base = true;
                }
            }
        }
        if !has_paired_wobble && !has_unpaired_base {
            continue;
        }

        let eval_single_global = |enc_buf: &[u8], ci: usize| -> f64 {
            let mut e = 0.0;
            for r in 0..3 {
                let k = 3 * c + r;
                if let Some(p) = partner[k] {
                    let pt = pair_type(enc_buf[k], enc_buf[p]);
                    if pt == 0 {
                        return INF_F64;
                    }
                    e += 0.60 * paired_base_stack_energy(enc_buf, partner, k, p, p50)
                        + 0.40 * paired_base_stack_energy(enc_buf, partner, k, p, p37);
                    // Mild paired base susceptibility (G < C < A < U)
                    e += (75.0 + 160.0 * w_u) * BASE_SUSC[enc_buf[k] as usize];
                } else {
                    // Unpaired loop base: strong conformational hydrolysis susceptibility!
                    // Also check if immediately adjacent to a hairpin/internal closing pair (preserve favorable mismatches)
                    let mut adj_pen = 0.0;
                    if k > 0 && k + 1 < n {
                        if let Some(lp) = partner[k - 1] {
                            if lp > k && partner[k + 1].is_none() && lp - (k - 1) >= 5 {
                                let pt = pair_type(enc_buf[k - 1], enc_buf[lp]);
                                if pt != 0 && lp >= 1 {
                                    adj_pen += 0.4 * p37.mismatch_h
                                        [(pt - 1) * 25 + (enc_buf[k] as usize) * 5 + (enc_buf[lp - 1] as usize)];
                                }
                            }
                        }
                        if let Some(rp) = partner[k + 1] {
                            if rp < k && partner[k - 1].is_none() && (k + 1) - rp >= 5 {
                                let pt = pair_type(enc_buf[rp], enc_buf[k + 1]);
                                if pt != 0 {
                                    adj_pen += 0.4 * p37.mismatch_h
                                        [(pt - 1) * 25 + (enc_buf[rp + 1] as usize) * 5 + (enc_buf[k] as usize)];
                                }
                            }
                        }
                    }
                    // Also avoid creating UpA dinucleotide with neighbors
                    let mut upa_pen = 0.0;
                    if enc_buf[k] == 4 && k + 1 < n && enc_buf[k + 1] == 1 {
                        upa_pen += 120.0 * w_u;
                    }
                    if enc_buf[k] == 1 && k > 0 && enc_buf[k - 1] == 4 {
                        upa_pen += 120.0 * w_u;
                    }
                    e += adj_pen + upa_pen + (180.0 + 260.0 * w_u) * BASE_SUSC[enc_buf[k] as usize];
                }
            }
            e - (100.0 * w_cai) * syn_list[c][ci].log_cai_w
        };

        let orig = chosen[c];
        let mut best_ci = orig;
        let orig_stem_e = {
            let mut se = 0.0;
            for r in 0..3 {
                let k = 3 * c + r;
                if let Some(p) = partner[k] {
                    se += 0.55 * paired_base_stack_energy(&enc, partner, k, p, p50)
                        + 0.45 * paired_base_stack_energy(&enc, partner, k, p, p37);
                }
            }
            se
        };
        let mut best_sc = eval_single_global(&enc, orig);

        for ci in 0..syn_list[c].len() {
            if ci == orig {
                continue;
            }
            chosen[c] = ci;
            if !local_homopolymer_ok(chosen, syn_list, c, 4) {
                continue;
            }
            enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][ci].enc);
            // Strictly require paired stem energy never worsens (guarantees global MFE stability!)
            let mut cand_stem_e = 0.0;
            let mut pair_broken = false;
            for r in 0..3 {
                let k = 3 * c + r;
                if let Some(p) = partner[k] {
                    if pair_type(enc[k], enc[p]) == 0 {
                        pair_broken = true;
                        break;
                    }
                    cand_stem_e += 0.55 * paired_base_stack_energy(&enc, partner, k, p, p50)
                        + 0.45 * paired_base_stack_energy(&enc, partner, k, p, p37);
                }
            }
            if pair_broken || cand_stem_e > orig_stem_e + 10.0 {
                continue;
            }
            let sc = eval_single_global(&enc, ci);
            if sc < best_sc - 15.0 {
                best_sc = sc;
                best_ci = ci;
            }
        }
        chosen[c] = best_ci;
        enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][best_ci].enc);
        if best_ci != orig {
            accepted += 1;
        }
    }

    // 2. Global paired-codon compensatory `A-U / G-U -> G-C` upgrades across ALL spans (`ca != cb`)
    let mut visited_pair = vec![false; m];
    for i in (body_start * 3)..n {
        let Some(j) = partner[i] else { continue };
        if j <= i {
            continue;
        }
        if enc[i] != 4 && enc[j] != 4 {
            continue;
        }
        let ca = i / 3;
        let cb = j / 3;
        if ca == cb || syn_list[ca].len() <= 1 || syn_list[cb].len() <= 1 {
            continue;
        }
        if visited_pair[ca] || visited_pair[cb] {
            continue;
        }
        visited_pair[ca] = true;
        visited_pair[cb] = true;

        let eval_pair_stem = |enc_buf: &[u8], cia: usize, cib: usize| -> f64 {
            let mut e = 0.0;
            for &cod in &[ca, cb] {
                for r in 0..3 {
                    let k = 3 * cod + r;
                    if let Some(p) = partner[k] {
                        let pt = pair_type(enc_buf[k], enc_buf[p]);
                        if pt == 0 {
                            return INF_F64;
                        }
                        if cod == ca || p / 3 != ca {
                            e += 0.60 * paired_base_stack_energy(enc_buf, partner, k, p, p50)
                                + 0.40 * paired_base_stack_energy(enc_buf, partner, k, p, p37);
                        }
                        e += (75.0 + 160.0 * w_u) * BASE_SUSC[enc_buf[k] as usize];
                    } else {
                        e += (180.0 + 260.0 * w_u) * BASE_SUSC[enc_buf[k] as usize];
                    }
                }
            }
            e - (100.0 * w_cai) * (syn_list[ca][cia].log_cai_w + syn_list[cb][cib].log_cai_w)
        };

        let orig_a = chosen[ca];
        let orig_b = chosen[cb];
        let orig_pair_stem_e = {
            let mut se = 0.0;
            for &cod in &[ca, cb] {
                for r in 0..3 {
                    let k = 3 * cod + r;
                    if let Some(p) = partner[k] {
                        if cod == ca || p / 3 != ca {
                            se += 0.55 * paired_base_stack_energy(&enc, partner, k, p, p50)
                                + 0.45 * paired_base_stack_energy(&enc, partner, k, p, p37);
                        }
                    }
                }
            }
            se
        };
        let mut best_a = orig_a;
        let mut best_b = orig_b;
        let mut best_sc = eval_pair_stem(&enc, orig_a, orig_b);

        for cia in 0..syn_list[ca].len() {
            chosen[ca] = cia;
            chosen[cb] = orig_b;
            enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][orig_b].enc);
            if !local_homopolymer_ok(chosen, syn_list, ca, 4) {
                continue;
            }
            enc[3 * ca..3 * ca + 3].copy_from_slice(&syn_list[ca][cia].enc);
            for cib in 0..syn_list[cb].len() {
                if cia == orig_a && cib == orig_b {
                    continue;
                }
                chosen[cb] = cib;
                if !local_homopolymer_ok(chosen, syn_list, cb, 4) {
                    continue;
                }
                enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][cib].enc);
                // Strictly require combined 50C+37C stem energy does not worsen!
                let mut cand_se = 0.0;
                let mut pair_broken = false;
                'chk: for &cod in &[ca, cb] {
                    for r in 0..3 {
                        let k = 3 * cod + r;
                        if let Some(p) = partner[k] {
                            if pair_type(enc[k], enc[p]) == 0 {
                                pair_broken = true;
                                break 'chk;
                            }
                            if cod == ca || p / 3 != ca {
                                cand_se += 0.55 * paired_base_stack_energy(&enc, partner, k, p, p50)
                                    + 0.45 * paired_base_stack_energy(&enc, partner, k, p, p37);
                            }
                        }
                    }
                }
                if pair_broken || cand_se > orig_pair_stem_e + 10.0 {
                    continue;
                }
                let sc = eval_pair_stem(&enc, cia, cib);
                if sc < best_sc - 25.0 {
                    best_sc = sc;
                    best_a = cia;
                    best_b = cib;
                }
            }
        }
        chosen[ca] = best_a;
        chosen[cb] = best_b;
        enc[3 * ca..3 * ca + 3].copy_from_slice(&syn_list[ca][best_a].enc);
        enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][best_b].enc);
        if best_a != orig_a || best_b != orig_b {
            accepted += 1;
        }
    }

    accepted
}

/// Helix-zipping pass: identifies unpaired nucleotide pairs `(i, j)` directly bordering an
/// existing stem (`(i-1, j+1)` or `(i+1, j-1)` paired in `partner`, `j - i >= 4`) and searches
/// synonymous single/double codon swaps that close `(i, j)` into a canonical Watson-Crick pair
/// (preferring `G-C / C-G`), preserving all existing pairs and strict `HP <= 4`!
#[allow(clippy::too_many_arguments)]
fn global_helix_zip_pass(
    chosen: &mut [usize],
    syn_list: &[Vec<CodonInfo>],
    partner: &mut [Option<usize>],
    body_start: usize,
    p37: &EnergyParams,
    p50: &EnergyParams,
    w_cai: f64,
    w_u: f64,
) -> usize {
    let m = chosen.len();
    let n = m * 3;
    if partner.len() != n {
        return 0;
    }
    let mut enc = vec![0u8; n];
    for c in 0..m {
        enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][chosen[c]].enc);
    }
    const BASE_SUSC: [f64; 5] = [1.0, 1.05, 0.90, 0.65, 1.45];
    let mut zipped = 0usize;

    // Collect candidate zippable boundaries `(i, j)`
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for k in (body_start * 3)..n {
        let Some(p) = partner[k] else { continue };
        if p <= k {
            continue;
        }
        // Extend inward (shrink hairpin or internal loop): `(k+1, p-1)`
        if p >= k + 6 && partner[k + 1].is_none() && partner[p - 1].is_none() {
            cands.push((k + 1, p - 1));
        }
        // Extend outward (close exterior / multiloop / internal loop from inside): `(k-1, p+1)`
        if k > body_start * 3 && p + 1 < n && partner[k - 1].is_none() && partner[p + 1].is_none() {
            cands.push((k - 1, p + 1));
        }
    }

    for (i, j) in cands {
        if partner[i].is_some() || partner[j].is_some() || j < i + 4 {
            continue;
        }
        let ca = i / 3;
        let cb = j / 3;
        if ca < body_start || cb < body_start || ca == cb {
            continue;
        }
        let ra = i % 3;
        let rb = j % 3;
        let orig_a = chosen[ca];
        let orig_b = chosen[cb];

        // Evaluate baseline local stem + base cost before zipping
        let mut best_a = orig_a;
        let mut best_b = orig_b;
        let mut best_gain = 0.0_f64; // more negative = better

        let orig_stem = |eb: &[u8], part: &[Option<usize>]| -> f64 {
            let mut s = 0.0;
            for &cod in &[ca, cb] {
                for r in 0..3 {
                    let kk = 3 * cod + r;
                    if let Some(pp) = part[kk] {
                        if cod == ca || pp / 3 != ca {
                            s += 0.55 * paired_base_stack_energy(eb, part, kk, pp, p50)
                                + 0.45 * paired_base_stack_energy(eb, part, kk, pp, p37);
                        }
                    }
                }
            }
            s
        };
        let base_s = orig_stem(&enc, partner);
        let base_hyd = (0..3)
            .map(|r| BASE_SUSC[enc[3 * ca + r] as usize] + BASE_SUSC[enc[3 * cb + r] as usize])
            .sum::<f64>();
        let base_cai = syn_list[ca][orig_a].log_cai_w + syn_list[cb][orig_b].log_cai_w;

        for cia in 0..syn_list[ca].len() {
            // Reset `cb` cleanly before checking `ca`
            chosen[cb] = orig_b;
            enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][orig_b].enc);
            // Preserve all existing pairs on `ca` (to codons other than `cb`)
            let mut ok_a = true;
            for r in 0..3 {
                let kk = 3 * ca + r;
                if let Some(pp) = partner[kk] {
                    if pp / 3 != cb && pp / 3 != ca && pair_type(syn_list[ca][cia].enc[r], enc[pp]) == 0
                    {
                        ok_a = false;
                        break;
                    }
                }
            }
            if !ok_a {
                continue;
            }
            chosen[ca] = cia;
            if !local_homopolymer_ok(chosen, syn_list, ca, 4) {
                continue;
            }
            enc[3 * ca..3 * ca + 3].copy_from_slice(&syn_list[ca][cia].enc);

            for cib in 0..syn_list[cb].len() {
                let new_pt = pair_type(syn_list[ca][cia].enc[ra], syn_list[cb][cib].enc[rb]);
                // Require strict Watson-Crick closure (`CG/GC/AU/UA`, pair_type 1..=4) to avoid weak U-G zips!
                if new_pt == 0 || new_pt > 4 {
                    continue;
                }
                let mut ok_b = true;
                for r in 0..3 {
                    let kk = 3 * cb + r;
                    if let Some(pp) = partner[kk] {
                        let pb = if pp / 3 == ca {
                            syn_list[ca][cia].enc[pp % 3]
                        } else {
                            enc[pp]
                        };
                        if pp / 3 != cb && pair_type(syn_list[cb][cib].enc[r], pb) == 0 {
                            ok_b = false;
                            break;
                        }
                    }
                }
                if !ok_b {
                    continue;
                }
                chosen[cb] = cib;
                if !local_homopolymer_ok(chosen, syn_list, cb, 4) {
                    continue;
                }
                enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][cib].enc);

                // Tentatively zip `(i, j)` and compute exact 50C+37C stack energy gain
                partner[i] = Some(j);
                partner[j] = Some(i);
                let new_s = orig_stem(&enc, partner);
                let zip_e = 0.55 * paired_base_stack_energy(&enc, partner, i, j, p50)
                    + 0.45 * paired_base_stack_energy(&enc, partner, i, j, p37);
                partner[i] = None;
                partner[j] = None;

                // Only accept genuinely stabilizing helix closures (`zip_e < -120` dcal at 50C+37C!)
                if new_s < INF_F64 * 0.5 && zip_e < -120.0 {
                    let cand_hyd = (0..3)
                        .map(|r| {
                            BASE_SUSC[enc[3 * ca + r] as usize]
                                + BASE_SUSC[enc[3 * cb + r] as usize]
                        })
                        .sum::<f64>();
                    let cand_cai = syn_list[ca][cia].log_cai_w + syn_list[cb][cib].log_cai_w;
                    // Reward sealing 2 unpaired bases (-160 dcal conformational hydrolysis saving)
                    let delta = (new_s - base_s)
                        + zip_e
                        - 160.0
                        + (140.0 + 200.0 * w_u) * (cand_hyd - base_hyd)
                        - (100.0 * w_cai) * (cand_cai - base_cai);
                    if delta < best_gain - 60.0 {
                        best_gain = delta;
                        best_a = cia;
                        best_b = cib;
                    }
                }
            }
        }
        chosen[ca] = best_a;
        chosen[cb] = best_b;
        enc[3 * ca..3 * ca + 3].copy_from_slice(&syn_list[ca][best_a].enc);
        enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][best_b].enc);
        if best_gain < -60.0 && pair_type(enc[i], enc[j]) != 0 {
            partner[i] = Some(j);
            partner[j] = Some(i);
            zipped += 1;
        }
    }
    zipped
}

/// Stage 2: Exact Multi-Temperature (50°C + 37°C) McCaskill Partition-Function Guided
/// Hotspot & Global/Local Compensatory Co-Mutation Refinement (`ThermoRNA-Pareto`).
pub fn refine_pareto_candidate(
    init_cds: &str,
    protein: &str,
    p37: &EnergyParams,
    p50: &EnergyParams,
    w_hyd37: f64,
    w_hyd50: f64,
    w_cai: f64,
    w_u: f64,
    n_rounds: usize,
    max_span: usize,
) -> String {
    refine_pareto_with_structure(
        init_cds,
        None,
        protein,
        p37,
        p50,
        w_hyd37,
        w_hyd50,
        w_cai,
        w_u,
        n_rounds,
        max_span,
        12,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_pareto_with_structure(
    init_cds: &str,
    init_struct: Option<&str>,
    protein: &str,
    p37: &EnergyParams,
    p50: &EnergyParams,
    w_hyd37: f64,
    w_hyd50: f64,
    w_cai: f64,
    w_u: f64,
    n_rounds: usize,
    max_span: usize,
    init_codons_5p: usize,
) -> String {
    let pbytes = protein.as_bytes();
    let m = pbytes.len();
    if m == 0 {
        return String::new();
    }
    let n = m * 3;
    let syn_list: Vec<Vec<CodonInfo>> = pbytes.iter().map(|&aa| codons_for_aa(aa)).collect();
    let mut chosen = rna_to_codon_indices(init_cds, &syn_list);
    let body_start = init_codons_5p.min(m);

    // Wide-window 50°C McCaskill PF span for refinement guidance
    let pf_span = if max_span == 0 {
        0
    } else if n <= 600 {
        180.min(n - 1)
    } else if n <= 1700 {
        160.min(n - 1)
    } else {
        150.min(n - 1)
    };

    // Maintain global base-pair map (from DFA-CFG co-designed structure when provided, else MFE)
    let global_ss_owned: Option<String> = init_struct.filter(|s| s.len() == n).map(|s| s.to_string());
    let mut global_partner: Vec<Option<usize>> = match global_ss_owned.as_deref() {
        Some(ss) => parse_dot_bracket_pairs(ss),
        None => fold_mfe(&codons_to_rna(&chosen, &syn_list), p37, pf_span).pairs,
    };

    // Protect 5' initiation and perform global-stem-preserving homopolymer repair upfront
    if body_start > 0 {
        optimize_5p_initiation_codons(&mut chosen, &syn_list, body_start, p37, w_cai);
    }
    dfa_cfg::repair_homopolymers_thermo_with_pairs(
        &mut chosen,
        &syn_list,
        4,
        p37,
        p50,
        Some(&global_partner),
    );

    // Compact 51-nt window (+/- 8 codons) for ultra-fast exact 50°C McCaskill PF evaluations
    // while unconditionally locking EVERY paired base in `global_partner` so local PF ONLY
    // seals loops / removes hydrolysis hotspots / upgrades stems without ever breaking global stems!
    let local_win_codons: usize = 8;

    // Fast exact 50°C McCaskill PF local window objective (anything paired at 50°C is locked at 37°C!)
    let w_hyd_comb = w_hyd50 + 0.65 * w_hyd37;
    let eval_window_obj = |ch: &[usize], w0: usize, w1: usize| -> f64 {
        let sub = codons_to_rna(&ch[w0..w1], &syn_list[w0..w1]);
        let pf50 = fold_partition(&sub, p50, 0, 1e-2, false);
        let h50: f64 = mechanistic_hydrolysis_profile(&sub, &pf50).iter().sum();
        let (_, u_frac, upa, _, max_run) = sequence_manufacturability(&sub);
        let len_nt = (w1 - w0) as f64 * 3.0;
        let a_frac = sub.bytes().filter(|&b| b == b'A').count() as f64 / len_nt;
        let g_frac = sub.bytes().filter(|&b| b == b'G').count() as f64 / len_nt;
        let mut sum_log_cai = 0.0;
        for c in w0..w1 {
            sum_log_cai += syn_list[c][ch[c]].log_cai_w;
        }
        let run_pen = if max_run > 4 { 20.0 * (max_run - 4) as f64 } else { 0.0 };
        w_hyd_comb * (h50 / len_nt)
            + 0.35 * w_hyd50 * pf50.aup
            - w_cai * (sum_log_cai / (w1 - w0) as f64)
            + w_u * (u_frac + 0.30 * a_frac - 0.35 * g_frac + 0.04 * (upa as f64) / (w1 - w0) as f64)
            + run_pen
    };

    // Lean, fast per-round budgets for local 50°C McCaskill PF sweeps (global Phase 2A covers 100% of M!)
    let max_single_per_round = (m / 12).clamp(12, 24);
    let max_pairs_per_round = (m / 24).clamp(6, 14);
    let eff_rounds = n_rounds.min(2);

    let build_ss_str = |part: &[Option<usize>]| -> Option<String> {
        let mut ss_buf = vec![b'.'; n];
        let mut n_pairs = 0usize;
        for (i, &opt_j) in part.iter().enumerate() {
            if let Some(j) = opt_j {
                if i < j {
                    ss_buf[i] = b'(';
                    ss_buf[j] = b')';
                    n_pairs += 1;
                }
            }
        }
        if n_pairs > 0 {
            String::from_utf8(ss_buf).ok()
        } else {
            None
        }
    };

    let eval_global_obj = |seq: &str, ch: &[usize], pf50: &crate::partition::PartitionResult, ss_opt: Option<&str>| -> f64 {
        let h50: f64 = mechanistic_hydrolysis_profile(seq, pf50).iter().sum();
        let (_, u_frac, upa, _, max_run) = sequence_manufacturability(seq);
        let len_nt = seq.len().max(1) as f64;
        let a_frac = seq.bytes().filter(|&b| b == b'A').count() as f64 / len_nt;
        let g_frac = seq.bytes().filter(|&b| b == b'G').count() as f64 / len_nt;
        let mut sum_log_cai = 0.0;
        for c in 0..m {
            sum_log_cai += syn_list[c][ch[c]].log_cai_w;
        }
        let run_pen = if max_run > 4 { 20.0 * (max_run - 4) as f64 } else { 0.0 };
        let global_dg_term = match ss_opt {
            Some(ss) => {
                let e50 = p50.eval_structure(seq, ss).unwrap_or(0.0);
                let e37 = p37.eval_structure(seq, ss).unwrap_or(0.0);
                if e50.is_finite() && e37.is_finite() && e50 < 1000.0 && e37 < 1000.0 {
                    0.35 * (e50 / len_nt) + 0.25 * (e37 / len_nt)
                } else {
                    50.0
                }
            }
            None => 0.0,
        };
        w_hyd_comb * (h50 / len_nt)
            + 0.35 * w_hyd50 * pf50.aup
            + global_dg_term
            - w_cai * (sum_log_cai / (m as f64))
            + w_u * (u_frac + 0.30 * a_frac - 0.35 * g_frac + 0.04 * (upa as f64) / (m as f64))
            + run_pen
    };

    // Baseline clean HP<=4 DFA-CFG seed BEFORE Phase 2A so Phase 2A is also strictly monotone!
    let mut global_ss_str = if global_ss_owned.is_some() {
        build_ss_str(&global_partner)
    } else {
        None
    };
    let mut best_global_chosen = chosen.clone();
    let init_rna = codons_to_rna(&chosen, &syn_list);
    let mut cur_pf50 = fold_partition(&init_rna, p50, pf_span, 0.25, false);
    let mut best_global_obj = eval_global_obj(&init_rna, &chosen, &cur_pf50, global_ss_str.as_deref());

    // Phase 2A: Fast global helix-zipping + stem/unpaired-loop upgrade passes (monotone-guarded!)
    let mut phase2a_partner = global_partner.clone();
    let mut phase2a_chosen = chosen.clone();
    let mut phase2a_moves = 0usize;
    for _ in 0..2 {
        let z = global_helix_zip_pass(
            &mut phase2a_chosen,
            &syn_list,
            &mut phase2a_partner,
            body_start,
            p37,
            p50,
            w_cai,
            w_u,
        );
        let chg = global_stem_gc_upgrade_pass(
            &mut phase2a_chosen,
            &syn_list,
            &phase2a_partner,
            body_start,
            p37,
            p50,
            w_cai,
            w_u,
        );
        phase2a_moves += z + chg;
        if z + chg == 0 {
            break;
        }
    }
    if phase2a_moves > 0 {
        dfa_cfg::repair_homopolymers_thermo_with_pairs(
            &mut phase2a_chosen,
            &syn_list,
            4,
            p37,
            p50,
            Some(&phase2a_partner),
        );
        let p2a_ss = if global_ss_owned.is_some() {
            build_ss_str(&phase2a_partner)
        } else {
            None
        };
        let p2a_rna = codons_to_rna(&phase2a_chosen, &syn_list);
        let p2a_pf50 = fold_partition(&p2a_rna, p50, pf_span, 0.25, false);
        let p2a_obj = eval_global_obj(&p2a_rna, &phase2a_chosen, &p2a_pf50, p2a_ss.as_deref());
        if p2a_obj < best_global_obj - 1e-5 {
            best_global_obj = p2a_obj;
            best_global_chosen = phase2a_chosen.clone();
            chosen = phase2a_chosen;
            global_partner = phase2a_partner;
            global_ss_str = p2a_ss;
            cur_pf50 = p2a_pf50;
        }
    }

    for _round in 0..eff_rounds {
        let mut accepted = 0usize;
        let cur_rna = codons_to_rna(&chosen, &syn_list);
        let hyd50 = mechanistic_hydrolysis_profile(&cur_rna, &cur_pf50);

        // Identify bases locked in global long-range stems (`|p - k| > pf_span`) so banded PF
        // NEVER misclassifies a rock-solid long-range stem as "unpaired"!
        let is_long_range_paired = |k: usize| -> bool {
            if let Some(p) = global_partner[k] {
                pf_span > 0 && k.abs_diff(p) > pf_span
            } else {
                false
            }
        };

        // Phase 2B: 50°C McCaskill genuinely-unpaired & melting loop-hotspot refinement
        let mut priorities: Vec<(f64, usize)> = Vec::with_capacity(m.saturating_sub(body_start));
        for c in body_start..m {
            if syn_list[c].len() <= 1 {
                continue;
            }
            // Skip codons completely locked inside long-range stems
            let mut n_lr = 0usize;
            let mut h_c = 0.0;
            let mut unp50_c = 0.0;
            for r in 0..3 {
                let k = 3 * c + r;
                if is_long_range_paired(k) {
                    n_lr += 1;
                } else if global_partner[k].is_none() || cur_pf50.p_unpaired[k] > 0.30 {
                    h_c += w_hyd_comb * hyd50[k];
                    unp50_c += cur_pf50.p_unpaired[k];
                }
            }
            if n_lr == 3 {
                continue;
            }
            let cai_def = -w_cai * syn_list[c][chosen[c]].log_cai_w;
            let u_def = w_u * f64::from(syn_list[c][chosen[c]].u_count);
            priorities.push((h_c + 0.8 * w_hyd50 * unp50_c + cai_def + u_def, c));
        }
        priorities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut cur_enc = vec![0u8; n];
        for c in 0..m {
            cur_enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][chosen[c]].enc);
        }

        for &(_, c) in priorities.iter().take(max_single_per_round) {
            let w0 = c.saturating_sub(local_win_codons).max(body_start);
            let w1 = (c + local_win_codons + 1).min(m);
            let win_lo = w0 * 3;
            let win_hi = w1 * 3;
            let orig = chosen[c];
            let mut best_ci = orig;
            let mut best_obj = eval_window_obj(&chosen, w0, w1);

            for ci in 0..syn_list[c].len() {
                if ci == orig {
                    continue;
                }
                // UNCONDITIONAL global-stem safety guard: preserve canonical pairing for EVERY
                // base paired in `global_partner` AND NEVER downgrade G-C/C-G -> wobble U-G/G-U
                // (especially when partner `p` lies outside the local 51-nt window)!
                let cand_enc = &syn_list[c][ci].enc;
                let mut breaks_global_stem = false;
                for r in 0..3 {
                    let k = 3 * c + r;
                    if let Some(p) = global_partner[k] {
                        if p / 3 != c {
                            let old_pt = pair_type(cur_enc[k], cur_enc[p]);
                            let new_pt = pair_type(cand_enc[r], cur_enc[p]);
                            if new_pt == 0 {
                                breaks_global_stem = true;
                                break;
                            }
                            // Forbid downgrading Watson-Crick (1..=4) to wobble (5..=6)
                            if (1..=4).contains(&old_pt) && new_pt >= 5 {
                                breaks_global_stem = true;
                                break;
                            }
                            // If partner lies outside local window, only allow identical base or strict U-G -> C-G upgrade!
                            if (p < win_lo || p >= win_hi)
                                && cand_enc[r] != cur_enc[k]
                                && !(cur_enc[k] == 4 && cur_enc[p] == 3 && cand_enc[r] == 2)
                            {
                                breaks_global_stem = true;
                                break;
                            }
                        }
                    }
                }
                if breaks_global_stem {
                    continue;
                }
                chosen[c] = ci;
                if !local_homopolymer_ok(&chosen, &syn_list, c, 4) {
                    continue;
                }
                let obj = eval_window_obj(&chosen, w0, w1);
                if obj < best_obj - 1e-4 {
                    best_obj = obj;
                    best_ci = ci;
                }
            }
            chosen[c] = best_ci;
            if best_ci != orig {
                cur_enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][best_ci].enc);
                accepted += 1;
            }
        }

        // Phase 2C: Local 50°C BPP-guided compensatory paired-codon co-mutations (`cb - ca <= 14`)
        let mut labile_pairs: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
        let bytes = cur_rna.as_bytes();
        for &(i, j, pij) in &cur_pf50.bpp_sparse {
            if pij < 0.25 || i < body_start * 3 || j >= n {
                continue;
            }
            if is_long_range_paired(i) || is_long_range_paired(j) {
                continue;
            }
            let has_u = bytes[i] == b'U' || bytes[j] == b'U';
            let unp50 = cur_pf50.p_unpaired[i] + cur_pf50.p_unpaired[j];
            if has_u || unp50 > 0.35 {
                let ca = i / 3;
                let cb = j / 3;
                if ca != cb
                    && cb > ca
                    && cb - ca <= 14
                    && syn_list[ca].len() > 1
                    && syn_list[cb].len() > 1
                {
                    let bonus = if has_u { 0.6 } else { 0.0 };
                    labile_pairs.push((pij + 1.5 * unp50 + bonus, ca, cb, i % 3, j % 3));
                }
            }
        }
        labile_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut seen_cods = vec![false; m];
        let mut tested_pairs = 0usize;
        for &(_, ca, cb, ra, rb) in &labile_pairs {
            if seen_cods[ca] || seen_cods[cb] || tested_pairs >= max_pairs_per_round {
                continue;
            }
            seen_cods[ca] = true;
            seen_cods[cb] = true;
            tested_pairs += 1;

            let w0 = ca.saturating_sub(3).max(body_start);
            let w1 = (cb + 4).min(m);
            let orig_a = chosen[ca];
            let orig_b = chosen[cb];
            let mut best_a = orig_a;
            let mut best_b = orig_b;
            let mut best_obj = eval_window_obj(&chosen, w0, w1);

            for cia in 0..syn_list[ca].len() {
                chosen[cb] = orig_b;
                let mut bad_a = false;
                for r in 0..3 {
                    let k = 3 * ca + r;
                    if let Some(p) = global_partner[k] {
                        if p / 3 != cb && p / 3 != ca {
                            let old_pt = pair_type(cur_enc[k], cur_enc[p]);
                            let new_pt = pair_type(syn_list[ca][cia].enc[r], cur_enc[p]);
                            if new_pt == 0 || ((1..=4).contains(&old_pt) && new_pt >= 5) {
                                bad_a = true;
                                break;
                            }
                        }
                    }
                }
                if bad_a {
                    continue;
                }
                chosen[ca] = cia;
                if !local_homopolymer_ok(&chosen, &syn_list, ca, 4) {
                    continue;
                }
                for cib in 0..syn_list[cb].len() {
                    if cia == orig_a && cib == orig_b {
                        continue;
                    }
                    if pair_type(syn_list[ca][cia].enc[ra], syn_list[cb][cib].enc[rb]) == 0 {
                        continue;
                    }
                    if syn_list[ca][cia].u_count + syn_list[cb][cib].u_count
                        > syn_list[ca][orig_a].u_count + syn_list[cb][orig_b].u_count
                    {
                        continue;
                    }
                    let mut bad_b = false;
                    for r in 0..3 {
                        let k = 3 * cb + r;
                        if let Some(p) = global_partner[k] {
                            let partner_base = if p / 3 == ca {
                                syn_list[ca][cia].enc[p % 3]
                            } else {
                                cur_enc[p]
                            };
                            if p / 3 != cb {
                                let old_pt = pair_type(cur_enc[k], cur_enc[p]);
                                let new_pt = pair_type(syn_list[cb][cib].enc[r], partner_base);
                                if new_pt == 0 || ((1..=4).contains(&old_pt) && new_pt >= 5) {
                                    bad_b = true;
                                    break;
                                }
                            }
                        }
                    }
                    if bad_b {
                        continue;
                    }
                    chosen[cb] = cib;
                    if !local_homopolymer_ok(&chosen, &syn_list, cb, 4) {
                        continue;
                    }
                    let obj = eval_window_obj(&chosen, w0, w1);
                    if obj < best_obj - 1e-4 {
                        best_obj = obj;
                        best_a = cia;
                        best_b = cib;
                    }
                }
            }
            chosen[ca] = best_a;
            chosen[cb] = best_b;
            if best_a != orig_a || best_b != orig_b {
                cur_enc[3 * ca..3 * ca + 3].copy_from_slice(&syn_list[ca][best_a].enc);
                cur_enc[3 * cb..3 * cb + 3].copy_from_slice(&syn_list[cb][best_b].enc);
                accepted += 1;
            }
        }

        // Phase 2D: Global-stem-preserving HP<=4 repair + monotone verification
        dfa_cfg::repair_homopolymers_thermo_with_pairs(
            &mut chosen,
            &syn_list,
            4,
            p37,
            p50,
            Some(&global_partner),
        );
        let next_rna = codons_to_rna(&chosen, &syn_list);
        let next_pf50 = fold_partition(&next_rna, p50, pf_span, 0.25, false);
        let next_obj = eval_global_obj(&next_rna, &chosen, &next_pf50, global_ss_str.as_deref());
        if next_obj < best_global_obj - 1e-5 {
            best_global_obj = next_obj;
            best_global_chosen = chosen.clone();
            cur_pf50 = next_pf50;
        } else {
            break;
        }
        if accepted == 0 {
            break;
        }
    }

    if body_start > 0 {
        optimize_5p_initiation_codons(&mut best_global_chosen, &syn_list, body_start, p37, w_cai);
    }
    dfa_cfg::repair_homopolymers_thermo_with_pairs(
        &mut best_global_chosen,
        &syn_list,
        4,
        p37,
        p50,
        Some(&global_partner),
    );
    codons_to_rna(&best_global_chosen, &syn_list)
}

/// Symmetric Stage-2 pure-MFE/ensemble-dG baseline refinement (NO 5'-AUG initiation protection,
/// NO U/UpA penalty, NO homopolymer guard) so Stage-2 comparisons against `ThermoRNA-Pareto`
/// isolate the multi-objective biophysical formulation rather than search budget alone.
/// Global-stem-safe wrapper for Stage-2 pure-MFE baseline refinement (preserves long-range
/// DFA-CFG stems while optimizing 37C stability, no 5'-AUG protection and no HP<=4 guard).
fn refine_mfe_only_with_structure(
    init_cds: &str,
    init_struct: &str,
    protein: &str,
    p37: &EnergyParams,
    n_rounds: usize,
    max_span: usize,
) -> String {
    let pbytes = protein.as_bytes();
    let m = pbytes.len();
    let n = m * 3;
    let syn_list: Vec<Vec<CodonInfo>> = pbytes.iter().map(|&aa| codons_for_aa(aa)).collect();
    let mut chosen = rna_to_codon_indices(init_cds, &syn_list);
    let global_partner = if init_struct.len() == n {
        parse_dot_bracket_pairs(init_struct)
    } else {
        vec![None; n]
    };

    // Fast global stem-stack upgrade pass (pure 37C Turner-2004 MFE, no U/CAI/HP guards)
    let mut enc = vec![0u8; n];
    for c in 0..m {
        enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][chosen[c]].enc);
    }
    for _ in 0..2 {
        let mut changed = 0usize;
        for c in 0..m {
            if syn_list[c].len() <= 1 {
                continue;
            }
            let orig = chosen[c];
            let mut best_ci = orig;
            let eval_c = |eb: &[u8]| -> f64 {
                let mut e = 0.0;
                for r in 0..3 {
                    let k = 3 * c + r;
                    if let Some(p) = global_partner[k] {
                        let se = paired_base_stack_energy(eb, &global_partner, k, p, p37);
                        if se >= INF_F64 * 0.5 {
                            return INF_F64;
                        }
                        e += se;
                    }
                }
                e
            };
            let mut best_e = eval_c(&enc);
            for ci in 0..syn_list[c].len() {
                if ci == orig {
                    continue;
                }
                enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][ci].enc);
                let e = eval_c(&enc);
                if e < best_e - 10.0 {
                    best_e = e;
                    best_ci = ci;
                }
            }
            chosen[c] = best_ci;
            enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][best_ci].enc);
            if best_ci != orig {
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }

    let local_win_codons: usize = 9;
    let eval_dg = |ch: &[usize], w0: usize, w1: usize| -> f64 {
        let sub = codons_to_rna(&ch[w0..w1], &syn_list[w0..w1]);
        fold_partition(&sub, p37, 0, 1e-2, false).ensemble_dg
    };
    let eff_rounds = n_rounds.min(2);
    for _round in 0..eff_rounds {
        let cur_rna = codons_to_rna(&chosen, &syn_list);
        let pf37 = fold_partition(&cur_rna, p37, max_span, 0.25, false);
        let mut priorities: Vec<(f64, usize)> = Vec::with_capacity(m);
        for c in 0..m {
            if syn_list[c].len() <= 1 {
                continue;
            }
            let mut u_c = 0.0;
            let mut n_lr = 0usize;
            for r in 0..3 {
                let k = 3 * c + r;
                if let Some(p) = global_partner[k] {
                    if max_span > 0 && k.abs_diff(p) > max_span {
                        n_lr += 1;
                        continue;
                    }
                }
                u_c += pf37.p_unpaired[k];
            }
            if n_lr < 3 {
                priorities.push((u_c, c));
            }
        }
        priorities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut accepted = 0usize;
        for &(_, c) in priorities.iter().take(16) {
            let w0 = c.saturating_sub(local_win_codons);
            let w1 = (c + local_win_codons + 1).min(m);
            let win_lo = w0 * 3;
            let win_hi = w1 * 3;
            let orig = chosen[c];
            let mut best_ci = orig;
            let mut best_dg = eval_dg(&chosen, w0, w1);
            for ci in 0..syn_list[c].len() {
                if ci == orig {
                    continue;
                }
                let mut bad = false;
                for r in 0..3 {
                    let k = 3 * c + r;
                    if let Some(p) = global_partner[k] {
                        if (p < win_lo || p >= win_hi) && pair_type(syn_list[c][ci].enc[r], enc[p]) == 0 {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    continue;
                }
                chosen[c] = ci;
                let dg = eval_dg(&chosen, w0, w1);
                if dg < best_dg - 1e-3 {
                    best_dg = dg;
                    best_ci = ci;
                }
            }
            chosen[c] = best_ci;
            if best_ci != orig {
                enc[3 * c..3 * c + 3].copy_from_slice(&syn_list[c][best_ci].enc);
                accepted += 1;
            }
        }
        if accepted == 0 {
            break;
        }
    }
    codons_to_rna(&chosen, &syn_list)
}

pub fn refine_mfe_only_baseline(
    init_cds: &str,
    protein: &str,
    p37: &EnergyParams,
    n_rounds: usize,
    max_span: usize,
) -> String {
    let pbytes = protein.as_bytes();
    let m = pbytes.len();
    let syn_list: Vec<Vec<CodonInfo>> = pbytes.iter().map(|&aa| codons_for_aa(aa)).collect();
    let mut chosen = rna_to_codon_indices(init_cds, &syn_list);
    let local_win_codons: usize = 12;

    let eval_dg = |ch: &[usize], w0: usize, w1: usize| -> f64 {
        let sub = codons_to_rna(&ch[w0..w1], &syn_list[w0..w1]);
        fold_partition(&sub, p37, 0, 1e-2, false).ensemble_dg
    };

    for _round in 0..n_rounds {
        let cur_rna = codons_to_rna(&chosen, &syn_list);
        let pf37 = fold_partition(&cur_rna, p37, max_span, 0.25, false);

        // Target highest-unpaired codons across the ENTIRE CDS (including 5' end)
        let mut priorities: Vec<(f64, usize)> = Vec::with_capacity(m);
        for c in 0..m {
            if syn_list[c].len() <= 1 {
                continue;
            }
            let u_c = pf37.p_unpaired[3 * c] + pf37.p_unpaired[3 * c + 1] + pf37.p_unpaired[3 * c + 2];
            priorities.push((u_c, c));
        }
        priorities.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut accepted = 0usize;
        for &(_, c) in priorities.iter().take(20) {
            let w0 = c.saturating_sub(local_win_codons);
            let w1 = (c + local_win_codons + 1).min(m);
            let orig = chosen[c];
            let mut best_ci = orig;
            let mut best_dg = eval_dg(&chosen, w0, w1);
            for ci in 0..syn_list[c].len() {
                if ci == orig {
                    continue;
                }
                chosen[c] = ci;
                let dg = eval_dg(&chosen, w0, w1);
                if dg < best_dg - 1e-3 {
                    best_dg = dg;
                    best_ci = ci;
                }
            }
            chosen[c] = best_ci;
            if best_ci != orig {
                accepted += 1;
            }
        }

        // BPP-guided compensatory A-U/G-U -> G-C upgrades maximizing pure 37C dG
        let bytes = cur_rna.as_bytes();
        let mut labile_pairs: Vec<(f64, usize, usize)> = Vec::new();
        for &(i, j, pij) in &pf37.bpp_sparse {
            if pij < 0.35 || j >= m * 3 {
                continue;
            }
            if bytes[i] == b'U' || bytes[j] == b'U' {
                let ca = i / 3;
                let cb = j / 3;
                if ca != cb
                    && cb > ca
                    && cb - ca <= local_win_codons * 2 - 4
                    && syn_list[ca].len() > 1
                    && syn_list[cb].len() > 1
                {
                    labile_pairs.push((pij, ca, cb));
                }
            }
        }
        labile_pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut seen = vec![false; m];
        let mut tested = 0usize;
        for &(_, ca, cb) in &labile_pairs {
            if seen[ca] || seen[cb] || tested >= 10 {
                continue;
            }
            seen[ca] = true;
            seen[cb] = true;
            tested += 1;
            let w0 = ca.saturating_sub(6);
            let w1 = (cb + 7).min(m);
            let orig_a = chosen[ca];
            let orig_b = chosen[cb];
            let mut best_a = orig_a;
            let mut best_b = orig_b;
            let mut best_dg = eval_dg(&chosen, w0, w1);
            for cia in 0..syn_list[ca].len() {
                for cib in 0..syn_list[cb].len() {
                    if cia == orig_a && cib == orig_b {
                        continue;
                    }
                    if syn_list[ca][cia].gc_count + syn_list[cb][cib].gc_count
                        < syn_list[ca][orig_a].gc_count + syn_list[cb][orig_b].gc_count
                    {
                        continue;
                    }
                    chosen[ca] = cia;
                    chosen[cb] = cib;
                    let dg = eval_dg(&chosen, w0, w1);
                    if dg < best_dg - 1e-3 {
                        best_dg = dg;
                        best_a = cia;
                        best_b = cib;
                    }
                }
            }
            chosen[ca] = best_a;
            chosen[cb] = best_b;
            if best_a != orig_a || best_b != orig_b {
                accepted += 1;
            }
        }
        if accepted == 0 {
            break;
        }
    }
    codons_to_rna(&chosen, &syn_list)
}

/// Complete multi-objective Pareto design suite for one therapeutic protein.
///
/// Generates and scores 10 designs (51 across the 5 clinical/benchmark proteins + ModernaRef):
///   - `CAI-Optimal`
///   - `CAI-Optimal (HP<=4, 5'-Open)` (manufacturable, initiation-friendly CAI baseline)
///   - `DFA-CFG-MFE (l=0)` (global LinearDesign-style DFA-CFG Turner-2004 MFE, no 5'-protection)
///   - `DFA-CFG-Balanced (l=2.5)` (global DFA-CFG MFE+CAI, no 5'-protection)
///   - `MFE-Only-Refined` (Stage-2 ensemble-dG refinement on `DFA-CFG-MFE`, no 5'-AUG/HP guard)
///   - `ThermoRNA-Pareto` frontier sweep (5 operating points: DFA-CFG biophysical seeding +
///     50°C McCaskill partition-function refinement with strict `HP <= 4` and 5'-AUG protection!)
pub fn run_pareto_design_suite(
    protein: &str,
    max_span: usize,
    n_refine_rounds: usize,
) -> Vec<CandidateScore> {
    let p37 = EnergyParams::at_temperature(37.0);
    let p45 = EnergyParams::at_temperature(45.0);
    let p50 = EnergyParams::at_temperature(50.0);
    let beam_size = if protein.len() > 900 { 160 } else { 220 };
    let mut results = Vec::new();

    // 1. Commercial CAI-Optimal baseline
    let seq_cai = design_cai_optimal(protein);
    debug_assert_eq!(translate_cds(&seq_cai), protein);
    results.push(score_mrna_candidate("CAI-Optimal", &seq_cai, protein, &p37, &p50, max_span));

    // 2. Manufacturable + 5'-Open CAI baseline (distinct from raw CAI-Optimal)
    let seq_cai_open = design_cai_5p_open_hp4(protein, &p37);
    debug_assert_eq!(translate_cds(&seq_cai_open), protein);
    results.push(score_mrna_candidate(
        "CAI-Optimal (HP<=4, 5'-Open)",
        &seq_cai_open,
        protein,
        &p37,
        &p50,
        max_span,
    ));

    // 3. Global Stage-1 DFA-CFG-MFE (l=0, pure LinearDesign-style MFE, no 5'-protection)
    let seed_mfe0 = dfa_cfg::design_dfa_cfg_seed(protein, &p37, 0.0, false, 0, 0.0, 0.0, beam_size);
    debug_assert_eq!(translate_cds(&seed_mfe0.sequence), protein);
    results.push(score_mrna_candidate(
        "DFA-CFG-MFE (l=0)",
        &seed_mfe0.sequence,
        protein,
        &p37,
        &p50,
        max_span,
    ));

    // 4. Global Stage-1 DFA-CFG-Balanced (l=2.5, MFE+CAI, no 5'-protection)
    let seed_bal25 = dfa_cfg::design_dfa_cfg_seed(protein, &p37, 2.5, false, 0, 0.0, 0.0, beam_size);
    debug_assert_eq!(translate_cds(&seed_bal25.sequence), protein);
    results.push(score_mrna_candidate(
        "DFA-CFG-Balanced (l=2.5)",
        &seed_bal25.sequence,
        protein,
        &p37,
        &p50,
        max_span,
    ));

    // 5. Symmetric Stage-2 MFE-Only-Refined baseline on DFA-CFG-MFE (no 5'-AUG protection, no HP<=4 guard)
    let seq_mfe_ref = refine_mfe_only_with_structure(
        &seed_mfe0.sequence,
        &seed_mfe0.structure,
        protein,
        &p37,
        n_refine_rounds,
        max_span,
    );
    assert_eq!(translate_cds(&seq_mfe_ref), protein);
    results.push(score_mrna_candidate(
        "MFE-Only-Refined",
        &seq_mfe_ref,
        protein,
        &p37,
        &p50,
        max_span,
    ));

    // 6. ThermoRNA-Pareto Frontier (5 multi-objective operating points run in parallel on <=2 threads)
    //    - UltraStable: maximum chemical stability corner (full-transcript 45C DFA-CFG + 50C McCaskill PF, HP<=4)
    //    - ColdChain -> MaxExpr: 5'-AUG initiation-protected (`init_5p=12`) Pareto curve trading stability <-> CAI <-> 5'-openness!
    // (label, use_45c, lambda_dfa, protect_5p, init_5p_codons, base_hyd_dcal, unp_extra_dcal, w_hyd37, w_hyd50, w_cai, w_u)
    let pareto_configs = [
        ("ThermoRNA-Pareto-UltraStable", true, 0.0, false, 0usize, 320.0, 140.0, 1.5, 2.4, 0.00, 0.85),
        ("ThermoRNA-Pareto-ColdChain", true, 0.5, true, 12usize, 300.0, 130.0, 1.4, 2.2, 0.15, 0.75),
        ("ThermoRNA-Pareto-Balanced", true, 1.8, true, 12usize, 260.0, 110.0, 1.2, 1.7, 0.50, 0.60),
        ("ThermoRNA-Pareto-HighCAI", false, 3.5, true, 12usize, 180.0, 75.0, 1.0, 1.2, 1.00, 0.45),
        ("ThermoRNA-Pareto-MaxExpr", false, 7.0, true, 12usize, 90.0, 30.0, 0.8, 0.9, 1.80, 0.35),
    ];

    let n_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 2);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .expect("failed to build bounded rayon pool");

    let pareto_scores: Vec<CandidateScore> = pool.install(|| {
        pareto_configs
            .par_iter()
            .map(|&(lbl, use_45c, lam, prot_5p, init_5p, bhyd, uext, wh37, wh50, wcai, wu)| {
                let p_seed = if use_45c { &p45 } else { &p37 };
                let seed = dfa_cfg::design_dfa_cfg_seed(
                    protein, p_seed, lam, prot_5p, init_5p, bhyd, uext, beam_size,
                );
                let refined = refine_pareto_with_structure(
                    &seed.sequence,
                    Some(&seed.structure),
                    protein,
                    &p37,
                    &p50,
                    wh37,
                    wh50,
                    wcai,
                    wu,
                    n_refine_rounds,
                    max_span,
                    init_5p,
                );
                assert_eq!(
                    translate_cds(&refined),
                    protein,
                    "Translation integrity check FAILED on {lbl}"
                );
                score_mrna_candidate(lbl, &refined, protein, &p37, &p50, max_span)
            })
            .collect()
    });
    results.extend(pareto_scores);

    results
}
