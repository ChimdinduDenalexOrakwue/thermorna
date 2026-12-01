//! Exact Turner-2004 nearest-neighbor RNA thermodynamic energy model with
//! enthalpy-entropy temperature rescaling (Mathews et al., PNAS 2004).
//!
//! Units: internal integer/float energies are in 10 cal/mol (dcal/mol; 100 = 1.00 kcal/mol).

#![forbid(unsafe_code)]

use crate::turner2004_data as t04;

pub const TURN: usize = 3;
pub const MAXLOOP: usize = 30;
/// Gas constant R in kcal / (K * mol) (exact ViennaRNA value).
pub const GASCONST_KCAL: f64 = 1.98717e-3;
pub const T37_K: f64 = 310.15;
pub const INF_F64: f64 = 1.0e12;

/// Encode RNA/DNA byte to ViennaRNA base index: N=0, A=1, C=2, G=3, U/T=4.
#[inline]
pub fn encode_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 1,
        b'C' | b'c' => 2,
        b'G' | b'g' => 3,
        b'U' | b'u' | b'T' | b't' => 4,
        _ => 0,
    }
}

/// Normalize RNA sequence bytes to uppercase A/C/G/U and integer encoding.
pub fn encode_sequence(seq: &str) -> (Vec<u8>, Vec<u8>) {
    let mut norm = Vec::with_capacity(seq.len());
    let mut enc = Vec::with_capacity(seq.len());
    for &b in seq.as_bytes() {
        let (nb, eb) = match b {
            b'A' | b'a' => (b'A', 1),
            b'C' | b'c' => (b'C', 2),
            b'G' | b'g' => (b'G', 3),
            b'U' | b'u' | b'T' | b't' => (b'U', 4),
            _ => (b'N', 0),
        };
        norm.push(nb);
        enc.push(eb);
    }
    (norm, enc)
}

/// Canonical RNA base-pair type:
/// 0 = none, 1 = CG, 2 = GC, 3 = GU, 4 = UG, 5 = AU, 6 = UA.
#[inline]
pub fn pair_type(b1: u8, b2: u8) -> usize {
    match (b1, b2) {
        (2, 3) => 1, // CG
        (3, 2) => 2, // GC
        (3, 4) => 3, // GU
        (4, 3) => 4, // UG
        (1, 4) => 5, // AU
        (4, 1) => 6, // UA
        _ => 0,
    }
}

/// Reverse base-pair type (closing pair viewed from inside the loop).
#[inline]
pub fn rev_pair_type(pt: usize) -> usize {
    match pt {
        1 => 2,
        2 => 1,
        3 => 4,
        4 => 3,
        5 => 6,
        6 => 5,
        _ => 0,
    }
}

#[inline]
fn rescale_dcal(dg37: i32, dh: i32, temp_scale: f64) -> f64 {
    if dg37 >= t04::INF_ENERGY / 2 {
        return INF_F64;
    }
    let dh_f = f64::from(dh);
    let dg_f = f64::from(dg37);
    dh_f - temp_scale * (dh_f - dg_f)
}

/// Temperature-rescaled Turner-2004 energy parameters (in dcal/mol) and
/// precomputed Boltzmann factors `exp(-E / (100 * RT))`.
#[derive(Clone)]
pub struct EnergyParams {
    pub temp_c: f64,
    pub temp_k: f64,
    pub rt_dcal: f64, // 100 * R * T in dcal/mol
    pub inv_rt_dcal: f64,
    pub lxc: f64,

    // Rescaled energy tables (dcal/mol)
    pub stack: [f64; 49],
    pub mismatch_h: [f64; 175],
    pub mismatch_i: [f64; 175],
    pub mismatch_1n: [f64; 175],
    pub mismatch_23: [f64; 175],
    pub mismatch_m: [f64; 175],
    pub mismatch_ext: [f64; 175],
    pub dangle5: [f64; 35],
    pub dangle3: [f64; 35],
    pub int11: [f64; 1225],
    pub int21: [f64; 6125],
    pub int22: [f64; 9216],
    pub hairpin: [f64; 31],
    pub bulge: [f64; 31],
    pub internal: [f64; 31],

    pub ml_base: f64,
    pub ml_closing: f64,
    pub ml_intern: f64,
    pub ninio: f64,
    pub max_ninio: f64,
    pub terminal_au: f64,

    pub triloops: Vec<([u8; 5], f64)>,
    pub tetraloops: Vec<([u8; 6], f64)>,
    pub hexaloops: Vec<([u8; 8], f64)>,
}

impl EnergyParams {
    /// Construct exact Turner-2004 energy parameters rescaled to `temp_c` (°C).
    pub fn at_temperature(temp_c: f64) -> Self {
        let temp_k = temp_c + 273.15;
        let scale = temp_k / T37_K;
        let rt_dcal = 100.0 * GASCONST_KCAL * temp_k;
        let inv_rt_dcal = 1.0 / rt_dcal;
        let lxc = 107.856 * scale;

        let mut stack = [0.0; 49];
        for i in 0..49 {
            stack[i] = rescale_dcal(t04::STACK_37[i], t04::STACK_H[i], scale);
        }

        let mut mismatch_h = [0.0; 175];
        let mut mismatch_i = [0.0; 175];
        let mut mismatch_1n = [0.0; 175];
        let mut mismatch_23 = [0.0; 175];
        let mut mismatch_m = [0.0; 175];
        let mut mismatch_ext = [0.0; 175];
        for i in 0..175 {
            mismatch_h[i] = rescale_dcal(t04::MISMATCH_HAIRPIN_37[i], t04::MISMATCH_HAIRPIN_H[i], scale);
            mismatch_i[i] = rescale_dcal(t04::MISMATCH_INTERNAL_37[i], t04::MISMATCH_INTERNAL_H[i], scale);
            mismatch_1n[i] = rescale_dcal(t04::MISMATCH_INTERNAL_1N_37[i], t04::MISMATCH_INTERNAL_1N_H[i], scale);
            mismatch_23[i] = rescale_dcal(t04::MISMATCH_INTERNAL_23_37[i], t04::MISMATCH_INTERNAL_23_H[i], scale);
            mismatch_m[i] = rescale_dcal(t04::MISMATCH_MULTI_37[i], t04::MISMATCH_MULTI_H[i], scale);
            mismatch_ext[i] = rescale_dcal(t04::MISMATCH_EXTERIOR_37[i], t04::MISMATCH_EXTERIOR_H[i], scale);
        }

        let mut dangle5 = [0.0; 35];
        let mut dangle3 = [0.0; 35];
        for i in 0..35 {
            dangle5[i] = rescale_dcal(t04::DANGLE5_37[i], t04::DANGLE5_H[i], scale);
            dangle3[i] = rescale_dcal(t04::DANGLE3_37[i], t04::DANGLE3_H[i], scale);
        }

        let mut int11 = [0.0; 1225];
        for i in 0..1225 {
            int11[i] = rescale_dcal(t04::INT11_37[i], t04::INT11_H[i], scale);
        }

        let mut int21 = [0.0; 6125];
        for i in 0..6125 {
            int21[i] = rescale_dcal(t04::INT21_37[i], t04::INT21_H[i], scale);
        }

        let mut int22 = [0.0; 9216];
        for i in 0..9216 {
            int22[i] = rescale_dcal(t04::INT22_37[i], t04::INT22_H[i], scale);
        }

        let mut hairpin = [0.0; 31];
        let mut bulge = [0.0; 31];
        let mut internal = [0.0; 31];
        for i in 0..31 {
            hairpin[i] = rescale_dcal(t04::HAIRPIN_37[i], t04::HAIRPIN_H[i], scale);
            bulge[i] = rescale_dcal(t04::BULGE_37[i], t04::BULGE_H[i], scale);
            internal[i] = rescale_dcal(t04::INTERNAL_37[i], t04::INTERNAL_H[i], scale);
        }

        let ml_base = rescale_dcal(t04::ML_PARAMS[0], t04::ML_PARAMS[1], scale);
        let ml_closing = rescale_dcal(t04::ML_PARAMS[2], t04::ML_PARAMS[3], scale);
        let ml_intern = rescale_dcal(t04::ML_PARAMS[4], t04::ML_PARAMS[5], scale);
        let ninio = rescale_dcal(t04::NINIO_PARAMS[0], t04::NINIO_PARAMS[1], scale);
        let max_ninio = f64::from(t04::NINIO_PARAMS[2]);
        let terminal_au = rescale_dcal(t04::MISC_PARAMS[2], t04::MISC_PARAMS[3], scale);

        let triloops = t04::TRILOOPS
            .iter()
            .map(|&(s, dg, dh)| (*s, rescale_dcal(dg, dh, scale)))
            .collect();
        let tetraloops = t04::TETRALOOPS
            .iter()
            .map(|&(s, dg, dh)| (*s, rescale_dcal(dg, dh, scale)))
            .collect();
        let hexaloops = t04::HEXALOOPS
            .iter()
            .map(|&(s, dg, dh)| (*s, rescale_dcal(dg, dh, scale)))
            .collect();

        Self {
            temp_c,
            temp_k,
            rt_dcal,
            inv_rt_dcal,
            lxc,
            stack,
            mismatch_h,
            mismatch_i,
            mismatch_1n,
            mismatch_23,
            mismatch_m,
            mismatch_ext,
            dangle5,
            dangle3,
            int11,
            int21,
            int22,
            hairpin,
            bulge,
            internal,
            ml_base,
            ml_closing,
            ml_intern,
            ninio,
            max_ninio,
            terminal_au,
            triloops,
            tetraloops,
            hexaloops,
        }
    }

    #[inline]
    pub fn boltzmann(&self, energy_dcal: f64) -> f64 {
        if energy_dcal >= INF_F64 * 0.5 {
            0.0
        } else {
            (-energy_dcal * self.inv_rt_dcal).exp()
        }
    }

    #[inline]
    fn idx_mismatch(pt: usize, b5: u8, b3: u8) -> usize {
        (pt - 1) * 25 + (b5 as usize) * 5 + (b3 as usize)
    }

    #[inline]
    fn idx_dangle(pt: usize, b: u8) -> usize {
        (pt - 1) * 5 + (b as usize)
    }

    #[inline]
    pub fn terminal_au_penalty(&self, pt: usize) -> f64 {
        if pt > 2 {
            self.terminal_au
        } else {
            0.0
        }
    }

    /// Hairpin loop free energy (dcal/mol) for closing pair `(i, j)`.
    pub fn hairpin_energy(&self, norm: &[u8], enc: &[u8], i: usize, j: usize, pt: usize) -> f64 {
        let u = j - i - 1;
        if u < TURN || pt == 0 {
            return INF_F64;
        }
        if u == 3 {
            let slice = &norm[i..=j];
            for &(pat, e) in &self.triloops {
                if slice == &pat[..] {
                    return e;
                }
            }
            return self.hairpin[3] + self.terminal_au_penalty(pt);
        }
        if u == 4 {
            let slice = &norm[i..=j];
            for &(pat, e) in &self.tetraloops {
                if slice == &pat[..] {
                    return e;
                }
            }
        } else if u == 6 {
            let slice = &norm[i..=j];
            for &(pat, e) in &self.hexaloops {
                if slice == &pat[..] {
                    return e;
                }
            }
        }
        let init = if u <= 30 {
            self.hairpin[u]
        } else {
            self.hairpin[30] + self.lxc * ((u as f64) / 30.0).ln()
        };
        let mm = self.mismatch_h[Self::idx_mismatch(pt, enc[i + 1], enc[j - 1])];
        init + mm
    }

    /// Free energy (dcal/mol) of a stack, bulge, or internal loop enclosed by outer pair `(i, j)`
    /// (`pt_outer = pair(i, j)`) and inner pair `(p, q)` (`pt_inner_rev = pair(q, p)`).
    #[inline]
    pub fn interior_loop_energy(
        &self,
        enc: &[u8],
        i: usize,
        j: usize,
        p: usize,
        q: usize,
        pt_outer: usize,
        pt_inner_rev: usize,
    ) -> f64 {
        let n1 = p - i - 1;
        let n2 = j - q - 1;
        let u = n1 + n2;
        if u > MAXLOOP || pt_outer == 0 || pt_inner_rev == 0 {
            return INF_F64;
        }
        // Stacked pair
        if n1 == 0 && n2 == 0 {
            return self.stack[(pt_outer - 1) * 7 + (pt_inner_rev - 1)];
        }
        // Bulge loop
        if n1 == 0 || n2 == 0 {
            let init = if u <= 30 {
                self.bulge[u]
            } else {
                self.bulge[30] + self.lxc * ((u as f64) / 30.0).ln()
            };
            if u == 1 {
                return init + self.stack[(pt_outer - 1) * 7 + (pt_inner_rev - 1)];
            }
            return init
                + self.terminal_au_penalty(pt_outer)
                + self.terminal_au_penalty(pt_inner_rev);
        }
        // 1x1 internal loop
        if n1 == 1 && n2 == 1 {
            let idx = (pt_outer - 1) * 175
                + (pt_inner_rev - 1) * 25
                + (enc[i + 1] as usize) * 5
                + (enc[j - 1] as usize);
            return self.int11[idx];
        }
        // 1x2 internal loop
        if n1 == 1 && n2 == 2 {
            let idx = (pt_outer - 1) * 875
                + (pt_inner_rev - 1) * 125
                + (enc[i + 1] as usize) * 25
                + (enc[j - 1] as usize) * 5
                + (enc[q + 1] as usize);
            return self.int21[idx];
        }
        // 2x1 internal loop (symmetric swap of outer and inner closing pairs)
        if n1 == 2 && n2 == 1 {
            let idx = (pt_inner_rev - 1) * 875
                + (pt_outer - 1) * 125
                + (enc[j - 1] as usize) * 25
                + (enc[i + 1] as usize) * 5
                + (enc[p - 1] as usize);
            return self.int21[idx];
        }
        // 2x2 internal loop
        if n1 == 2 && n2 == 2 {
            let b1 = enc[i + 1];
            let b2 = enc[i + 2];
            let b3 = enc[q + 1];
            let b4 = enc[j - 1];
            if b1 >= 1 && b2 >= 1 && b3 >= 1 && b4 >= 1 && pt_outer <= 6 && pt_inner_rev <= 6 {
                let idx = (pt_outer - 1) * 1536
                    + (pt_inner_rev - 1) * 256
                    + ((b1 - 1) as usize) * 64
                    + ((b2 - 1) as usize) * 16
                    + ((b3 - 1) as usize) * 4
                    + ((b4 - 1) as usize);
                return self.int22[idx];
            }
        }
        // General internal loop
        let init = if u <= 30 {
            self.internal[u]
        } else {
            self.internal[30] + self.lxc * ((u as f64) / 30.0).ln()
        };
        let asym = ((n1 as isize - n2 as isize).unsigned_abs() as f64 * self.ninio)
            .min(self.max_ninio);
        let mm_table = if n1 == 1 || n2 == 1 {
            &self.mismatch_1n
        } else if (n1 == 2 && n2 == 3) || (n1 == 3 && n2 == 2) {
            &self.mismatch_23
        } else {
            &self.mismatch_i
        };
        let mm1 = mm_table[Self::idx_mismatch(pt_outer, enc[i + 1], enc[j - 1])];
        let mm2 = mm_table[Self::idx_mismatch(pt_inner_rev, enc[q + 1], enc[p - 1])];
        init + asym + mm1 + mm2
    }

    /// Exterior branch dangle + terminal-AU energy (dangles=2) for pair `(i, j)`.
    #[inline]
    pub fn exterior_branch_energy(&self, enc: &[u8], i: usize, j: usize, pt: usize) -> f64 {
        let pt_idx = if pt == 0 { 7 } else { pt };
        let n = enc.len();
        let d = if i > 0 && j + 1 < n {
            self.mismatch_ext[Self::idx_mismatch(pt_idx, enc[i - 1], enc[j + 1])]
        } else if i > 0 {
            self.dangle5[Self::idx_dangle(pt_idx, enc[i - 1])]
        } else if j + 1 < n {
            self.dangle3[Self::idx_dangle(pt_idx, enc[j + 1])]
        } else {
            0.0
        };
        d + self.terminal_au_penalty(pt_idx)
    }

    /// Multiloop internal branch energy (dangles=2) for pair `(i, j)` inside a multiloop.
    #[inline]
    pub fn multiloop_branch_energy(&self, enc: &[u8], i: usize, j: usize, pt: usize) -> f64 {
        let pt_idx = if pt == 0 { 7 } else { pt };
        let d = self.mismatch_m[Self::idx_mismatch(pt_idx, enc[i - 1], enc[j + 1])];
        self.ml_intern + d + self.terminal_au_penalty(pt_idx)
    }

    /// Multiloop closing energy (dangles=2) for pair `(i, j)` closing a multiloop.
    #[inline]
    pub fn multiloop_closing_energy(&self, enc: &[u8], i: usize, j: usize, pt: usize) -> f64 {
        let rpt = if pt == 0 { 7 } else { rev_pair_type(pt) };
        let d = self.mismatch_m[Self::idx_mismatch(rpt, enc[j - 1], enc[i + 1])];
        self.ml_closing + self.ml_intern + d + self.terminal_au_penalty(rpt)
    }

    /// Evaluate exact Turner-2004 free energy (in kcal/mol, dangles=2) of a dot-bracket structure.
    pub fn eval_structure(&self, seq: &str, structure: &str) -> Result<f64, String> {
        let (norm, enc) = encode_sequence(seq);
        let n = enc.len();
        if structure.len() != n {
            return Err(format!(
                "Sequence length ({n}) != structure length ({})",
                structure.len()
            ));
        }
        let mut stack = Vec::new();
        let mut pair = vec![None; n];
        for (idx, b) in structure.as_bytes().iter().enumerate() {
            match *b {
                b'(' => stack.push(idx),
                b')' => {
                    let i = stack
                        .pop()
                        .ok_or_else(|| format!("Unbalanced ')' at position {idx}"))?;
                    pair[i] = Some(idx);
                    pair[idx] = Some(i);
                }
                b'.' => {}
                other => return Err(format!("Invalid structure char: {}", other as char)),
            }
        }
        if !stack.is_empty() {
            return Err("Unbalanced '(' in structure".to_string());
        }

        // Recursive energy evaluation of a closed pair (i, j)
        fn eval_pair(
            p: &EnergyParams,
            norm: &[u8],
            enc: &[u8],
            pair: &[Option<usize>],
            i: usize,
            j: usize,
        ) -> f64 {
            let pt = pair_type(enc[i], enc[j]);
            if pt == 0 {
                return INF_F64;
            }
            // Find immediate child pairs inside (i, j)
            let mut children = Vec::new();
            let mut k = i + 1;
            while k < j {
                if let Some(m) = pair[k] {
                    children.push((k, m));
                    k = m + 1;
                } else {
                    k += 1;
                }
            }
            match children.len() {
                0 => p.hairpin_energy(norm, enc, i, j, pt),
                1 => {
                    let (ci, cj) = children[0];
                    let cpt = pair_type(enc[ci], enc[cj]);
                    let e_loop = p.interior_loop_energy(
                        enc,
                        i,
                        j,
                        ci,
                        cj,
                        pt,
                        rev_pair_type(cpt),
                    );
                    e_loop + eval_pair(p, norm, enc, pair, ci, cj)
                }
                _ => {
                    let mut e = p.multiloop_closing_energy(enc, i, j, pt);
                    let mut unpaired = 0usize;
                    let mut prev = i + 1;
                    for &(ci, cj) in &children {
                        unpaired += ci - prev;
                        let cpt = pair_type(enc[ci], enc[cj]);
                        e += p.multiloop_branch_energy(enc, ci, cj, cpt);
                        e += eval_pair(p, norm, enc, pair, ci, cj);
                        prev = cj + 1;
                    }
                    unpaired += j - prev;
                    e += (unpaired as f64) * p.ml_base;
                    e
                }
            }
        }

        // Exterior loop
        let mut total = 0.0;
        let mut k = 0;
        while k < n {
            if let Some(m) = pair[k] {
                let pt = pair_type(enc[k], enc[m]);
                total += self.exterior_branch_energy(&enc, k, m, pt);
                total += eval_pair(self, &norm, &enc, &pair, k, m);
                k = m + 1;
            } else {
                k += 1;
            }
        }
        Ok(total / 100.0)
    }
}
