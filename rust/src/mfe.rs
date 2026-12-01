//! Exact Turner-2004 Zuker Minimum Free Energy (MFE) folding (dangles=2)
//! with optional banded max pair span `max_span`.

#![forbid(unsafe_code)]

use crate::energy::{
    encode_sequence, pair_type, rev_pair_type, EnergyParams, INF_F64, MAXLOOP, TURN,
};

#[derive(Clone, Debug)]
pub struct MfeResult {
    pub mfe_dg: f64,
    pub structure: String,
    pub pairs: Vec<Option<usize>>,
}

/// Exact Turner-2004 MFE DP (dangles=2). Set `max_span = 0` for global (unbounded).
pub fn fold_mfe(seq: &str, params: &EnergyParams, max_span: usize) -> MfeResult {
    let (norm, enc) = encode_sequence(seq);
    let n = enc.len();
    if n == 0 {
        return MfeResult {
            mfe_dg: 0.0,
            structure: String::new(),
            pairs: Vec::new(),
        };
    }
    let w = if max_span == 0 || max_span >= n {
        n - 1
    } else {
        max_span
    };
    let stride = w + 1;
    let idx = |i: usize, j: usize| -> usize { i * stride + (j - i) };

    let size = n * stride;
    let mut c = vec![INF_F64; size]; // closed pair (i, j)
    let mut fm = vec![INF_F64; size]; // multiloop >= 1 branch on [i, j]
    let mut fm1 = vec![INF_F64; size]; // multiloop = 1 branch starting at i on [i, j]

    for d in (TURN + 1)..=w {
        for i in 0..(n - d) {
            let j = i + d;
            let pt = pair_type(enc[i], enc[j]);
            if pt != 0 {
                // 1. Hairpin
                let mut best = params.hairpin_energy(&norm, &enc, i, j, pt);

                // 2. Stack / Bulge / Internal loop
                let max_p = (i + MAXLOOP + 1).min(j.saturating_sub(TURN + 2));
                for p in (i + 1)..=max_p {
                    let n1 = p - i - 1;
                    let rem = MAXLOOP - n1;
                    let min_q = (p + TURN + 1).max(j.saturating_sub(rem + 1));
                    for q in min_q..j {
                        let inner_c = c[idx(p, q)];
                        if inner_c < INF_F64 * 0.5 {
                            let cpt = pair_type(enc[p], enc[q]);
                            let e = params.interior_loop_energy(
                                &enc,
                                i,
                                j,
                                p,
                                q,
                                pt,
                                rev_pair_type(cpt),
                            ) + inner_c;
                            if e < best {
                                best = e;
                            }
                        }
                    }
                }

                // 3. Multiloop closed by (i, j)
                if d >= 2 * (TURN + 2) + 1 {
                    let mut best_ml = INF_F64;
                    let start_k = i + TURN + 2;
                    let end_k = j - TURN - 3;
                    if start_k <= end_k {
                        for k in start_k..=end_k {
                            let e = fm[idx(i + 1, k)] + fm1[idx(k + 1, j - 1)];
                            if e < best_ml {
                                best_ml = e;
                            }
                        }
                    }
                    if best_ml < INF_F64 * 0.5 {
                        let e_close = best_ml + params.multiloop_closing_energy(&enc, i, j, pt);
                        if e_close < best {
                            best = e_close;
                        }
                    }
                }

                c[idx(i, j)] = best;
            }

            // FM1(i, j): 1 branch starting with pair at i
            let mut best_m1 = if d > TURN + 1 {
                fm1[idx(i, j - 1)] + params.ml_base
            } else {
                INF_F64
            };
            if pt != 0 && i > 0 && j + 1 < n && c[idx(i, j)] < INF_F64 * 0.5 {
                let e_br = c[idx(i, j)] + params.multiloop_branch_energy(&enc, i, j, pt);
                if e_br < best_m1 {
                    best_m1 = e_br;
                }
            }
            fm1[idx(i, j)] = best_m1;

            // FM(i, j): >= 1 branch on [i, j]
            let mut best_m = best_m1;
            if d > TURN + 1 {
                let e_unp = fm[idx(i + 1, j)] + params.ml_base;
                if e_unp < best_m {
                    best_m = e_unp;
                }
            }
            if i > 0 && j + 1 < n {
                let max_k = j.saturating_sub(TURN + 2);
                for k in (i + TURN + 1)..=max_k {
                    let ck = c[idx(i, k)];
                    if ck < INF_F64 * 0.5 {
                        let pt_ik = pair_type(enc[i], enc[k]);
                        let e = ck
                            + params.multiloop_branch_energy(&enc, i, k, pt_ik)
                            + fm[idx(k + 1, j)];
                        if e < best_m {
                            best_m = e;
                        }
                    }
                }
            }
            fm[idx(i, j)] = best_m;
        }
    }

    // Exterior prefix DP: f_ext[r] = min energy on [0, r-1], f_ext[0] = 0
    let mut f_ext = vec![0.0; n + 1];
    for r in 1..=n {
        let mut best = f_ext[r - 1];
        let j = r - 1;
        let min_i = j.saturating_sub(w);
        if j >= TURN + 1 {
            let max_i = j - TURN - 1;
            for i in min_i..=max_i {
                let cij = c[idx(i, j)];
                if cij < INF_F64 * 0.5 {
                    let pt = pair_type(enc[i], enc[j]);
                    let e = f_ext[i] + cij + params.exterior_branch_energy(&enc, i, j, pt);
                    if e < best {
                        best = e;
                    }
                }
            }
        }
        f_ext[r] = best;
    }

    // Traceback
    let mut pairs = vec![None; n];
    #[derive(Clone, Copy)]
    enum State {
        Ext(usize),
        Closed(usize, usize),
        Ml(usize, usize),
        Ml1(usize, usize),
    }

    let eps = 1e-6;
    let mut stack = vec![State::Ext(n)];
    while let Some(st) = stack.pop() {
        match st {
            State::Ext(r) => {
                if r == 0 {
                    continue;
                }
                let target = f_ext[r];
                if (f_ext[r - 1] - target).abs() <= eps {
                    stack.push(State::Ext(r - 1));
                } else {
                    let j = r - 1;
                    let min_i = j.saturating_sub(w);
                    let max_i = j.saturating_sub(TURN + 1);
                    for i in min_i..=max_i {
                        let cij = c[idx(i, j)];
                        if cij < INF_F64 * 0.5 {
                            let pt = pair_type(enc[i], enc[j]);
                            let e = f_ext[i] + cij + params.exterior_branch_energy(&enc, i, j, pt);
                            if (e - target).abs() <= eps {
                                stack.push(State::Ext(i));
                                stack.push(State::Closed(i, j));
                                break;
                            }
                        }
                    }
                }
            }
            State::Closed(i, j) => {
                pairs[i] = Some(j);
                pairs[j] = Some(i);
                let target = c[idx(i, j)];
                let pt = pair_type(enc[i], enc[j]);
                if (params.hairpin_energy(&norm, &enc, i, j, pt) - target).abs() <= eps {
                    continue;
                }
                let mut found = false;
                let max_p = (i + MAXLOOP + 1).min(j.saturating_sub(TURN + 2));
                'outer: for p in (i + 1)..=max_p {
                    let n1 = p - i - 1;
                    let rem = MAXLOOP - n1;
                    let min_q = (p + TURN + 1).max(j.saturating_sub(rem + 1));
                    for q in min_q..j {
                        let inner_c = c[idx(p, q)];
                        if inner_c < INF_F64 * 0.5 {
                            let cpt = pair_type(enc[p], enc[q]);
                            let e = params.interior_loop_energy(
                                &enc,
                                i,
                                j,
                                p,
                                q,
                                pt,
                                rev_pair_type(cpt),
                            ) + inner_c;
                            if (e - target).abs() <= eps {
                                stack.push(State::Closed(p, q));
                                found = true;
                                break 'outer;
                            }
                        }
                    }
                }
                if !found {
                    let close_e = params.multiloop_closing_energy(&enc, i, j, pt);
                    let start_k = i + TURN + 2;
                    let end_k = j.saturating_sub(TURN + 3);
                    for k in start_k..=end_k {
                        let e = fm[idx(i + 1, k)] + fm1[idx(k + 1, j - 1)] + close_e;
                        if (e - target).abs() <= eps {
                            stack.push(State::Ml(i + 1, k));
                            stack.push(State::Ml1(k + 1, j - 1));
                            break;
                        }
                    }
                }
            }
            State::Ml1(i, j) => {
                let target = fm1[idx(i, j)];
                let pt = pair_type(enc[i], enc[j]);
                if pt != 0
                    && i > 0
                    && j + 1 < n
                    && c[idx(i, j)] < INF_F64 * 0.5
                    && (c[idx(i, j)] + params.multiloop_branch_energy(&enc, i, j, pt) - target)
                        .abs()
                        <= eps
                {
                    stack.push(State::Closed(i, j));
                } else if j > i + TURN + 1 {
                    stack.push(State::Ml1(i, j - 1));
                }
            }
            State::Ml(i, j) => {
                let target = fm[idx(i, j)];
                if (fm1[idx(i, j)] - target).abs() <= eps {
                    stack.push(State::Ml1(i, j));
                } else if j > i + TURN + 1 && (fm[idx(i + 1, j)] + params.ml_base - target).abs() <= eps {
                    stack.push(State::Ml(i + 1, j));
                } else if i > 0 && j + 1 < n {
                    let max_k = j.saturating_sub(TURN + 2);
                    for k in (i + TURN + 1)..=max_k {
                        let ck = c[idx(i, k)];
                        if ck < INF_F64 * 0.5 {
                            let pt_ik = pair_type(enc[i], enc[k]);
                            let e = ck
                                + params.multiloop_branch_energy(&enc, i, k, pt_ik)
                                + fm[idx(k + 1, j)];
                            if (e - target).abs() <= eps {
                                stack.push(State::Closed(i, k));
                                stack.push(State::Ml(k + 1, j));
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut ss = vec![b'.'; n];
    for (i, p) in pairs.iter().enumerate() {
        if let Some(j) = *p {
            if i < j {
                ss[i] = b'(';
                ss[j] = b')';
            }
        }
    }
    let structure = String::from_utf8(ss).unwrap_or_default();
    MfeResult {
        mfe_dg: f_ext[n] / 100.0,
        structure,
        pairs,
    }
}
