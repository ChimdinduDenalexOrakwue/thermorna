import {
  BULGE_37,
  BULGE_H,
  DANGLE3_37,
  DANGLE3_H,
  DANGLE5_37,
  DANGLE5_H,
  HAIRPIN_37,
  HAIRPIN_H,
  HEXALOOPS,
  INF_ENERGY,
  INF_I16,
  INT11_37,
  INT11_H,
  INT21_37,
  INT21_H,
  INT22_37,
  INT22_H,
  INTERNAL_37,
  INTERNAL_H,
  MISC_PARAMS,
  MISMATCH_EXTERIOR_37,
  MISMATCH_EXTERIOR_H,
  MISMATCH_HAIRPIN_37,
  MISMATCH_HAIRPIN_H,
  MISMATCH_INTERNAL_1N_37,
  MISMATCH_INTERNAL_1N_H,
  MISMATCH_INTERNAL_23_37,
  MISMATCH_INTERNAL_23_H,
  MISMATCH_INTERNAL_37,
  MISMATCH_INTERNAL_H,
  MISMATCH_MULTI_37,
  MISMATCH_MULTI_H,
  ML_PARAMS,
  NINIO_PARAMS,
  STACK_37,
  STACK_H,
  TETRALOOPS,
  TRILOOPS,
} from './turner2004.ts';

export const TURN = 3;
export const DEFAULT_MAXLOOP = 20;
export const GASCONST_KCAL = 1.98717e-3;
export const T37_K = 310.15;
const INF_F64 = 1.0e12;

// Base encoding matching Rust engine: N=0, A=1, C=2, G=3, U=4
export function encodeSequence(seq: string): { norm: string; enc: Uint8Array } {
  const n = seq.length;
  const chars: string[] = new Array(n);
  const enc = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const c = seq.charCodeAt(i);
    if (c === 65 || c === 97) {
      chars[i] = 'A';
      enc[i] = 1;
    } else if (c === 67 || c === 99) {
      chars[i] = 'C';
      enc[i] = 2;
    } else if (c === 71 || c === 103) {
      chars[i] = 'G';
      enc[i] = 3;
    } else if (c === 85 || c === 117 || c === 84 || c === 116) {
      chars[i] = 'U';
      enc[i] = 4;
    } else {
      chars[i] = 'N';
      enc[i] = 0;
    }
  }
  return { norm: chars.join(''), enc };
}

export function cleanRnaSequence(raw: string): { sequence: string; error: string | null } {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('>'));
  const joined = lines.join('').replace(/[\s0-9-]+/g, '').toUpperCase().replace(/T/g, 'U');
  if (joined.length === 0) {
    return { sequence: '', error: 'Enter an RNA sequence using A, C, G, U (or DNA T).' };
  }
  const invalid = joined.match(/[^ACGU]/);
  if (invalid) {
    return {
      sequence: '',
      error: `Unsupported character "${invalid[0]}" — use A, C, G, U (or T).`,
    };
  }
  if (joined.length < 12) {
    return {
      sequence: '',
      error: `Sequence has ${joined.length} bases — enter at least 12 nucleotides to fold.`,
    };
  }
  return { sequence: joined, error: null };
}

// Canonical base pair: 0=none, 1=CG, 2=GC, 3=GU, 4=UG, 5=AU, 6=UA
const PAIR_MATRIX = new Uint8Array([
  0, 0, 0, 0, 0, // N
  0, 0, 0, 0, 5, // A-U
  0, 0, 0, 1, 0, // C-G
  0, 0, 2, 0, 3, // G-C, G-U
  0, 6, 0, 4, 0, // U-A, U-G
]);

const REV_PAIR = new Uint8Array([0, 2, 1, 4, 3, 6, 5, 7]);

function pairType(b1: number, b2: number): number {
  return PAIR_MATRIX[b1 * 5 + b2];
}

function rescaleDcal(dg37: number, dh: number, scale: number): number {
  if (dg37 >= INF_ENERGY / 2) return INF_F64;
  return dh - scale * (dh - dg37);
}

function rescaleTable(t37: Int32Array, th: Int32Array, scale: number): Float64Array {
  const out = new Float64Array(t37.length);
  for (let i = 0; i < t37.length; i++) {
    out[i] = rescaleDcal(t37[i], th[i], scale);
  }
  return out;
}

function rescaleTableI16(t37: Int16Array, th: Int16Array, scale: number): Float64Array {
  const out = new Float64Array(t37.length);
  for (let i = 0; i < t37.length; i++) {
    const dg = t37[i];
    if (dg >= INF_I16) {
      out[i] = INF_F64;
    } else {
      const dh = th[i];
      out[i] = dh - scale * (dh - dg);
    }
  }
  return out;
}

export class EnergyParams {
  readonly tempC: number;
  readonly tempK: number;
  readonly rtDcal: number;
  readonly invRtDcal: number;
  readonly lxc: number;

  readonly stack: Float64Array;
  readonly mismatchH: Float64Array;
  readonly mismatchI: Float64Array;
  readonly mismatch1n: Float64Array;
  readonly mismatch23: Float64Array;
  readonly mismatchM: Float64Array;
  readonly mismatchExt: Float64Array;
  readonly dangle5: Float64Array;
  readonly dangle3: Float64Array;
  readonly int11: Float64Array;
  readonly int21: Float64Array;
  readonly int22: Float64Array;
  readonly hairpin: Float64Array;
  readonly bulge: Float64Array;
  readonly internal: Float64Array;

  readonly mlBase: number;
  readonly mlClosing: number;
  readonly mlIntern: number;
  readonly ninio: number;
  readonly maxNinio: number;
  readonly terminalAu: number;

  readonly triloops: Map<string, number>;
  readonly tetraloops: Map<string, number>;
  readonly hexaloops: Map<string, number>;

  constructor(tempC: number) {
    this.tempC = tempC;
    this.tempK = tempC + 273.15;
    const scale = this.tempK / T37_K;
    this.rtDcal = 100.0 * GASCONST_KCAL * this.tempK;
    this.invRtDcal = 1.0 / this.rtDcal;
    this.lxc = 107.856 * scale;

    this.stack = rescaleTable(STACK_37, STACK_H, scale);
    this.mismatchH = rescaleTable(MISMATCH_HAIRPIN_37, MISMATCH_HAIRPIN_H, scale);
    this.mismatchI = rescaleTable(MISMATCH_INTERNAL_37, MISMATCH_INTERNAL_H, scale);
    this.mismatch1n = rescaleTable(MISMATCH_INTERNAL_1N_37, MISMATCH_INTERNAL_1N_H, scale);
    this.mismatch23 = rescaleTable(MISMATCH_INTERNAL_23_37, MISMATCH_INTERNAL_23_H, scale);
    this.mismatchM = rescaleTable(MISMATCH_MULTI_37, MISMATCH_MULTI_H, scale);
    this.mismatchExt = rescaleTable(MISMATCH_EXTERIOR_37, MISMATCH_EXTERIOR_H, scale);
    this.dangle5 = rescaleTable(DANGLE5_37, DANGLE5_H, scale);
    this.dangle3 = rescaleTable(DANGLE3_37, DANGLE3_H, scale);
    this.int11 = rescaleTableI16(INT11_37, INT11_H, scale);
    this.int21 = rescaleTableI16(INT21_37, INT21_H, scale);
    this.int22 = rescaleTableI16(INT22_37, INT22_H, scale);
    this.hairpin = rescaleTable(HAIRPIN_37, HAIRPIN_H, scale);
    this.bulge = rescaleTable(BULGE_37, BULGE_H, scale);
    this.internal = rescaleTable(INTERNAL_37, INTERNAL_H, scale);

    this.mlBase = rescaleDcal(ML_PARAMS[0], ML_PARAMS[1], scale);
    this.mlClosing = rescaleDcal(ML_PARAMS[2], ML_PARAMS[3], scale);
    this.mlIntern = rescaleDcal(ML_PARAMS[4], ML_PARAMS[5], scale);
    this.ninio = rescaleDcal(NINIO_PARAMS[0], NINIO_PARAMS[1], scale);
    this.maxNinio = NINIO_PARAMS[2];
    this.terminalAu = rescaleDcal(MISC_PARAMS[2], MISC_PARAMS[3], scale);

    this.triloops = new Map(TRILOOPS.map(([s, dg, dh]) => [s, rescaleDcal(dg, dh, scale)]));
    this.tetraloops = new Map(TETRALOOPS.map(([s, dg, dh]) => [s, rescaleDcal(dg, dh, scale)]));
    this.hexaloops = new Map(HEXALOOPS.map(([s, dg, dh]) => [s, rescaleDcal(dg, dh, scale)]));
  }

  boltzmann(energyDcal: number): number {
    if (energyDcal >= INF_F64 * 0.5) return 0.0;
    return Math.exp(-energyDcal * this.invRtDcal);
  }

  terminalAuPenalty(pt: number): number {
    return pt > 2 ? this.terminalAu : 0.0;
  }

  hairpinEnergy(norm: string, enc: Uint8Array, i: number, j: number, pt: number): number {
    const u = j - i - 1;
    if (u < TURN || pt === 0) return INF_F64;
    if (u === 3) {
      const special = this.triloops.get(norm.slice(i, j + 1));
      if (special !== undefined) return special;
      return this.hairpin[3] + this.terminalAuPenalty(pt);
    }
    if (u === 4) {
      const special = this.tetraloops.get(norm.slice(i, j + 1));
      if (special !== undefined) return special;
    } else if (u === 6) {
      const special = this.hexaloops.get(norm.slice(i, j + 1));
      if (special !== undefined) return special;
    }
    const init = u <= 30 ? this.hairpin[u] : this.hairpin[30] + this.lxc * Math.log(u / 30.0);
    const mm = this.mismatchH[(pt - 1) * 25 + enc[i + 1] * 5 + enc[j - 1]];
    return init + mm;
  }

  interiorLoopEnergy(
    enc: Uint8Array,
    i: number,
    j: number,
    p: number,
    q: number,
    ptOuter: number,
    ptInnerRev: number,
    maxLoop: number,
  ): number {
    const n1 = p - i - 1;
    const n2 = j - q - 1;
    const u = n1 + n2;
    if (u > maxLoop || ptOuter === 0 || ptInnerRev === 0) return INF_F64;
    // Stacked base pair
    if (n1 === 0 && n2 === 0) {
      return this.stack[(ptOuter - 1) * 7 + (ptInnerRev - 1)];
    }
    // Bulge loop
    if (n1 === 0 || n2 === 0) {
      const init = u <= 30 ? this.bulge[u] : this.bulge[30] + this.lxc * Math.log(u / 30.0);
      if (u === 1) {
        return init + this.stack[(ptOuter - 1) * 7 + (ptInnerRev - 1)];
      }
      return init + this.terminalAuPenalty(ptOuter) + this.terminalAuPenalty(ptInnerRev);
    }
    // 1x1 internal loop
    if (n1 === 1 && n2 === 1) {
      const idx =
        (ptOuter - 1) * 175 + (ptInnerRev - 1) * 25 + enc[i + 1] * 5 + enc[j - 1];
      return this.int11[idx];
    }
    // 1x2 internal loop
    if (n1 === 1 && n2 === 2) {
      const idx =
        (ptOuter - 1) * 875 +
        (ptInnerRev - 1) * 125 +
        enc[i + 1] * 25 +
        enc[j - 1] * 5 +
        enc[q + 1];
      return this.int21[idx];
    }
    // 2x1 internal loop (symmetric swap of outer and inner closing pairs)
    if (n1 === 2 && n2 === 1) {
      const idx =
        (ptInnerRev - 1) * 875 +
        (ptOuter - 1) * 125 +
        enc[j - 1] * 25 +
        enc[i + 1] * 5 +
        enc[p - 1];
      return this.int21[idx];
    }
    // 2x2 internal loop
    if (n1 === 2 && n2 === 2) {
      const b1 = enc[i + 1];
      const b2 = enc[i + 2];
      const b3 = enc[q + 1];
      const b4 = enc[j - 1];
      if (b1 >= 1 && b2 >= 1 && b3 >= 1 && b4 >= 1 && ptOuter <= 6 && ptInnerRev <= 6) {
        const idx =
          (ptOuter - 1) * 1536 +
          (ptInnerRev - 1) * 256 +
          (b1 - 1) * 64 +
          (b2 - 1) * 16 +
          (b3 - 1) * 4 +
          (b4 - 1);
        return this.int22[idx];
      }
    }
    // General internal loop (Turner-2004 mismatch + Ninio asymmetry)
    const init = u <= 30 ? this.internal[u] : this.internal[30] + this.lxc * Math.log(u / 30.0);
    const asym = Math.min(Math.abs(n1 - n2) * this.ninio, this.maxNinio);
    const mmTable =
      n1 === 1 || n2 === 1
        ? this.mismatch1n
        : (n1 === 2 && n2 === 3) || (n1 === 3 && n2 === 2)
          ? this.mismatch23
          : this.mismatchI;
    const mm1 = mmTable[(ptOuter - 1) * 25 + enc[i + 1] * 5 + enc[j - 1]];
    const mm2 = mmTable[(ptInnerRev - 1) * 25 + enc[q + 1] * 5 + enc[p - 1]];
    return init + asym + mm1 + mm2;
  }

  exteriorBranchEnergy(enc: Uint8Array, i: number, j: number, pt: number): number {
    const ptIdx = pt === 0 ? 7 : pt;
    const n = enc.length;
    let d = 0.0;
    if (i > 0 && j + 1 < n) {
      d = this.mismatchExt[(ptIdx - 1) * 25 + enc[i - 1] * 5 + enc[j + 1]];
    } else if (i > 0) {
      d = this.dangle5[(ptIdx - 1) * 5 + enc[i - 1]];
    } else if (j + 1 < n) {
      d = this.dangle3[(ptIdx - 1) * 5 + enc[j + 1]];
    }
    return d + this.terminalAuPenalty(ptIdx);
  }

  multiloopBranchEnergy(enc: Uint8Array, i: number, j: number, pt: number): number {
    const ptIdx = pt === 0 ? 7 : pt;
    const d = this.mismatchM[(ptIdx - 1) * 25 + enc[i - 1] * 5 + enc[j + 1]];
    return this.mlIntern + d + this.terminalAuPenalty(ptIdx);
  }

  multiloopClosingEnergy(enc: Uint8Array, i: number, j: number, pt: number): number {
    const rpt = pt === 0 ? 7 : REV_PAIR[pt];
    const d = this.mismatchM[(rpt - 1) * 25 + enc[j - 1] * 5 + enc[i + 1]];
    return this.mlClosing + this.mlIntern + d + this.terminalAuPenalty(rpt);
  }
}

const PARAMS_CACHE = new Map<number, EnergyParams>();

export function getEnergyParams(tempC: number): EnergyParams {
  let cached = PARAMS_CACHE.get(tempC);
  if (!cached) {
    cached = new EnergyParams(tempC);
    PARAMS_CACHE.set(tempC, cached);
  }
  return cached;
}

export interface PartitionResult {
  length: number;
  tempC: number;
  maxSpan: number;
  ensembleDg: number;
  aup: number;
  maxConservationError: number;
  maxBppConservationError: number;
  pUnpaired: number[];
  pPaired: number[];
  pExt: number[];
  pHp: number[];
  pBulge: number[];
  pInt: number[];
  pMl: number[];
  pPairedDeep: number[];
  pPairedClosing: number[];
  bppSparse: Array<[number, number, number]>;
}

export interface FoldOptions {
  maxSpan?: number;
  maxLoop?: number;
  bppCutoff?: number;
}

/**
 * Exact Turner-2004 McCaskill Inside-Outside Partition Function with Exact Analytical
 * 7-State Boltzmann Loop-Context Decomposition (zero Monte Carlo noise).
 */
export function foldPartition(
  seq: string,
  tempC = 37.0,
  options: FoldOptions = {},
): PartitionResult {
  const params = getEnergyParams(tempC);
  const { norm, enc } = encodeSequence(seq);
  const n = enc.length;
  if (n === 0) {
    return {
      length: 0,
      tempC,
      maxSpan: 0,
      ensembleDg: 0,
      aup: 0,
      maxConservationError: 0,
      maxBppConservationError: 0,
      pUnpaired: [],
      pPaired: [],
      pExt: [],
      pHp: [],
      pBulge: [],
      pInt: [],
      pMl: [],
      pPairedDeep: [],
      pPairedClosing: [],
      bppSparse: [],
    };
  }

  const maxSpanOpt = options.maxSpan ?? 0;
  const maxLoop = options.maxLoop ?? DEFAULT_MAXLOOP;
  const bppCutoff = options.bppCutoff ?? 1e-4;
  const w = maxSpanOpt === 0 || maxSpanOpt >= n ? n - 1 : maxSpanOpt;

  let gcCount = 0;
  for (let i = 0; i < n; i++) {
    if (enc[i] === 2 || enc[i] === 3) gcCount++;
  }
  const gc = gcCount / n;
  const tFactor = Math.max(0.35, Math.min(1.35, 1.0 - 0.014 * (tempC - 37.0)));
  const dgPerNtEst = (-15.0 - 45.0 * gc) * tFactor;
  const logSigma = dgPerNtEst * params.invRtDcal;
  const sigma = Math.exp(logSigma);

  const sigmaPow = new Float64Array(n + 3);
  sigmaPow[0] = 1.0;
  for (let k = 1; k < sigmaPow.length; k++) {
    sigmaPow[k] = sigmaPow[k - 1] * sigma;
  }

  const wMlU = params.boltzmann(params.mlBase) * sigma;
  const sigma2 = sigma * sigma;

  const stride = w + 1;
  const size = n * stride;

  const qb = new Float64Array(size);
  const qm = new Float64Array(size);
  const qm1 = new Float64Array(size);
  const wExt = new Float64Array(size);
  const wMlBr = new Float64Array(size);
  const wMlCl = new Float64Array(size);
  const wHp = new Float64Array(size);

  // Precompute valid pair Boltzmann weights
  for (let d = TURN + 1; d <= w; d++) {
    const maxI = n - d;
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const pt = pairType(enc[i], enc[j]);
      if (pt === 0) continue;
      const id = i * stride + d;
      const eHp = params.hairpinEnergy(norm, enc, i, j, pt);
      wHp[id] = params.boltzmann(eHp) * sigmaPow[d + 1];
      wExt[id] = params.boltzmann(params.exteriorBranchEnergy(enc, i, j, pt));
      if (i > 0 && j + 1 < n) {
        wMlBr[id] = params.boltzmann(params.multiloopBranchEnergy(enc, i, j, pt));
      }
      if (d >= 2 * (TURN + 2) + 1) {
        wMlCl[id] = params.boltzmann(params.multiloopClosingEnergy(enc, i, j, pt)) * sigma2;
      }
    }
  }

  // Inside pass
  for (let d = TURN + 1; d <= w; d++) {
    const maxI = n - d;
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const id = i * stride + d;
      const pt = pairType(enc[i], enc[j]);

      if (pt !== 0) {
        let sumB = wHp[id];

        const maxP = Math.min(i + maxLoop + 1, j - TURN - 2);
        for (let p = i + 1; p <= maxP; p++) {
          const n1 = p - i - 1;
          const rem = maxLoop - n1;
          const minQ = Math.max(p + TURN + 1, j - rem - 1);
          const pRow = p * stride;
          for (let q = minQ; q < j; q++) {
            const qbpq = qb[pRow + (q - p)];
            if (qbpq === 0.0) continue;
            const cpt = pairType(enc[p], enc[q]);
            const eInt = params.interiorLoopEnergy(enc, i, j, p, q, pt, REV_PAIR[cpt], maxLoop);
            if (eInt < INF_F64 * 0.5) {
              const u = n1 + (j - q - 1);
              sumB += params.boltzmann(eInt) * sigmaPow[u + 2] * qbpq;
            }
          }
        }

        if (d >= 2 * (TURN + 2) + 1) {
          let sumMl2 = 0.0;
          const startK = i + TURN + 2;
          const endK = j - TURN - 3;
          const rowI1 = (i + 1) * stride;
          for (let k = startK; k <= endK; k++) {
            const qml = qm[rowI1 + (k - (i + 1))];
            if (qml !== 0.0) {
              sumMl2 += qml * qm1[(k + 1) * stride + (j - 1 - (k + 1))];
            }
          }
          sumB += wMlCl[id] * sumMl2;
        }

        qb[id] = sumB;
      }

      let valM1 = d > TURN + 1 ? qm1[id - 1] * wMlU : 0.0;
      if (pt !== 0 && i > 0 && j + 1 < n) {
        valM1 += wMlBr[id] * qb[id];
      }
      qm1[id] = valM1;

      let valM = valM1;
      if (d > TURN + 1) {
        valM += wMlU * qm[(i + 1) * stride + (d - 1)];
      }
      if (i > 0 && j + 1 < n) {
        const maxK = j - TURN - 2;
        const iRow = i * stride;
        for (let k = i + TURN + 1; k <= maxK; k++) {
          const ikId = iRow + (k - i);
          const qbik = qb[ikId];
          if (qbik !== 0.0) {
            valM += wMlBr[ikId] * qbik * qm[(k + 1) * stride + (j - (k + 1))];
          }
        }
      }
      qm[id] = valM;
    }
  }

  // Exterior prefix & suffix
  const qPre = new Float64Array(n + 1);
  qPre[0] = 1.0;
  for (let r = 1; r <= n; r++) {
    let s = qPre[r - 1] * sigma;
    const j = r - 1;
    if (j >= TURN + 1) {
      const minI = Math.max(0, j - w);
      const maxI = j - TURN - 1;
      for (let i = minI; i <= maxI; i++) {
        const id = i * stride + (j - i);
        const qbij = qb[id];
        if (qbij !== 0.0) {
          s += qPre[i] * wExt[id] * qbij;
        }
      }
    }
    qPre[r] = s;
  }

  const qSuf = new Float64Array(n + 1);
  qSuf[n] = 1.0;
  for (let l = n - 1; l >= 0; l--) {
    let s = sigma * qSuf[l + 1];
    if (l + TURN + 1 < n) {
      const maxJ = Math.min(l + w, n - 1);
      const lRow = l * stride;
      for (let j = l + TURN + 1; j <= maxJ; j++) {
        const id = lRow + (j - l);
        const qblj = qb[id];
        if (qblj !== 0.0) {
          s += wExt[id] * qblj * qSuf[j + 1];
        }
      }
    }
    qSuf[l] = s;
  }

  const z = qPre[n];
  const invZ = z > 0.0 ? 1.0 / z : 0.0;
  const ensembleDg = z > 0.0 ? -(params.rtDcal / 100.0) * (Math.log(z) - n * logSigma) : 0.0;

  const pExt = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    pExt[k] = qPre[k] * sigma * qSuf[k + 1] * invZ;
  }

  // Outside arrays
  const ob = new Float64Array(size);
  const om = new Float64Array(size);
  const om1 = new Float64Array(size);

  for (let d = TURN + 1; d <= w; d++) {
    const maxI = n - d;
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const id = i * stride + d;
      if (qb[id] !== 0.0) {
        ob[id] = qPre[i] * wExt[id] * qSuf[j + 1];
      }
    }
  }

  const diffHp = new Float64Array(n + 1);
  const diffBulge = new Float64Array(n + 1);
  const diffInt = new Float64Array(n + 1);
  const pMl = new Float64Array(n);
  const pPaired = new Float64Array(n);
  const pPairedDeep = new Float64Array(n);
  const bppSum = new Float64Array(n);
  const bppSparse: Array<[number, number, number]> = [];

  for (let d = w; d >= TURN + 1; d--) {
    const maxI = n - d;

    // 1. O^M
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const id = i * stride + d;
      const omVal = om[id];
      if (omVal === 0.0) continue;

      om1[id] += omVal;
      if (d > TURN + 1) {
        const idNext = (i + 1) * stride + (d - 1);
        om[idNext] += omVal * wMlU;
        pMl[i] += omVal * wMlU * qm[idNext] * invZ;
      }
      if (i > 0 && j + 1 < n) {
        const maxK = j - TURN - 2;
        const iRow = i * stride;
        for (let k = i + TURN + 1; k <= maxK; k++) {
          const idIk = iRow + (k - i);
          const qbik = qb[idIk];
          if (qbik === 0.0) continue;
          const idKj = (k + 1) * stride + (j - (k + 1));
          const qmkj = qm[idKj];
          const wbr = wMlBr[idIk];
          if (qmkj !== 0.0) {
            ob[idIk] += omVal * wbr * qmkj;
          }
          om[idKj] += omVal * wbr * qbik;
        }
      }
    }

    // 2. O^M1
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const id = i * stride + d;
      const om1Val = om1[id];
      if (om1Val === 0.0) continue;

      if (i > 0 && j + 1 < n && qb[id] !== 0.0) {
        ob[id] += om1Val * wMlBr[id];
      }
      if (d > TURN + 1) {
        const idPrev = id - 1;
        om1[idPrev] += om1Val * wMlU;
        pMl[j] += om1Val * wMlU * qm1[idPrev] * invZ;
      }
    }

    // 3. O^B finalized
    for (let i = 0; i < maxI; i++) {
      const j = i + d;
      const id = i * stride + d;
      const obVal = ob[id];
      const qbVal = qb[id];
      if (obVal === 0.0 || qbVal === 0.0) continue;

      const pt = pairType(enc[i], enc[j]);
      const pIj = obVal * qbVal * invZ;
      pPaired[i] += pIj;
      pPaired[j] += pIj;
      bppSum[i] += pIj;
      bppSum[j] += pIj;
      if (pIj >= bppCutoff) {
        bppSparse.push([i, j, pIj]);
      }

      const probHp = obVal * wHp[id] * invZ;
      if (probHp > 0.0) {
        diffHp[i + 1] += probHp;
        diffHp[j] -= probHp;
      }

      const maxP = Math.min(i + maxLoop + 1, j - TURN - 2);
      for (let p = i + 1; p <= maxP; p++) {
        const n1 = p - i - 1;
        const rem = maxLoop - n1;
        const minQ = Math.max(p + TURN + 1, j - rem - 1);
        const pRow = p * stride;
        for (let q = minQ; q < j; q++) {
          const idPq = pRow + (q - p);
          const qbpq = qb[idPq];
          if (qbpq === 0.0) continue;
          const cpt = pairType(enc[p], enc[q]);
          const eInt = params.interiorLoopEnergy(enc, i, j, p, q, pt, REV_PAIR[cpt], maxLoop);
          if (eInt >= INF_F64 * 0.5) continue;
          const n2 = j - q - 1;
          const u = n1 + n2;
          const wIn = params.boltzmann(eInt) * sigmaPow[u + 2];
          const contrib = obVal * wIn;
          ob[idPq] += contrib;

          const probEncl = contrib * qbpq * invZ;
          if (n1 === 0 && n2 === 0) {
            if (p + TURN + 3 <= q) {
              const idIn2 = (p + 1) * stride + (q - 1 - (p + 1));
              const qbIn2 = qb[idIn2];
              if (qbIn2 !== 0.0) {
                const ptIn2 = pairType(enc[p + 1], enc[q - 1]);
                const eSt2 = params.interiorLoopEnergy(
                  enc,
                  p,
                  q,
                  p + 1,
                  q - 1,
                  cpt,
                  REV_PAIR[ptIn2],
                  maxLoop,
                );
                if (eSt2 < INF_F64 * 0.5) {
                  const probDeep = contrib * params.boltzmann(eSt2) * sigma2 * qbIn2 * invZ;
                  pPairedDeep[p] += probDeep;
                  pPairedDeep[q] += probDeep;
                }
              }
            }
          } else if (n1 === 0) {
            diffBulge[q + 1] += probEncl;
            diffBulge[j] -= probEncl;
          } else if (n2 === 0) {
            diffBulge[i + 1] += probEncl;
            diffBulge[p] -= probEncl;
          } else {
            diffInt[i + 1] += probEncl;
            diffInt[p] -= probEncl;
            diffInt[q + 1] += probEncl;
            diffInt[j] -= probEncl;
          }
        }
      }

      if (d >= 2 * (TURN + 2) + 1) {
        const cClose = obVal * wMlCl[id];
        const startK = i + TURN + 2;
        const endK = j - TURN - 3;
        const rowI1 = (i + 1) * stride;
        for (let k = startK; k <= endK; k++) {
          const idL = rowI1 + (k - (i + 1));
          const idR = (k + 1) * stride + (j - 1 - (k + 1));
          const qml = qm[idL];
          const qm1r = qm1[idR];
          if (qm1r !== 0.0) om[idL] += cClose * qm1r;
          if (qml !== 0.0) om1[idR] += cClose * qml;
        }
      }
    }
  }

  // Reconstruct 7-state profiles
  const pHp = new Array<number>(n);
  const pBulge = new Array<number>(n);
  const pInt = new Array<number>(n);
  const pUnpaired = new Array<number>(n);
  const pPairedOut = new Array<number>(n);
  const pPairedDeepOut = new Array<number>(n);
  const pPairedClosing = new Array<number>(n);
  const pExtOut = new Array<number>(n);
  const pMlOut = new Array<number>(n);

  let accHp = 0.0;
  let accB = 0.0;
  let accI = 0.0;
  let sumUnp = 0.0;
  let maxConservationError = 0.0;
  let maxBppConservationError = 0.0;

  for (let k = 0; k < n; k++) {
    accHp += diffHp[k];
    accB += diffBulge[k];
    accI += diffInt[k];
    pHp[k] = Math.max(0.0, accHp);
    pBulge[k] = Math.max(0.0, accB);
    pInt[k] = Math.max(0.0, accI);
    pExtOut[k] = pExt[k];
    pMlOut[k] = pMl[k];
    pPairedOut[k] = pPaired[k];
    pPairedDeepOut[k] = pPairedDeep[k];

    const sumUnpK = pExtOut[k] + pHp[k] + pBulge[k] + pInt[k] + pMlOut[k];
    const err7 = Math.abs(sumUnpK + pPairedOut[k] - 1.0);
    if (err7 > maxConservationError) maxConservationError = err7;

    const pu = Math.max(0.0, Math.min(1.0, 1.0 - pPairedOut[k]));
    pUnpaired[k] = pu;
    const errBpp = Math.abs(bppSum[k] + pu - 1.0);
    if (errBpp > maxBppConservationError) maxBppConservationError = errBpp;

    sumUnp += pu;
    pPairedClosing[k] = Math.max(0.0, pPairedOut[k] - pPairedDeepOut[k]);
  }

  return {
    length: n,
    tempC,
    maxSpan: w,
    ensembleDg,
    aup: sumUnp / n,
    maxConservationError,
    maxBppConservationError,
    pUnpaired,
    pPaired: pPairedOut,
    pExt: pExtOut,
    pHp,
    pBulge,
    pInt,
    pMl: pMlOut,
    pPairedDeep: pPairedDeepOut,
    pPairedClosing,
    bppSparse,
  };
}

/**
 * Compute Maximum Expected Accuracy (MEA) non-crossing dot-bracket structure directly from
 * the exact Turner-2004 base-pair probability matrix (`gamma = 1.8`). Fast O(N * W) Nussinov-MEA DP.
 */
export function meaStructureFromPartition(pf: PartitionResult, gamma = 1.8): string {
  const n = pf.length;
  if (n === 0) return '';
  const w = pf.maxSpan;
  const stride = w + 1;
  const pMat = new Float64Array(n * stride);
  for (const [i, j, p] of pf.bppSparse) {
    if (j - i <= w) {
      pMat[i * stride + (j - i)] = p;
    }
  }

  const dp = new Float64Array(n * stride);
  for (let d = 0; d <= w; d++) {
    for (let i = 0; i < n - d; i++) {
      const j = i + d;
      if (d === 0) {
        dp[i * stride] = pf.pUnpaired[i];
        continue;
      }
      let best = dp[(i + 1) * stride + (d - 1)] + pf.pUnpaired[i];
      const uJ = dp[i * stride + (d - 1)] + pf.pUnpaired[j];
      if (uJ > best) best = uJ;

      if (d > TURN) {
        const pIj = pMat[i * stride + d];
        if (pIj > 0.08) {
          const inner = d >= 2 ? dp[(i + 1) * stride + (d - 2)] : 0;
          const pairScore = gamma * pIj + inner;
          if (pairScore > best) best = pairScore;
        }
      }
      for (let k = i; k < j; k++) {
        const split = dp[i * stride + (k - i)] + dp[(k + 1) * stride + (j - (k + 1))];
        if (split > best) best = split;
      }
      dp[i * stride + d] = best;
    }
  }

  // Exterior DP for full length n when w < n - 1
  const ext = new Float64Array(n + 1);
  for (let j = 0; j < n; j++) {
    let best = ext[j] + pf.pUnpaired[j];
    const minI = Math.max(0, j - w);
    for (let i = minI; i <= j - TURN - 1; i++) {
      const pIj = pMat[i * stride + (j - i)];
      if (pIj > 0.08) {
        const cand = ext[i] + gamma * pIj + dp[(i + 1) * stride + (j - i - 2)];
        if (cand > best) best = cand;
      }
    }
    ext[j + 1] = best;
  }

  const chars = new Array<string>(n).fill('.');
  const traceSub = (i: number, j: number) => {
    if (i >= j) return;
    const d = j - i;
    const cur = dp[i * stride + d];
    if (Math.abs(cur - (dp[(i + 1) * stride + (d - 1)] + pf.pUnpaired[i])) < 1e-9) {
      traceSub(i + 1, j);
      return;
    }
    if (Math.abs(cur - (dp[i * stride + (d - 1)] + pf.pUnpaired[j])) < 1e-9) {
      traceSub(i, j - 1);
      return;
    }
    if (d > TURN) {
      const pIj = pMat[i * stride + d];
      const inner = d >= 2 ? dp[(i + 1) * stride + (d - 2)] : 0;
      if (pIj > 0.08 && Math.abs(cur - (gamma * pIj + inner)) < 1e-9) {
        chars[i] = '(';
        chars[j] = ')';
        traceSub(i + 1, j - 1);
        return;
      }
    }
    for (let k = i; k < j; k++) {
      const split = dp[i * stride + (k - i)] + dp[(k + 1) * stride + (j - (k + 1))];
      if (Math.abs(cur - split) < 1e-9) {
        traceSub(i, k);
        traceSub(k + 1, j);
        return;
      }
    }
  };

  let j = n - 1;
  while (j >= 0) {
    if (Math.abs(ext[j + 1] - (ext[j] + pf.pUnpaired[j])) < 1e-9) {
      j--;
      continue;
    }
    const minI = Math.max(0, j - w);
    let matched = false;
    for (let i = minI; i <= j - TURN - 1; i++) {
      const pIj = pMat[i * stride + (j - i)];
      if (pIj > 0.08) {
        const cand = ext[i] + gamma * pIj + dp[(i + 1) * stride + (j - i - 2)];
        if (Math.abs(ext[j + 1] - cand) < 1e-9) {
          chars[i] = '(';
          chars[j] = ')';
          traceSub(i + 1, j - 1);
          j = i - 1;
          matched = true;
          break;
        }
      }
    }
    if (!matched) j--;
  }

  return chars.join('');
}

// First-principles in-line hydrolysis propensity (exact port of rust/src/hydrolysis.rs)
const BASE_SUSCEPT = [1.0, 1.05, 0.9, 0.65, 1.45]; // N, A, C, G, U
const DINUC_MOD = [
  [1.0, 1.0, 1.0, 1.0, 1.0],
  [1.0, 1.05, 0.95, 0.85, 1.0],
  [1.0, 1.35, 0.85, 0.8, 0.95],
  [1.0, 0.9, 0.75, 0.7, 0.85],
  [1.0, 1.65, 1.05, 1.0, 1.2],
];

export function mechanisticHydrolysisProfile(seq: string, pf: PartitionResult): number[] {
  const { enc } = encodeSequence(seq);
  const n = enc.length;
  const rates = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const b = enc[i];
    const bNext = i + 1 < n ? enc[i + 1] : 0;
    const confAccess =
      1.0 * pf.pHp[i] +
      1.15 * pf.pBulge[i] +
      1.1 * pf.pInt[i] +
      0.95 * pf.pMl[i] +
      0.85 * pf.pExt[i] +
      0.22 * pf.pPairedClosing[i] +
      0.04 * pf.pPairedDeep[i];
    const neighborUnp = i + 1 < n ? 0.7 + 0.3 * pf.pUnpaired[i + 1] : 0.85;
    rates[i] = confAccess * neighborUnp * BASE_SUSCEPT[b] * DINUC_MOD[b][bNext];
  }
  return rates;
}

export interface SequenceStats {
  length: number;
  gcPct: number;
  uPct: number;
  upaCount: number;
  cpaCount: number;
  maxHomopolymer: number;
  maxHomopolymerBase: string;
  maxHomopolymerPos: number; // 1-indexed start
}

export function computeSequenceStats(seq: string): SequenceStats {
  const n = seq.length;
  if (n === 0) {
    return {
      length: 0,
      gcPct: 0,
      uPct: 0,
      upaCount: 0,
      cpaCount: 0,
      maxHomopolymer: 0,
      maxHomopolymerBase: '',
      maxHomopolymerPos: 1,
    };
  }
  let gc = 0;
  let u = 0;
  let upa = 0;
  let cpa = 0;
  let curRun = 1;
  let curStart = 0;
  let maxRun = 1;
  let maxBase = seq[0];
  let maxPos = 1;

  for (let i = 0; i < n; i++) {
    const ch = seq[i];
    if (ch === 'G' || ch === 'C') gc++;
    if (ch === 'U') u++;
    if (i + 1 < n) {
      const nxt = seq[i + 1];
      if (ch === 'U' && nxt === 'A') upa++;
      if (ch === 'C' && nxt === 'A') cpa++;
    }
    if (i > 0) {
      if (ch === seq[i - 1]) {
        curRun++;
      } else {
        curRun = 1;
        curStart = i;
      }
      if (curRun > maxRun) {
        maxRun = curRun;
        maxBase = ch;
        maxPos = curStart + 1;
      }
    }
  }

  return {
    length: n,
    gcPct: (gc * 100) / n,
    uPct: (u * 100) / n,
    upaCount: upa,
    cpaCount: cpa,
    maxHomopolymer: maxRun,
    maxHomopolymerBase: maxBase,
    maxHomopolymerPos: maxPos,
  };
}

// Standard genetic code for lossless synonymous codon suggestions
const CODON_TABLE: Record<string, string> = {
  UUU: 'F', UUC: 'F', UUA: 'L', UUG: 'L',
  CUU: 'L', CUC: 'L', CUA: 'L', CUG: 'L',
  AUU: 'I', AUC: 'I', AUA: 'I', AUG: 'M',
  GUU: 'V', GUC: 'V', GUA: 'V', GUG: 'V',
  UCU: 'S', UCC: 'S', UCA: 'S', UCG: 'S', AGU: 'S', AGC: 'S',
  CCU: 'P', CCC: 'P', CCA: 'P', CCG: 'P',
  ACU: 'T', ACC: 'T', ACA: 'T', ACG: 'T',
  GCU: 'A', GCC: 'A', GCA: 'A', GCG: 'A',
  UAU: 'Y', UAC: 'Y', UAA: '*', UAG: '*', UGA: '*',
  CAU: 'H', CAC: 'H', CAA: 'Q', CAG: 'Q',
  AAU: 'N', AAC: 'N', AAA: 'K', AAG: 'K',
  GAU: 'D', GAC: 'D', GAA: 'E', GAG: 'E',
  UGU: 'C', UGC: 'C', UGG: 'W',
  CGU: 'R', CGC: 'R', CGA: 'R', CGG: 'R', AGA: 'R', AGG: 'R',
  GGU: 'G', GGC: 'G', GGA: 'G', GGG: 'G',
};

const SYNONYMS_BY_AA: Record<string, string[]> = {};
for (const [codon, aa] of Object.entries(CODON_TABLE)) {
  if (!SYNONYMS_BY_AA[aa]) SYNONYMS_BY_AA[aa] = [];
  SYNONYMS_BY_AA[aa].push(codon);
}

export interface CodonSwapSuggestion {
  codonIndex: number; // 1-indexed
  currentCodon: string;
  suggestedCodon: string | null;
  aminoAcid: string;
  shortAction: string;
  tooltipDetail: string;
}

export function suggestCodonSwap(seq: string, ntIndex0: number): CodonSwapSuggestion {
  const codonIdx0 = Math.floor(ntIndex0 / 3);
  const start = codonIdx0 * 3;
  if (start + 3 > seq.length) {
    return {
      codonIndex: codonIdx0 + 1,
      currentCodon: seq.slice(start),
      suggestedCodon: null,
      aminoAcid: '?',
      shortAction: `Position nt ${ntIndex0 + 1} terminal base`,
      tooltipDetail: 'Terminal nucleotides near the 3\' end do not form a complete codon.',
    };
  }
  const codon = seq.slice(start, start + 3);
  const aa = CODON_TABLE[codon] ?? '?';
  const syns = SYNONYMS_BY_AA[aa] ?? [codon];

  if (codonIdx0 < 5) {
    return {
      codonIndex: codonIdx0 + 1,
      currentCodon: codon,
      suggestedCodon: null,
      aminoAcid: aa,
      shortAction: `Keep 5' codon ${codonIdx0 + 1} open`,
      tooltipDetail: `Codon ${codonIdx0 + 1} (${codon} → ${aa}) lies inside the 5'-AUG initiation window; keeping it weakly paired preserves ribosome docking.`,
    };
  }

  const gcOf = (c: string) => (c.match(/[GC]/g) ?? []).length;
  const curGc = gcOf(codon);
  const alt = syns
    .filter((c) => c !== codon)
    .sort((a, b) => gcOf(b) - gcOf(a) || (b.includes('UA') ? 0 : 1) - (a.includes('UA') ? 0 : 1))[0];

  if (alt && gcOf(alt) > curGc) {
    return {
      codonIndex: codonIdx0 + 1,
      currentCodon: codon,
      suggestedCodon: alt,
      aminoAcid: aa,
      shortAction: `Shield with codon ${codonIdx0 + 1} G–C swap`,
      tooltipDetail: `Swapping codon ${codonIdx0 + 1} from ${codon} to ${alt} keeps amino acid ${aa} 100% identical while raising local G–C pairing capacity against 50°C unfolding.`,
    };
  }
  if (alt) {
    return {
      codonIndex: codonIdx0 + 1,
      currentCodon: codon,
      suggestedCodon: alt,
      aminoAcid: aa,
      shortAction: `Pair-tune codon ${codonIdx0 + 1} (${codon}→${alt})`,
      tooltipDetail: `Synonymous swap ${codon} → ${alt} (amino acid ${aa}) lets the downstream partner codon lock into a complementary stem without altering the protein.`,
    };
  }
  return {
    codonIndex: codonIdx0 + 1,
    currentCodon: codon,
    suggestedCodon: null,
    aminoAcid: aa,
    shortAction: `Stabilize partner opposite codon ${codonIdx0 + 1}`,
    tooltipDetail: `${codon} (${aa}) has a single codon; ThermoRNA pairs it by tuning the opposite complementary codon across the stem.`,
  };
}

export type DominantStateKey =
  | 'deep_stem'
  | 'stem_edge'
  | 'hairpin'
  | 'internal'
  | 'bulge'
  | 'junction'
  | 'external';

export const STATE_LABELS: Record<DominantStateKey, string> = {
  deep_stem: 'Deep stem',
  stem_edge: 'Stem edge',
  hairpin: 'Hairpin loop',
  internal: 'Internal loop',
  bulge: 'Bulge',
  junction: 'Junction',
  external: "Open 5' tail",
};

export function classifyDominantState(probs: {
  deep: number;
  close: number;
  hp: number;
  int: number;
  bulge: number;
  ml: number;
  ext: number;
}): DominantStateKey {
  const entries: Array<[DominantStateKey, number]> = [
    ['deep_stem', probs.deep],
    ['stem_edge', probs.close],
    ['hairpin', probs.hp],
    ['internal', probs.int],
    ['bulge', probs.bulge],
    ['junction', probs.ml],
    ['external', probs.ext],
  ];
  entries.sort((a, b) => b[1] - a[1]);
  return entries[0][0];
}

export interface CustomScoredRna {
  sequence: string;
  lengthNt: number;
  stats: SequenceStats;
  aup24: number;
  aup37: number;
  aup50: number;
  ensembleDg37: number;
  ensembleDg50: number;
  dg5pInit: number;
  hydPerNt37: number;
  hydPerNt50: number;
  estShelfLife50: number; // relative to typical unstructured ~0.415 hyd/nt mRNA baseline
  maxConservationError: number;
  defaultFocusNt: number;
  windowLength: number;
  mfeStructure: string;
  p24: number[];
  p37: number[];
  p50: number[];
  pDeep: number[];
  pClose: number[];
  pHp: number[];
  pInt: number[];
  pBulge: number[];
  pMl: number[];
  pExt: number[];
  hyd37: number[];
}

/**
 * Live browser Turner-2004 multi-temperature (24°C, 37°C, 50°C) partition-function scorer
 * for any user-supplied RNA sequence.
 */
export function scoreCustomRna(seq: string): CustomScoredRna {
  const stats = computeSequenceStats(seq);
  const n = seq.length;
  // Fold up to 120 nt display window exactly (or up to 160 nt banded) to stay instant in browser
  const windowSeq = n > 120 ? seq.slice(0, 120) : seq;
  const maxSpan = windowSeq.length <= 120 ? 0 : 80;
  const maxLoop = windowSeq.length <= 120 ? 18 : 14;

  const pf24 = foldPartition(windowSeq, 24.0, { maxSpan, maxLoop, bppCutoff: 1e-3 });
  const pf37 = foldPartition(windowSeq, 37.0, { maxSpan, maxLoop, bppCutoff: 1e-3 });
  const pf50 = foldPartition(windowSeq, 50.0, { maxSpan, maxLoop, bppCutoff: 1e-3 });

  const initSeq = seq.slice(0, Math.min(42, n));
  const pf5p = foldPartition(initSeq, 37.0, { maxSpan: 0, maxLoop: 18, bppCutoff: 1e-2 });

  const hyd37 = mechanisticHydrolysisProfile(windowSeq, pf37);
  const hyd50 = mechanisticHydrolysisProfile(windowSeq, pf50);
  const hydPerNt37 = hyd37.reduce((a, b) => a + b, 0) / windowSeq.length;
  const hydPerNt50 = hyd50.reduce((a, b) => a + b, 0) / windowSeq.length;

  // Relative 50C shelf-life index compared against typical CAI-Optimal mRNA (~0.405 hyd/nt at 50C)
  const estShelfLife50 = Math.max(0.5, Math.min(2.5, 0.405 / Math.max(0.12, hydPerNt50)));

  const mfeStructure = meaStructureFromPartition(pf37);

  // Pick top thermally responsive exposed base in window
  let defaultFocusNt = Math.min(windowSeq.length, Math.max(1, Math.floor(windowSeq.length * 0.45)));
  let bestScore = -1;
  const lo = Math.min(10, Math.floor(windowSeq.length * 0.15));
  const hi = Math.max(lo + 1, windowSeq.length - 5);
  for (let i = lo; i < hi; i++) {
    const u24 = pf24.pUnpaired[i];
    const u37 = pf37.pUnpaired[i];
    const u50 = pf50.pUnpaired[i];
    const delta = Math.max(0, u50 - u24);
    const sc = (0.3 + delta * 3.0) * u50 * (0.4 + pf37.pInt[i] + pf37.pHp[i] + pf37.pBulge[i]);
    if (sc > bestScore && u37 > 0.25) {
      bestScore = sc;
      defaultFocusNt = i + 1;
    }
  }

  return {
    sequence: seq,
    lengthNt: n,
    stats,
    aup24: pf24.aup,
    aup37: pf37.aup,
    aup50: pf50.aup,
    ensembleDg37: pf37.ensembleDg,
    ensembleDg50: pf50.ensembleDg,
    dg5pInit: pf5p.ensembleDg,
    hydPerNt37,
    hydPerNt50,
    estShelfLife50,
    maxConservationError: Math.max(
      pf24.maxConservationError,
      pf37.maxConservationError,
      pf50.maxConservationError,
    ),
    defaultFocusNt,
    windowLength: windowSeq.length,
    mfeStructure,
    p24: pf24.pUnpaired,
    p37: pf37.pUnpaired,
    p50: pf50.pUnpaired,
    pDeep: pf37.pPairedDeep,
    pClose: pf37.pPairedClosing,
    pHp: pf37.pHp,
    pInt: pf37.pInt,
    pBulge: pf37.pBulge,
    pMl: pf37.pMl,
    pExt: pf37.pExt,
    hyd37,
  };
}

export interface StemBulge {
  side: 'left' | 'right' | 'both';
  ntStart: number; // 1-indexed
  size: number;
  fracAlongStem: number; // 0..1 from bottom to top
  prob37: number;
}

export interface StructuralDomain {
  start: number; // 0-indexed inclusive
  end: number; // 0-indexed inclusive
  pairCount: number;
  stemPairs: number; // pairs in the basal stem before branching/apical loop
  branchCount: number; // 1 = hairpin, >=2 = multi-branch clover
  maxDepth: number;
  meanUnpaired37: number;
  meanUnpaired50: number;
  hotspotNt: number; // 1-indexed
  hotspotProb37: number;
  bulges: StemBulge[];
  children: StructuralDomain[];
}

/**
 * Recursively parse a dot-bracket secondary structure into a hierarchical tree of
 * RNA stem-loops, internal bulges, and multi-branch clovers aligned 1-to-1 with
 * their exact sequence coordinates.
 */
export function parseStructuralDomains(
  structure: string,
  p37: number[],
  p50: number[],
): {
  open5pEnd: number; // number of open leading bases before first stem
  domains: StructuralDomain[];
} {
  const n = structure.length;
  const pairOf = new Int32Array(n).fill(-1);
  const stack: number[] = [];
  for (let i = 0; i < n; i++) {
    const ch = structure[i];
    if (ch === '(') {
      stack.push(i);
    } else if (ch === ')' && stack.length > 0) {
      const l = stack.pop()!;
      pairOf[l] = i;
      pairOf[i] = l;
    }
  }

  let open5pEnd = 0;
  while (open5pEnd < n && pairOf[open5pEnd] === -1) {
    open5pEnd++;
  }

  const immediateChildren = (lo: number, hi: number): Array<[number, number]> => {
    const res: Array<[number, number]> = [];
    let c = lo;
    while (c <= hi) {
      if (pairOf[c] > c && pairOf[c] <= hi) {
        res.push([c, pairOf[c]]);
        c = pairOf[c] + 1;
      } else {
        c++;
      }
    }
    return res;
  };

  const buildNode = (start: number, end: number): StructuralDomain => {
    let pairCount = 0;
    let depth = 0;
    let maxDepth = 0;
    let sum37 = 0;
    let sum50 = 0;
    let hotspotNt = start + 1;
    let hotspotProb37 = -1;

    for (let idx = start; idx <= end; idx++) {
      if (structure[idx] === '(') {
        pairCount++;
        depth++;
        if (depth > maxDepth) maxDepth = depth;
      } else if (structure[idx] === ')') {
        depth--;
      }
      const u37 = p37[idx] ?? 0;
      const u50 = p50[idx] ?? 0;
      sum37 += u37;
      sum50 += u50;
      if (u37 > hotspotProb37) {
        hotspotProb37 = u37;
        hotspotNt = idx + 1;
      }
    }

    // Walk up the basal stem through stacks, bulges, and internal loops until hairpin or multiloop split
    let l = start;
    let r = end;
    let stemPairs = 1;
    const rawBulges: Array<{ side: 'left' | 'right' | 'both'; ntStart: number; size: number; step: number; prob37: number }> = [];

    while (l < r) {
      const kids = immediateChildren(l + 1, r - 1);
      if (kids.length === 1) {
        const [cl, cr] = kids[0];
        const leftGap = cl - l - 1;
        const rightGap = r - cr - 1;
        if (leftGap > 0 || rightGap > 0) {
          let maxP = 0;
          let ntS = l + 2;
          for (let t = l + 1; t < cl; t++) {
            if ((p37[t] ?? 0) > maxP) {
              maxP = p37[t] ?? 0;
              ntS = t + 1;
            }
          }
          for (let t = cr + 1; t < r; t++) {
            if ((p37[t] ?? 0) > maxP) {
              maxP = p37[t] ?? 0;
              ntS = t + 1;
            }
          }
          if (leftGap + rightGap >= 2 || maxP >= 0.45) {
            rawBulges.push({
              side: leftGap > 0 && rightGap > 0 ? 'both' : leftGap > 0 ? 'left' : 'right',
              ntStart: ntS,
              size: leftGap + rightGap,
              step: stemPairs,
              prob37: maxP,
            });
          }
        }
        l = cl;
        r = cr;
        stemPairs++;
      } else {
        const childDomains = kids.map(([cl, cr]) => buildNode(cl, cr));
        const bulges: StemBulge[] = rawBulges.map((b) => ({
          side: b.side,
          ntStart: b.ntStart,
          size: b.size,
          fracAlongStem: b.step / Math.max(2, stemPairs + 1),
          prob37: b.prob37,
        }));
        const span = end - start + 1;
        return {
          start,
          end,
          pairCount,
          stemPairs,
          branchCount: Math.max(1, childDomains.length),
          maxDepth,
          meanUnpaired37: sum37 / span,
          meanUnpaired50: sum50 / span,
          hotspotNt,
          hotspotProb37,
          bulges,
          children: childDomains,
        };
      }
    }

    const span = end - start + 1;
    return {
      start,
      end,
      pairCount,
      stemPairs,
      branchCount: 1,
      maxDepth,
      meanUnpaired37: sum37 / span,
      meanUnpaired50: sum50 / span,
      hotspotNt,
      hotspotProb37,
      bulges: [],
      children: [],
    };
  };

  const domains: StructuralDomain[] = [];
  for (const [s, e] of immediateChildren(open5pEnd, n - 1)) {
    domains.push(buildNode(s, e));
  }

  return { open5pEnd, domains };
}
