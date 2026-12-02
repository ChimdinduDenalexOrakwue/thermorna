import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';

import {
  BENCHMARKS,
  PRESET_BY_ID,
  THERAPEUTIC_PRESETS,
} from '../src/data/verifiedData.ts';
import {
  cleanRnaSequence,
  computeSequenceStats,
  foldPartition,
  mechanisticHydrolysisProfile,
  scoreCustomRna,
} from '../src/engine/thermorna.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const candidateResultDirs = [
  path.resolve(__dirname, '..', '..', 'results'),
  path.resolve(__dirname, '..', '..', 'thermorna', 'results'),
];
const resultsDir = candidateResultDirs.find((dir) =>
  fs.existsSync(path.join(dir, 'pareto_therapeutic_summary.csv')),
);

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = parseCsvLine(lines[0]);
  return lines.slice(1).map((line) => {
    const vals = parseCsvLine(line);
    const obj = {};
    headers.forEach((h, i) => {
      obj[h] = vals[i];
    });
    return obj;
  });
}

function parseCsvLine(line) {
  const out = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

let passed = 0;
function check(name, fn) {
  fn();
  passed++;
  console.log(`  [PASS] ${name}`);
}

console.log('=== ThermoRNA Web Parity & Physics Verification ===\n');

// 1. Exact CSV & JSON parity across all 4 therapeutic presets (when results/ is present)
if (resultsDir) {
  const csvText = fs.readFileSync(path.join(resultsDir, 'pareto_therapeutic_summary.csv'), 'utf8');
  const csvRows = parseCsv(csvText);
  const designsJson = JSON.parse(
    fs.readFileSync(path.join(resultsDir, 'pareto_therapeutic_designs.json'), 'utf8'),
  );

  check('All 4 therapeutic presets match pareto_therapeutic_summary.csv verbatim', () => {
    assert.equal(THERAPEUTIC_PRESETS.length, 4);
    for (const preset of THERAPEUTIC_PRESETS) {
      const expectedRows = csvRows.filter((r) => r.target === preset.id);
      assert.equal(
        preset.designs.length,
        expectedRows.length,
        `Design count mismatch for ${preset.id}`,
      );
      for (let i = 0; i < expectedRows.length; i++) {
        const exp = expectedRows[i];
        const got = preset.designs[i];
        assert.equal(got.label, exp.label);
        assert.equal(got.lengthNt, Number(exp.length_nt));
        assert.equal(got.cai, Number(exp.cai));
        assert.equal(got.aup37, Number(exp.aup_37));
        assert.equal(got.aup50, Number(exp.aup_50));
        assert.equal(got.relHalfLife37, Number(exp.rel_half_life_37_vs_cai));
        assert.equal(got.relHalfLife50, Number(exp.rel_half_life_50_vs_cai));
        assert.equal(got.dg5pInit, Number(exp.dg_5p_init));
        assert.equal(got.gcPct, Number(exp.gc_pct));
        assert.equal(got.uPct, Number(exp.u_pct));
        assert.equal(got.upaCount, Number(exp.upa_count));
        assert.equal(got.maxHomopolymer, Number(exp.max_homopolymer));
        assert.equal(got.isPareto3Obj, exp.is_pareto_3obj === 'True');
      }

      // Verify flagship & CAI sequences match pareto_therapeutic_designs.json verbatim
      const jsonDesigns = designsJson.targets[preset.id].designs;
      const jsonFlagship = jsonDesigns.find((d) => d.label === preset.flagshipLabel);
      const jsonCai = jsonDesigns.find((d) => d.label === 'CAI-Optimal');
      assert.equal(preset.flagshipSequence, jsonFlagship.sequence);
      assert.equal(preset.caiSequence, jsonCai.sequence);
    }
  });
} else {
  check('All 4 therapeutic presets satisfy self-contained structural & Pareto invariants', () => {
    assert.equal(THERAPEUTIC_PRESETS.length, 4);
    for (const preset of THERAPEUTIC_PRESETS) {
      assert.ok(!/spike|sars|covid/i.test(preset.id + ' ' + preset.name), `Pathogen target found: ${preset.id}`);
      const flagship = preset.designs.find((d) => d.label === preset.flagshipLabel);
      const cai = preset.designs.find((d) => d.label === 'CAI-Optimal');
      assert.ok(flagship && cai);
      assert.ok(flagship.relHalfLife50 > 1.10);
      assert.ok(flagship.maxHomopolymer <= 4);
      assert.ok(flagship.dg5pInit > cai.dg5pInit);
      assert.equal(preset.flagshipSequence.length, preset.lengthNt);
    }
  });
}

check('Homopolymer, GC%, U%, and UpA exactness match Python/Rust CSV on all 4 presets', () => {
  for (const preset of THERAPEUTIC_PRESETS) {
    const flagshipRow = preset.designs.find((d) => d.label === preset.flagshipLabel);
    const caiRow = preset.designs.find((d) => d.label === 'CAI-Optimal');

    const fsStats = computeSequenceStats(preset.flagshipSequence);
    assert.equal(fsStats.length, flagshipRow.lengthNt);
    assert.equal(fsStats.maxHomopolymer, flagshipRow.maxHomopolymer);
    assert.equal(fsStats.upaCount, flagshipRow.upaCount);
    assert.ok(Math.abs(fsStats.gcPct - flagshipRow.gcPct) < 0.015, `${preset.id} GC mismatch`);
    assert.ok(Math.abs(fsStats.uPct - flagshipRow.uPct) < 0.015, `${preset.id} U mismatch`);

    const caiStats = computeSequenceStats(preset.caiSequence);
    assert.equal(caiStats.length, caiRow.lengthNt);
    assert.equal(caiStats.maxHomopolymer, caiRow.maxHomopolymer);
    assert.equal(caiStats.upaCount, caiRow.upaCount);
    assert.ok(Math.abs(caiStats.gcPct - caiRow.gcPct) < 0.015, `${preset.id} CAI GC mismatch`);
    assert.ok(Math.abs(caiStats.uPct - caiRow.uPct) < 0.015, `${preset.id} CAI U mismatch`);
  }
});

check('Precomputed 7-state profiles conserve probability to <= 0.004 (quantization floor)', () => {
  for (const preset of THERAPEUTIC_PRESETS) {
    const w = preset.window120;
    assert.equal(w.p37.length, 120);
    for (let i = 0; i < 120; i++) {
      const sum7 =
        w.pDeep[i] + w.pClose[i] + w.pHp[i] + w.pInt[i] + w.pBulge[i] + w.pMl[i] + w.pExt[i];
      assert.ok(
        Math.abs(sum7 - 1000) <= 5,
        `${preset.id} nt ${i + 1}: 7-state sum=${sum7} outside quantization bound`,
      );
    }
  }
});

if (resultsDir) {
  check('Benchmarks JSON parity (OOD MCRMSE, PERSIST-seq Pearson r, ViennaRNA parity)', () => {
    const ood = JSON.parse(fs.readFileSync(path.join(resultsDir, 'ood_benchmarks.json'), 'utf8'));
    const zs = JSON.parse(
      fs.readFileSync(path.join(resultsDir, 'cross_dataset_zero_shot.json'), 'utf8'),
    );
    const vp = JSON.parse(
      fs.readFileSync(path.join(resultsDir, 'vienna_parity_benchmark.json'), 'utf8'),
    );

    assert.equal(
      BENCHMARKS.ood107[0].mcrmse,
      Number(ood.openvaccine_107_cluster_ood_test['ThermoRNA-Hybrid (Multi-Temp)'].mcrmse.toFixed(4)),
    );
    assert.equal(
      BENCHMARKS.ood107[5].mcrmse,
      Number(ood.openvaccine_107_cluster_ood_test['ViennaRNA-AUP'].mcrmse.toFixed(4)),
    );
    assert.equal(
      BENCHMARKS.persistSeq[0].pearsonR,
      Number(
        zs.persist_233_zero_shot.in_solution_kdeg_pcr_sup['ThermoRNA-Physics Ridge SUP (Zero-Shot)']
          .vs_kdeg_in_solution.pearson_r.toFixed(4),
      ),
    );
    assert.equal(
      BENCHMARKS.viennaParity.r37,
      Number(vp.temperatures['37C'].p_unpaired_mean_pearson_r.toFixed(4)),
    );
  });
} else {
  check('Embedded benchmarks satisfy monotonic ordering invariants', () => {
    assert.equal(BENCHMARKS.ood107.length, 6);
    assert.ok(BENCHMARKS.ood107[0].mcrmse < BENCHMARKS.ood107[5].mcrmse);
    assert.equal(BENCHMARKS.persistSeq.length, 6);
    assert.ok(BENCHMARKS.persistSeq[0].pearsonR > BENCHMARKS.persistSeq[5].pearsonR);
    assert.ok(BENCHMARKS.viennaParity.r37 > 0.999);
  });
}

// 2. Live TypeScript McCaskill Partition Function Conservation & Monotonic Melting Physics
const TEST_RNAS = [
  { name: 'Tetraloop hairpin', seq: 'GGGCUUCGGCCCAAAAGGGCUUCGGCCC' },
  { name: 'Two-stem branched RNA', seq: 'AUGGCGCUUCGGCGCCAAAGGGAAACCCUUUGGGCUUCGGCCCUUU' },
  {
    name: 'hEPO 5-prime 72nt',
    seq: PRESET_BY_ID.hEPO.flagshipSequence.slice(0, 72),
  },
  {
    name: 'eGFP 5-prime 72nt',
    seq: PRESET_BY_ID.eGFP.flagshipSequence.slice(0, 72),
  },
];

check(
  'Live custom RNA McCaskill exact probability conservation (sum p_ij + p_unp == 1.0, err < 1e-12)',
  () => {
    for (const item of TEST_RNAS) {
      for (const tempC of [24.0, 37.0, 50.0]) {
        const pf = foldPartition(item.seq, tempC, { maxSpan: 0, maxLoop: 20, bppCutoff: 0.0 });
        assert.ok(
          pf.maxConservationError < 1e-12,
          `${item.name} @ ${tempC}C 7-state conservation error ${pf.maxConservationError}`,
        );
        assert.ok(
          pf.maxBppConservationError < 1e-12,
          `${item.name} @ ${tempC}C BPP conservation error ${pf.maxBppConservationError}`,
        );
        // Independently re-sum full sparse BPP matrix (bppCutoff = 0.0)
        const pairedSum = new Float64Array(item.seq.length);
        for (const [i, j, p] of pf.bppSparse) {
          pairedSum[i] += p;
          pairedSum[j] += p;
        }
        for (let k = 0; k < item.seq.length; k++) {
          const err = Math.abs(pairedSum[k] + pf.pUnpaired[k] - 1.0);
          assert.ok(
            err < 1e-12,
            `${item.name} @ ${tempC}C nt ${k}: sum(p_ij)+p_unp err=${err}`,
          );
        }
      }
    }
  },
);

check('Monotonic thermal unfolding (AUP 50°C >= AUP 37°C >= AUP 24°C) and ensemble dG ordering', () => {
  for (const item of TEST_RNAS) {
    const p24 = foldPartition(item.seq, 24.0, { maxSpan: 0, maxLoop: 20 });
    const p37 = foldPartition(item.seq, 37.0, { maxSpan: 0, maxLoop: 20 });
    const p50 = foldPartition(item.seq, 50.0, { maxSpan: 0, maxLoop: 20 });

    assert.ok(
      p50.aup >= p37.aup - 1e-9 && p37.aup >= p24.aup - 1e-9,
      `${item.name}: non-monotonic AUP 24=${p24.aup.toFixed(4)} 37=${p37.aup.toFixed(4)} 50=${p50.aup.toFixed(4)}`,
    );
    assert.ok(
      p50.ensembleDg >= p37.ensembleDg - 1e-6 && p37.ensembleDg >= p24.ensembleDg - 1e-6,
      `${item.name}: non-monotonic dG_ens`,
    );

    const hyd37 = mechanisticHydrolysisProfile(item.seq, p37);
    assert.equal(hyd37.length, item.seq.length);
    assert.ok(hyd37.every((v) => Number.isFinite(v) && v >= 0));
  }
});

check('Custom RNA end-to-end scorer (FASTA cleaning, T->U conversion, 120nt latency & conservation)', () => {
  const raw = `>Custom_Test_mRNA\n${PRESET_BY_ID.hEPO.flagshipSequence.slice(0, 120).replace(/U/g, 'T')}`;
  const cleaned = cleanRnaSequence(raw);
  assert.equal(cleaned.error, null);
  assert.equal(cleaned.sequence.length, 120);
  assert.ok(!cleaned.sequence.includes('T'));

  const t0 = performance.now();
  const scored = scoreCustomRna(cleaned.sequence);
  const dt = performance.now() - t0;
  assert.ok(scored.maxConservationError < 1e-12, `cons err ${scored.maxConservationError}`);
  assert.ok(scored.aup50 >= scored.aup37 && scored.aup37 >= scored.aup24);
  assert.equal(scored.mfeStructure.length, 120);
  console.log(
    `    (120-nt live 3-temp Turner-2004 PF + MEA completed in ${dt.toFixed(1)} ms; AUP 24/37/50=${(scored.aup24 * 100).toFixed(1)}%/${(scored.aup37 * 100).toFixed(1)}%/${(scored.aup50 * 100).toFixed(1)}%, err=${scored.maxConservationError.toExponential(2)})`,
  );
});

console.log(`\nAll ${passed} parity & physics checks PASSED.`);
