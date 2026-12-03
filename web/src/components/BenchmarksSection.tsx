import { BENCHMARKS, THERAPEUTIC_PRESETS, type TargetId } from '../data/verifiedData.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

interface BenchmarksSectionProps {
  activeTargetId: TargetId;
  onSelectTarget: (id: TargetId) => void;
}

const BAR_COLORS: Record<string, string> = {
  pine: '#16735B',
  pineSoft: '#3D8F78',
  ink: '#47505E',
  cobalt: '#2457C5',
  muted: '#A3ABB8',
  terracottaMuted: '#C98A7C',
};

export function BenchmarksSection({ activeTargetId, onSelectTarget }: BenchmarksSectionProps) {
  const maxOod = 0.46;
  const maxPersist = 1.0;

  return (
    <section id="benchmarks" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="section-heading-stack">
            <div className="heading-with-tip">
              <h2 className="section-title">Tested on real lab data</h2>
              <InfoTooltip
                ariaLabel="About lab data tests"
                align="left"
                content="Checked on unseen RNA groups from OpenVaccine (238 test RNAs across 89 clusters, zero overlap) and real lab breakdown rates on 193 full-length PERSIST-seq mRNAs. Computer-modeled codon designs sit in a separate table below."
              />
            </div>
            <p className="section-intro">
              We tested ThermoRNA on RNA strands it never saw in training, then checked how well it tracks real lab breakdown rates.
            </p>
          </div>

          <div className="parity-badge-row">
            <span className="parity-badge mono">
              Pure Rust · r = {BENCHMARKS.viennaParity.r37.toFixed(4)} vs. ViennaRNA
            </span>
            <InfoTooltip
              ariaLabel="About pure Rust match"
              align="right"
              content="Safe Rust engine (zero unsafe code) matching ViennaRNA 2.8.0 at 24°C, 37°C, and 50°C. All 7 fold-shape chances sum to 100% within 1.42 × 10⁻¹⁴."
            />
          </div>
        </div>

        {/* Side-by-side Wet-Lab Assay Benchmark Cards */}
        <div className="bench-grid">
          {/* Left Card: OOD MCRMSE */}
          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Prediction error on new RNAs</span>
                <InfoTooltip
                  ariaLabel="About prediction error on new RNAs"
                  align="left"
                  content="Average error (MCRMSE, lower is better) across 238 unseen OpenVaccine-107 RNAs in 89 sequence clusters (no shared 18-base stretches, 5,000-bootstrap tests). Cuts error 44% vs. ViennaRNA and ~28% vs. size-matched sequence-only AI (p = 4e-4). On longer 130-nt RNAs (n = 1,172): 0.3677 vs. 0.4951."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">−44% vs. ViennaRNA</span>
            </div>

            <p className="plate-subtitle bench-card-desc">
              Tested on 238 unseen RNA strands from OpenVaccine. Shorter bars mean smaller errors.
            </p>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>MCRMSE (0–0.46) · lower is better</span>
            </div>

            <div className="bench-bar-list">
              {BENCHMARKS.ood107.map((row) => {
                const pct = Math.min(100, (row.mcrmse / maxOod) * 100);
                return (
                  <div key={row.label} className="bench-bar-row">
                    <span className={`bench-bar-name${row.highlight ? ' bold' : ''}`}>
                      {row.label}
                    </span>
                    <div className="bench-bar-track" aria-hidden="true">
                      <div
                        className="bench-bar-fill"
                        style={{
                          width: `${pct.toFixed(1)}%`,
                          background: BAR_COLORS[row.tone],
                        }}
                      />
                    </div>
                    <span
                      className={`bench-bar-val mono${row.highlight ? ' tone-pine' : ''}`}
                    >
                      {row.mcrmse.toFixed(4)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Card: PERSIST-seq Direct Transfer (Zero-Origin Scale) */}
          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Full-length mRNA breakdown (PERSIST-seq)</span>
                <InfoTooltip
                  ariaLabel="About PERSIST-seq lab test"
                  align="right"
                  content="Bars show Pearson r (0–1 scale, higher is better) against lab RT-PCR breakdown rates (k_deg/hr) on 193 full-length mRNAs (504–1,588 nt, Leppek et al. 2022) with zero fine-tuning. Pearson 95% confidence intervals overlap the top baseline (Nullrecurrent). Separately, ThermoRNA leads on Spearman rank order (Spearman rank-order p = 0.040 for Physics and Spearman p = 0.036 for Hybrid vs. Nullrecurrent)."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">r = 0.7739 zero-shot</span>
            </div>

            <p className="plate-subtitle bench-card-desc">
              Trained on short 107-nt RNAs, then tested on 193 full-length lab mRNAs. Longer bars match better.
            </p>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>Pearson r (0–1 scale) · higher is better</span>
            </div>

            <div className="bench-bar-list">
              {BENCHMARKS.persistSeq.map((row) => {
                const pct = Math.max(0, Math.min(100, (row.pearsonR / maxPersist) * 100));
                return (
                  <div key={row.label} className="bench-bar-row">
                    <span className={`bench-bar-name${row.highlight ? ' bold' : ''}`}>
                      {row.label}
                    </span>
                    <div className="bench-bar-track" aria-hidden="true">
                      <div
                        className="bench-bar-fill"
                        style={{
                          width: `${pct.toFixed(1)}%`,
                          background: BAR_COLORS[row.tone],
                        }}
                      />
                    </div>
                    <span
                      className={`bench-bar-val mono${row.highlight ? ' tone-pine' : ''}`}
                    >
                      {row.pearsonR.toFixed(4)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Distinct Subsection: Modeled Codon Design Outputs (Separate from Wet-Lab Benchmarks) */}
        <div className="modeled-section-header">
          <div className="section-heading-stack">
            <div className="heading-with-tip">
              <h3 className="section-subtitle">Modeled codon designs (computer estimates)</h3>
              <InfoTooltip
                ariaLabel="About modeled codon designs"
                align="left"
                content="Computer estimates using Turner-2004 folding physics across four non-pathogen proteins (a fifth, Human Factor IX, is in the paper and Technical details drawer). Every ThermoRNA Pareto design keeps the exact protein, stays at ≤4 repeated letters, and keeps the 5' start open. Lab tests are still needed."
              />
            </div>
            <p className="section-intro">
              Click any protein row to load its design above. All stability gains are computer estimates, not proven lab shelf life.
            </p>
          </div>
          <span className="parity-badge mono">Computer estimates · not lab tested</span>
        </div>

        <div className="plate therapeutic-table-card">
          <div className="bench-card-header" style={{ marginBottom: 14 }}>
            <div className="bench-card-title">
              <span>Modeled 50°C stability estimates (4 non-pathogen proteins)</span>
              <InfoTooltip
                ariaLabel="About modeled stability table"
                align="left"
                content="Predicted 50°C water stability compared with standard human-codon mRNA (CAI-Optimal). These are modeled physics estimates, not freezer-free storage proof."
              />
            </div>
          </div>

          <div className="table-scroll">
            <table className="compact-table">
              <thead>
                <tr>
                  <th>Protein</th>
                  <th className="num">Modeled 50°C gain</th>
                  <th className="num">50°C loose loops</th>
                  <th className="num">
                    <span className="th-with-tip">
                      <span>5&apos; start gate (kcal/mol)</span>
                      <InfoTooltip
                        ariaLabel="About 5-prime start gate column"
                        align="right"
                        content="Folding energy of the first 42 letters around the AUG start signal. Warmer (less negative) values mean the start site stays open for cells to read."
                      />
                    </span>
                  </th>
                  <th className="num hide-mobile-col">Repeat limit</th>
                </tr>
              </thead>
              <tbody>
                {THERAPEUTIC_PRESETS.map((preset) => {
                  const flagship = preset.designs.find((d) => d.label === preset.flagshipLabel)!;
                  const cai = preset.designs.find((d) => d.label === 'CAI-Optimal')!;
                  const isActive = preset.id === activeTargetId;

                  return (
                    <tr
                      key={preset.id}
                      className={`therapeutic-row${isActive ? ' active' : ''}`}
                      onClick={() => {
                        onSelectTarget(preset.id);
                        document
                          .getElementById('try-it')
                          ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                      }}
                    >
                      <td>
                        <span className="target-cell-name preset-name-full">{preset.name}</span>
                        <span className="target-cell-name preset-name-short">{preset.shortName}</span>
                        {preset.modernaNote && (
                          <span className="target-cell-note mono">{preset.modernaNote}</span>
                        )}
                        <span className="target-cell-len mono">
                          {preset.lengthNt.toLocaleString()} nt
                        </span>
                      </td>
                      <td className="num mono tone-pine bold-num">
                        {flagship.relHalfLife50.toFixed(2)}×
                      </td>
                      <td className="num mono">
                        <span className="muted-num">{(cai.aup50 * 100).toFixed(1)}%</span>
                        <span className="table-arrow">→</span>
                        <span className="tone-ink bold-num">{(flagship.aup50 * 100).toFixed(1)}%</span>
                      </td>
                      <td className="num mono tone-cobalt">
                        <span className="desktop-only-inline">Open </span>
                        {flagship.dg5pInit.toFixed(1)}
                      </td>
                      <td className="num mono tone-pine hide-mobile-col">≤ 4 in a row</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
