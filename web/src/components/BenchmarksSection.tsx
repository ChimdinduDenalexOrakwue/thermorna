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
  const minPersist = 0.55;
  const maxPersist = 0.80;

  return (
    <section id="benchmarks" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Verified against lab experiments</h2>
            <InfoTooltip
              ariaLabel="About experimental verification"
              align="left"
              content="Evaluated on strictly held-out sequence clusters, full-length wet-lab PERSIST-seq mRNAs, and five clinical proteins with zero data overlap."
            />
          </div>

          <div className="parity-badge-row">
            <span className="parity-badge mono">
              Pure Rust · r = {BENCHMARKS.viennaParity.r37.toFixed(4)} vs. ViennaRNA
            </span>
            <InfoTooltip
              ariaLabel="About pure Rust parity"
              align="right"
              content="Memory-safe Rust (no unsafe) Turner-2004 McCaskill engine matching ViennaRNA 2.8.0 at 24°C/37°C/50°C; all 7 structural state probabilities sum to 1 within 1.42 × 10⁻¹⁴."
            />
          </div>
        </div>

        {/* Side-by-side Verified Benchmark Cards (Zero Microtext) */}
        <div className="bench-grid">
          {/* Left Card: OOD MCRMSE */}
          <div className="plate">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Degradation error on unseen RNAs</span>
                <InfoTooltip
                  ariaLabel="About held-out degradation error benchmark"
                  align="left"
                  content="Mean columnwise RMSE (MCRMSE; lower is better) across 238 held-out OpenVaccine-107 sequence clusters (5 assays, 5,000 bootstraps, no shared 18-base substrings). ThermoRNA Hybrid combines multi-temperature physics with neural attention; Physics uses gradient-boosted trees on loop physics; Linear uses Ridge regression. Cuts error 44% vs. ViennaRNA and 29% vs. sequence-only AI; on longer 130-nt held-out RNAs (n = 1,172): 0.3677 vs. 0.4951."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">−44% vs. ViennaRNA</span>
            </div>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>MCRMSE · lower is better</span>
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

          {/* Right Card: PERSIST-seq Direct Transfer */}
          <div className="plate">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Wet-lab half-life transfer (PERSIST-seq)</span>
                <InfoTooltip
                  ariaLabel="About PERSIST-seq wet-lab benchmark"
                  align="right"
                  content="Full-transcript Pearson correlation (r; higher is better) against wet-lab RT-PCR in-solution degradation rates (hr⁻¹) across 193 full-length therapeutic mRNAs (504–1,588 nt, Leppek et al. 2022). Trained strictly on short 107-nt OpenVaccine sequences with zero fine-tuning."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">#1 direct transfer</span>
            </div>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>Pearson r · higher is better</span>
            </div>

            <div className="bench-bar-list">
              {BENCHMARKS.persistSeq.map((row) => {
                const pct = Math.max(
                  14,
                  Math.min(100, ((row.pearsonR - minPersist) / (maxPersist - minPersist)) * 100),
                );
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

        {/* Bottom Table: Therapeutic Shelf-Life Gains */}
        <div className="plate therapeutic-table-card">
          <div className="bench-card-header" style={{ marginBottom: 14 }}>
            <div className="bench-card-title">
              <span>Therapeutic shelf-life gains</span>
              <InfoTooltip
                ariaLabel="About therapeutic shelf-life gains table"
                align="left"
                content="All synonymous trade-off designs encode the exact same amino-acid sequence, enforce Homopolymer ≤ 4 nt for clean synthesis, and keep the 5'-AUG ribosome start gate open."
              />
            </div>
          </div>

          <div className="table-scroll">
            <table className="compact-table">
              <thead>
                <tr>
                  <th>Target mRNA</th>
                  <th className="num">50°C Shelf Life</th>
                  <th className="num">50°C Exposed Loops</th>
                  <th className="num">
                    <span className="th-with-tip">
                      <span>5&apos; Start Gate (kcal/mol)</span>
                      <InfoTooltip
                        ariaLabel="About 5-prime start gate column"
                        align="right"
                        content="5'-AUG ensemble free energy (kcal/mol) vs. standard CAI-Optimal baselines: hEPO −6.5 vs −13.5, eGFP −6.8 vs −17.4, Spike −1.0 vs −13.3, Luciferase −2.5 vs −9.1."
                      />
                    </span>
                  </th>
                  <th className="num hide-mobile-col">Synthesis</th>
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
                      <td className="num mono tone-pine hide-mobile-col">Homopolymer ≤ 4 nt</td>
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
