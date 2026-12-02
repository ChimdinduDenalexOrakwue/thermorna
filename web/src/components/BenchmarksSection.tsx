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
          <div className="heading-with-tip">
            <h2 className="section-title">Verified against wet-lab assays</h2>
            <InfoTooltip
              ariaLabel="About experimental verification"
              align="left"
              content="Predictive models evaluated on strictly held-out sequence clusters (OpenVaccine-107: 238 test RNAs across 89 clusters) and wet-lab RT-PCR amplicon degradation rates on 193 full-length PERSIST-seq mRNAs with zero data overlap. Modeled codon design estimates are separated below."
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

        {/* Side-by-side Wet-Lab Assay Benchmark Cards */}
        <div className="bench-grid">
          {/* Left Card: OOD MCRMSE */}
          <div className="plate">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Degradation error on unseen RNAs</span>
                <InfoTooltip
                  ariaLabel="About held-out degradation error benchmark"
                  align="left"
                  content="Mean columnwise RMSE (MCRMSE; lower is better) across 238 held-out OpenVaccine-107 test RNAs spanning 89 sequence clusters (5 assays, 5,000 bootstraps, no shared 18-base substrings). ThermoRNA Hybrid combines multi-temperature physics with neural attention; Physics uses gradient-boosted trees on loop physics; Linear uses Ridge regression. Cuts error 44% vs. ViennaRNA and 29% vs. sequence-only AI; on longer 130-nt held-out RNAs (n = 1,172): 0.3677 vs. 0.4951."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">−44% vs. ViennaRNA</span>
            </div>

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
          <div className="plate">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Amplicon degradation rate transfer (PERSIST-seq)</span>
                <InfoTooltip
                  ariaLabel="About PERSIST-seq wet-lab benchmark"
                  align="right"
                  content="Whole-amplicon Pearson correlation (r; higher is better, zero-origin 0–1 bar scale) against wet-lab RT-PCR in-solution amplicon degradation rates (k_deg, hr⁻¹) across 193 full-length mRNAs (504–1,588 nt, Leppek et al. 2022). Trained strictly on short 107-nt OpenVaccine sequences with zero fine-tuning; 95% bootstrap CIs overlap across top models."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">r = 0.7739 zero-shot</span>
            </div>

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

        {/* Distinct Subsection: Modeled In Silico Codon Design Outputs (Separate from Wet-Lab Benchmarks) */}
        <div className="modeled-section-header">
          <div className="heading-with-tip">
            <h3 className="section-subtitle">Modeled in silico codon design outputs</h3>
            <InfoTooltip
              ariaLabel="About modeled in silico codon design outputs"
              align="left"
              content="Computational Turner-2004 and mechanistic hydrolysis estimates across four non-pathogen therapeutic and reference proteins. All candidates preserve 100% amino-acid identity, enforce Homopolymer ≤ 4 nt, and keep the 5'-AUG initiation window accessible; prospective wet-lab validation is required."
            />
          </div>
          <span className="parity-badge mono">Computational estimates · not wet-lab tested</span>
        </div>

        <div className="plate therapeutic-table-card">
          <div className="bench-card-header" style={{ marginBottom: 14 }}>
            <div className="bench-card-title">
              <span>Modeled 50°C stability estimates (4 non-pathogen proteins)</span>
              <InfoTooltip
                ariaLabel="About modeled stability estimates table"
                align="left"
                content="Relative 50°C in-solution hydrolysis stability predicted by the mechanistic Turner-2004 model vs. standard CAI-Optimal baselines. All designs are computationally modeled in silico candidates (not experimental storage measurements)."
              />
            </div>
          </div>

          <div className="table-scroll">
            <table className="compact-table">
              <thead>
                <tr>
                  <th>Target mRNA</th>
                  <th className="num">Modeled 50°C Stability</th>
                  <th className="num">50°C Exposed Loops</th>
                  <th className="num">
                    <span className="th-with-tip">
                      <span>5&apos; Start Gate (kcal/mol)</span>
                      <InfoTooltip
                        ariaLabel="About 5-prime start gate column"
                        align="right"
                        content="5'-AUG 42-nt ensemble free energy (kcal/mol) for modeled Pareto designs vs. standard CAI-Optimal baselines across hEPO, eGFP, Firefly Luciferase, and Human CFTR."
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
