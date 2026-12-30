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

const DISPLAY_LABELS: Record<string, string> = {
  'DegScore 2.1': 'DegScore',
  'OpenVaccine #1 (Nullrecurrent)': 'OpenVaccine #1',
  'OpenVaccine #2 (Kazuki2)': 'OpenVaccine #2',
};

export function BenchmarksSection({ activeTargetId, onSelectTarget }: BenchmarksSectionProps) {
  const maxOod = 0.46;
  const maxPersist = 1.0;

  return (
    <section id="benchmarks" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Benchmarks</h2>
            <InfoTooltip
              ariaLabel="About benchmark datasets"
              align="left"
              content="Checks error on 238 unseen lab RNAs and breakdown match across 193 full-length mRNAs without retraining. Also compares modeled codon designs across four safe test proteins."
            />
          </div>

          <div className="parity-badge-row">
            <span className="parity-badge mono">
              Matches ViennaRNA physics
            </span>
            <InfoTooltip
              ariaLabel="About pure Rust folding accuracy"
              align="right"
              content="The built-in Rust folding engine follows the standard Turner-2004 RNA folding rules across room temperature (24°C), body temperature (37°C), and heat stress (50°C), matching ViennaRNA."
            />
          </div>
        </div>

        {/* Simultaneous Side-by-Side Wet-Lab Benchmark Charts */}
        <div className="bench-grid">
          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Error on unseen RNAs</span>
                <InfoTooltip
                  ariaLabel="About unseen RNA prediction error"
                  align="left"
                  content="Compares average per-base prediction error on lab RNAs that do not closely match the training sequences. Lower bars mean closer agreement with real lab measurements."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">Lower is better</span>
            </div>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>Error ↓ (n = 238)</span>
            </div>

            <div className="bench-bar-list">
              {BENCHMARKS.ood107.map((row) => {
                const pct = Math.min(100, (row.mcrmse / maxOod) * 100);
                return (
                  <div key={row.label} className="bench-bar-row">
                    <span className={`bench-bar-name${row.highlight ? ' bold' : ''}`}>
                      {DISPLAY_LABELS[row.label] ?? row.label}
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
                    <span className={`bench-bar-val mono${row.highlight ? ' tone-pine' : ''}`}>
                      {row.mcrmse.toFixed(4)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Full-length mRNA match</span>
                <InfoTooltip
                  ariaLabel="About full-length mRNA lab correlation"
                  align="right"
                  content="Compares how closely predicted stability tracks lab breakdown speeds across full-length mRNA strands without retraining. Higher bars mean stronger agreement."
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">Higher is better</span>
            </div>

            <div className="bench-axis-row mono">
              <span>Model</span>
              <span>Match ↑ (n = 193)</span>
            </div>

            <div className="bench-bar-list">
              {BENCHMARKS.persistSeq.map((row) => {
                const pct = Math.max(0, Math.min(100, (row.pearsonR / maxPersist) * 100));
                return (
                  <div key={row.label} className="bench-bar-row">
                    <span className={`bench-bar-name${row.highlight ? ' bold' : ''}`}>
                      {DISPLAY_LABELS[row.label] ?? row.label}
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
                    <span className={`bench-bar-val mono${row.highlight ? ' tone-pine' : ''}`}>
                      {row.pearsonR.toFixed(4)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Full-Width Modeled Codon Designs Table */}
        <div className="plate therapeutic-table-card">
          <div className="bench-card-header">
            <div className="bench-card-title">
              <span>Modeled codon designs</span>
              <InfoTooltip
                ariaLabel="About modeled codon design estimates"
                align="left"
                content="Computer physics estimates across benign test proteins (with a fifth protein, Factor IX, in Methods). Checked with an independent folding tool (ViennaRNA + DegScore), modeled gains are a modest 1.01× to 1.10×. Click any row to open it above."
              />
            </div>
            <span className="bench-headline-tag tone-pine mono">Modeled estimate</span>
          </div>

          <div className="table-scroll">
            <table className="compact-table">
              <thead>
                <tr>
                  <th>Protein</th>
                  <th className="num">50°C gain</th>
                  <th className="num">50°C loops</th>
                  <th className="num">
                    <span className="th-with-tip">
                      <span>Start site</span>
                      <InfoTooltip
                        ariaLabel="About start site folding energy"
                        align="right"
                        content="Folding energy (in kcal/mol) of the first 42 letters around the start signal. Less negative numbers mean a looser entrance that cells can read more easily."
                      />
                    </span>
                  </th>
                  <th className="num hide-mobile-col">Repeats</th>
                </tr>
              </thead>
              <tbody>
                {THERAPEUTIC_PRESETS.map((preset) => {
                  const topDesign = preset.designs.find((d) => d.label === preset.flagshipLabel)!;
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
                        {topDesign.relHalfLife50.toFixed(2)}×
                      </td>
                      <td className="num mono">
                        <span className="muted-num">{(cai.aup50 * 100).toFixed(1)}%</span>
                        <span className="table-arrow">→</span>
                        <span className="tone-ink bold-num">{(topDesign.aup50 * 100).toFixed(1)}%</span>
                      </td>
                      <td className="num mono tone-cobalt">
                        {topDesign.dg5pInit.toFixed(1)}
                      </td>
                      <td className="num mono tone-pine hide-mobile-col">≤ 4</td>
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
