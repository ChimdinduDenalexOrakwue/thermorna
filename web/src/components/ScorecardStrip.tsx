import { InfoTooltip } from './InfoTooltip.tsx';

export interface ScorecardMetrics {
  aup37Pct: number;
  baselineAup37Pct: number | null;
  aup50Pct: number;
  shelfLife50x: number;
  dg5pInit: number;
  baselineDg5pInit: number | null;
  maxHomopolymer: number;
  baselineMaxHomopolymer: number | null;
  isCustom: boolean;
}

export function ScorecardStrip({ metrics }: { metrics: ScorecardMetrics }) {
  const {
    aup37Pct,
    baselineAup37Pct,
    aup50Pct,
    shelfLife50x,
    dg5pInit,
    baselineDg5pInit,
    maxHomopolymer,
    baselineMaxHomopolymer,
    isCustom,
  } = metrics;

  const loopBarPct = Math.max(8, Math.min(100, (1 - aup37Pct / 60) * 100));
  const resilienceBarPct = Math.max(12, Math.min(100, ((shelfLife50x - 0.7) / 0.85) * 100));
  const startGateOpen = dg5pInit > -10.5;
  const gateBarPct = Math.max(12, Math.min(100, ((20 + dg5pInit) / 20) * 100));
  const hpPass = maxHomopolymer <= 4;

  const retained50Pct = (100 - aup50Pct).toFixed(1);

  return (
    <div className="scorecard-grid" aria-label="mRNA stability scorecard">
      {/* 1. Exposed loop risk */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">Exposed loop risk</span>
          <InfoTooltip
            ariaLabel="About exposed loop risk"
            align="left"
            content="Average unpaired probability at 37°C (AUP). Fewer loose single-stranded bases means fewer water-cleavage hotspots."
          />
        </div>
        <div className="scorecard-val-row">
          {baselineAup37Pct !== null ? (
            <span className="scorecard-val-flow mono">
              <span className="scorecard-from">{baselineAup37Pct.toFixed(1)}%</span>
              <span className="scorecard-arrow" aria-hidden="true">→</span>
              <span className={`scorecard-val ${aup37Pct <= 35 ? 'tone-pine' : 'tone-terracotta'}`}>
                {aup37Pct.toFixed(1)}%
              </span>
            </span>
          ) : (
            <span className={`scorecard-val mono ${aup37Pct <= 35 ? 'tone-pine' : 'tone-terracotta'}`}>
              {aup37Pct.toFixed(1)}%
            </span>
          )}
        </div>
        <div className="scorecard-track" aria-hidden="true">
          <div
            className={`scorecard-fill ${aup37Pct <= 35 ? 'fill-pine' : 'fill-terracotta'}`}
            style={{ width: `${loopBarPct}%` }}
          />
        </div>
      </div>

      {/* 2. Modeled 50°C stability */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">Modeled 50°C stability</span>
          <InfoTooltip
            ariaLabel="About modeled 50 degree stability estimate"
            align="left"
            content={
              isCustom
                ? `Modeled computational estimate of relative 50°C in-solution hydrolysis stability vs. typical unstructured mRNA (in silico estimate, not wet-lab storage validation); retains ${retained50Pct}% paired backbone at 50°C (${aup50Pct.toFixed(1)}% exposed).`
                : `Modeled computational estimate of relative 50°C in-solution stability vs. standard CAI-Optimal mRNA (in silico estimate, not wet-lab storage validation); retains ${retained50Pct}% paired backbone at 50°C (${aup50Pct.toFixed(1)}% exposed).`
            }
          />
        </div>
        <div className="scorecard-val-row">
          <span className={`scorecard-val mono ${shelfLife50x >= 1.1 ? 'tone-pine' : 'tone-ink'}`}>
            {shelfLife50x.toFixed(2)}×
          </span>
          <span className="scorecard-delta">modeled est.</span>
        </div>
        <div className="scorecard-track" aria-hidden="true">
          <div
            className={`scorecard-fill ${shelfLife50x >= 1.1 ? 'fill-pine' : 'fill-cobalt'}`}
            style={{ width: `${resilienceBarPct}%` }}
          />
        </div>
      </div>

      {/* 3. 5' start-gate opening */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">5&apos; start-gate opening</span>
          <InfoTooltip
            ariaLabel="About 5-prime start-gate opening"
            align="right"
            content={
              baselineDg5pInit !== null
                ? `5'-AUG initiation window folding energy (${dg5pInit.toFixed(1)} vs. ${baselineDg5pInit.toFixed(1)} kcal/mol in standard mRNA), keeping ribosome docking unobstructed.`
                : `5'-AUG first 42-nt initiation window ensemble folding energy (${dg5pInit.toFixed(1)} kcal/mol). Values warmer than −10 kcal/mol keep ribosome docking unobstructed.`
            }
          />
        </div>
        <div className="scorecard-val-row">
          <span className={`scorecard-val ${startGateOpen ? 'tone-cobalt' : 'tone-terracotta'}`}>
            {startGateOpen ? 'Open' : 'Tight'}
          </span>
          <span className="scorecard-delta mono">{dg5pInit.toFixed(1)} kcal/mol</span>
        </div>
        <div className="scorecard-track" aria-hidden="true">
          <div
            className={`scorecard-fill ${startGateOpen ? 'fill-cobalt' : 'fill-terracotta'}`}
            style={{ width: `${gateBarPct}%` }}
          />
        </div>
      </div>

      {/* 4. Homopolymer check */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">Homopolymer check</span>
          <InfoTooltip
            ariaLabel="About homopolymer check"
            align="right"
            content={
              baselineMaxHomopolymer !== null
                ? `Longest identical base repeat (Homopolymer ≤ 4 nt required for clean DNA/RNA synthesis; standard mRNA had a ${baselineMaxHomopolymer}-base repeat).`
                : `Longest identical base repeat in your sequence (Homopolymer ≤ 4 nt required for clean DNA/RNA synthesis; detected max run ${maxHomopolymer} nt).`
            }
          />
        </div>
        <div className="scorecard-val-row">
          <span className={`scorecard-val ${hpPass ? 'tone-pine' : 'tone-terracotta'}`}>
            {hpPass ? 'Pass' : 'Flag'}
          </span>
          <span className="scorecard-delta mono">max {maxHomopolymer} nt</span>
        </div>
        <div className="hp-blocks" aria-hidden="true">
          {[0, 1, 2, 3].map((idx) => (
            <span
              key={idx}
              className={`hp-block ${
                hpPass
                  ? idx < maxHomopolymer
                    ? 'hp-ok'
                    : 'hp-empty'
                  : 'hp-warn'
              }`}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
