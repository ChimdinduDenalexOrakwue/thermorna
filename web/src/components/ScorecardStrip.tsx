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
      {/* 1. Loose loops */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">Loose loops (37°C)</span>
          <InfoTooltip
            ariaLabel="About loose loops at 37 degrees"
            align="left"
            content="Average chance a base sits unpaired at 37°C (AUP). Fewer loose letters mean fewer weak spots where water can snap the RNA strand."
          />
        </div>
        <div className="scorecard-bottom">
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
      </div>

      {/* 2. Modeled 50°C stability */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">50°C stability</span>
          <InfoTooltip
            ariaLabel="About modeled 50 degree stability estimate"
            align="left"
            content={
              isCustom
                ? `Computer-modeled stability estimate at 50°C compared with typical loose mRNA. This is a physics estimate, not a lab shelf-life test. At 50°C, ${retained50Pct}% of bases stay paired (${aup50Pct.toFixed(1)}% loose).`
                : `Computer-modeled stability gain at 50°C compared with standard human-codon mRNA (CAI-Optimal). This is a physics estimate, not a lab shelf-life test. At 50°C, ${retained50Pct}% of bases stay paired (${aup50Pct.toFixed(1)}% loose).`
            }
          />
        </div>
        <div className="scorecard-bottom">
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
      </div>

      {/* 3. 5' start gate */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">5&apos; start gate</span>
          <InfoTooltip
            ariaLabel="About 5-prime start gate"
            align="right"
            content={
              baselineDg5pInit !== null
                ? `Folding energy of the first 42 bases around the AUG start signal (${dg5pInit.toFixed(1)} vs. ${baselineDg5pInit.toFixed(1)} kcal/mol in standard mRNA). Keeping this loose lets ribosomes latch on easily.`
                : `Folding energy of the first 42 bases around the AUG start signal (${dg5pInit.toFixed(1)} kcal/mol). Values warmer than −10.5 kcal/mol keep the start site open for ribosomes.`
            }
          />
        </div>
        <div className="scorecard-bottom">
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
      </div>

      {/* 4. Letter repeats */}
      <div className="scorecard-card">
        <div className="scorecard-label-row">
          <span className="scorecard-label">Letter repeats</span>
          <InfoTooltip
            ariaLabel="About letter repeats check"
            align="right"
            content={
              baselineMaxHomopolymer !== null
                ? `Longest streak of the same letter in a row (homopolymer). Staying at 4 or fewer avoids DNA printing mistakes. Standard mRNA had a ${baselineMaxHomopolymer}-letter streak.`
                : `Longest streak of the same letter in a row (homopolymer). Staying at 4 or fewer avoids DNA printing mistakes. Your sequence has a max streak of ${maxHomopolymer} letters.`
            }
          />
        </div>
        <div className="scorecard-bottom">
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
    </div>
  );
}
