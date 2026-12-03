import { useState } from 'react';
import {
  classifyDominantState,
  STATE_LABELS,
  suggestCodonSwap,
} from '../engine/thermorna.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

export interface UnfoldingSeries {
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
}

interface FullStrandUnfoldingMapProps {
  targetLabel: string;
  sequence: string;
  lengthNt: number;
  windowSeries: UnfoldingSeries;
  fullBinnedSeries: UnfoldingSeries | null;
  focusNt: number; // 1-indexed within 1..windowSeries.p37.length
  onSelectNt: (nt1: number) => void;
}

const SEVEN_STATES = [
  { key: 'pDeep', label: 'Deep stem', color: '#16735B' },
  { key: 'pClose', label: 'Stem edge', color: '#52A58C' },
  { key: 'pHp', label: 'Hairpin loop', color: '#C84B31' },
  { key: 'pInt', label: 'Internal loop', color: '#E07A5F' },
  { key: 'pBulge', label: 'Bulge', color: '#D99B52' },
  { key: 'pMl', label: 'Junction', color: '#9E6B43' },
  { key: 'pExt', label: "Open 5' tail", color: '#2457C5' },
] as const;

export function FullStrandUnfoldingMap({
  targetLabel,
  sequence,
  lengthNt,
  windowSeries,
  fullBinnedSeries,
  focusNt,
  onSelectNt,
}: FullStrandUnfoldingMapProps) {
  const [scope, setScope] = useState<'window' | 'full'>('window');
  const [binIdx, setBinIdx] = useState<number>(Math.min(57, windowSeries.p37.length - 1));

  const useFull = scope === 'full' && fullBinnedSeries !== null;
  const series = useFull ? fullBinnedSeries : windowSeries;
  const n = series.p37.length;
  const activeIdx = useFull
    ? Math.max(0, Math.min(n - 1, binIdx))
    : Math.max(0, Math.min(n - 1, focusNt - 1));

  const u24 = series.p24[activeIdx] ?? 0;
  const u37 = series.p37[activeIdx] ?? 0;
  const u50 = series.p50[activeIdx] ?? 0;
  const domKey = classifyDominantState({
    deep: series.pDeep[activeIdx] ?? 0,
    close: series.pClose[activeIdx] ?? 0,
    hp: series.pHp[activeIdx] ?? 0,
    int: series.pInt[activeIdx] ?? 0,
    bulge: series.pBulge[activeIdx] ?? 0,
    ml: series.pMl[activeIdx] ?? 0,
    ext: series.pExt[activeIdx] ?? 0,
  });
  const domLabel = STATE_LABELS[domKey];

  const ntPos0 = useFull ? Math.floor((activeIdx / n) * lengthNt) : activeIdx;
  const ntPosEnd = useFull ? Math.min(lengthNt, Math.floor(((activeIdx + 1) / n) * lengthNt)) : activeIdx + 1;
  const baseChar = sequence[ntPos0] ?? 'N';
  const swapSuggestion = suggestCodonSwap(sequence, ntPos0);

  const ticks = useFull
    ? [1, Math.round(lengthNt * 0.25), Math.round(lengthNt * 0.5), Math.round(lengthNt * 0.75), lengthNt]
    : [1, 30, 60, 90, n].filter((v, idx, arr) => v <= n && arr.indexOf(v) === idx);

  const renderChartSvg = (isMobile: boolean) => {
    const W = isMobile ? 350 : 1200;
    const H = isMobile ? 214 : 268;
    const padL = isMobile ? 36 : 50;
    const padR = isMobile ? 8 : 20;
    const plotW = W - padL - padR;
    const cellW = plotW / Math.max(1, n);
    const xOf = (i: number) => padL + (i + 0.5) * cellW;

    const topY0 = isMobile ? 12 : 16;
    const topY1 = isMobile ? 96 : 126;
    const topH = topY1 - topY0;
    const yCurve = (v: number) => topY1 - Math.max(0, Math.min(1, v)) * topH;

    const poly24 = series.p24.map((v, i) => `${xOf(i).toFixed(1)},${yCurve(v).toFixed(1)}`).join(' ');
    const poly37 = series.p37.map((v, i) => `${xOf(i).toFixed(1)},${yCurve(v).toFixed(1)}`).join(' ');
    const poly50 = series.p50.map((v, i) => `${xOf(i).toFixed(1)},${yCurve(v).toFixed(1)}`).join(' ');

    const deltaPolygon = [
      ...series.p50.map((v, i) => `${xOf(i).toFixed(1)},${yCurve(v).toFixed(1)}`),
      ...series.p24
        .map((v, i) => `${xOf(i).toFixed(1)},${yCurve(v).toFixed(1)}`)
        .reverse(),
    ].join(' ');

    const botY0 = isMobile ? 114 : 148;
    const botY1 = isMobile ? 186 : 238;
    const botH = botY1 - botY0;

    const tickX = (ntVal: number) =>
      useFull
        ? padL + ((ntVal - 1) / Math.max(1, lengthNt - 1)) * plotW
        : xOf(Math.min(n - 1, Math.max(0, ntVal - 1)));

    const activeX = xOf(activeIdx);
    const labelSize = isMobile ? '8.5' : '9.5';

    return (
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: 'block' }}
        role="img"
        aria-label={`Unfolding curves at 24, 37, and 50 degrees Celsius above 7-state shape bars for ${targetLabel}`}
      >
        <rect x={padL} y={topY0} width={plotW} height={topH} fill="#FAF9F6" stroke="#DFDDD5" />
        {[0.25, 0.5, 0.75].map((f) => (
          <line
            key={f}
            x1={padL}
            y1={yCurve(f)}
            x2={W - padR}
            y2={yCurve(f)}
            stroke="#EAE8DF"
            strokeWidth="1"
          />
        ))}
        <text x={padL - 5} y={topY0 + 6} textAnchor="end" fill="#646E7D" fontSize={labelSize} fontFamily="IBM Plex Mono, monospace">
          100%
        </text>
        <text x={padL - 5} y={yCurve(0.5) + 3} textAnchor="end" fill="#646E7D" fontSize={labelSize} fontFamily="IBM Plex Mono, monospace">
          50%
        </text>
        <text x={padL - 5} y={topY1} textAnchor="end" fill="#646E7D" fontSize={labelSize} fontFamily="IBM Plex Mono, monospace">
          0%
        </text>

        <polygon points={deltaPolygon} fill="#C84B31" fillOpacity="0.13" />
        <polyline points={poly24} fill="none" stroke="#2457C5" strokeWidth={isMobile ? '1.2' : '1.6'} />
        <polyline points={poly37} fill="none" stroke="#14181F" strokeWidth={isMobile ? '1.3' : '1.75'} />
        <polyline points={poly50} fill="none" stroke="#C84B31" strokeWidth={isMobile ? '1.4' : '1.8'} />

        <rect x={padL} y={botY0} width={plotW} height={botH} fill="#FFFFFF" stroke="#DFDDD5" />
        <text x={padL - 5} y={botY0 + 8} textAnchor="end" fill="#646E7D" fontSize={labelSize} fontFamily="IBM Plex Mono, monospace">
          {isMobile ? 'shape' : '7-state'}
        </text>

        {Array.from({ length: n }, (_, i) => {
          const x = padL + i * cellW + (isMobile ? 0.15 : 0.5);
          const bw = Math.max(1.2, cellW - (isMobile ? 0.3 : 1));
          let accY = botY1;
          const vals = [
            series.pDeep[i] ?? 0,
            series.pClose[i] ?? 0,
            series.pHp[i] ?? 0,
            series.pInt[i] ?? 0,
            series.pBulge[i] ?? 0,
            series.pMl[i] ?? 0,
            series.pExt[i] ?? 0,
          ];
          const total = vals.reduce((a, b) => a + b, 0) || 1;
          return (
            <g key={i}>
              {SEVEN_STATES.map((st, si) => {
                const segH = (vals[si] / total) * botH;
                if (segH < 0.2) return null;
                accY -= segH;
                return (
                  <rect
                    key={st.key}
                    x={x}
                    y={accY}
                    width={bw}
                    height={segH + 0.3}
                    fill={st.color}
                    fillOpacity={i === activeIdx ? 1 : 0.88}
                  />
                );
              })}
              <rect
                x={padL + i * cellW}
                y={topY0}
                width={cellW}
                height={botY1 - topY0}
                fill="transparent"
                style={{ cursor: 'pointer' }}
                onClick={() => {
                  if (useFull) setBinIdx(i);
                  else onSelectNt(i + 1);
                }}
              />
            </g>
          );
        })}

        <rect
          x={padL + activeIdx * cellW}
          y={topY0}
          width={Math.max(3, cellW)}
          height={botY1 - topY0}
          fill="none"
          stroke="#14181F"
          strokeWidth="1.4"
          pointerEvents="none"
        />
        <circle cx={activeX} cy={yCurve(u24)} r={isMobile ? '2.5' : '3.2'} fill="#2457C5" stroke="#FFFFFF" strokeWidth="1" pointerEvents="none" />
        <circle cx={activeX} cy={yCurve(u37)} r={isMobile ? '2.5' : '3.2'} fill="#14181F" stroke="#FFFFFF" strokeWidth="1" pointerEvents="none" />
        <circle cx={activeX} cy={yCurve(u50)} r={isMobile ? '2.8' : '3.5'} fill="#C84B31" stroke="#FFFFFF" strokeWidth="1" pointerEvents="none" />

        {ticks.map((t) => {
          const tx = tickX(t);
          return (
            <g key={t}>
              <line x1={tx} y1={botY1} x2={tx} y2={botY1 + 4} stroke="#8B94A3" strokeWidth="1" />
              <text
                x={tx}
                y={botY1 + 16}
                textAnchor={t === 1 ? 'start' : t === ticks[ticks.length - 1] ? 'end' : 'middle'}
                fill="#646E7D"
                fontSize={labelSize}
                fontFamily="IBM Plex Mono, monospace"
              >
                {t.toLocaleString()}
              </text>
            </g>
          );
        })}
      </svg>
    );
  };

  return (
    <div id="unfolding-scan" className="plate unfolding-plate">
      <div className="plate-header">
        <div className="plate-heading-stack">
          <div className="plate-title-with-tip">
            <h3 className="plate-title">Base-by-base heat map — {targetLabel}</h3>
            <InfoTooltip
              ariaLabel="About base-by-base heat map"
              align="left"
              content="Exact Turner-2004 folding at 24°C (room temp), 37°C (body temp), and 50°C (heat stress). The bottom track splits every base into its 7 exact loop or stem probabilities summing to 100%."
            />
          </div>
          <p className="plate-subtitle">
            Top lines track how loose each base gets as temperature rises. Bottom bars show its fold shape. Click any spot to inspect it.
          </p>
        </div>

        <div className="unfolding-header-right">
          <div className="plate-legend">
            <span className="legend-item">
              <span className="legend-line" style={{ background: '#2457C5' }} />
              <span className="mono">24°C</span>
            </span>
            <span className="legend-item">
              <span className="legend-line" style={{ background: '#14181F' }} />
              <span className="mono">37°C</span>
            </span>
            <span className="legend-item">
              <span className="legend-line" style={{ background: '#C84B31' }} />
              <span className="mono">50°C</span>
            </span>
          </div>

          {fullBinnedSeries && (
            <div className="scope-switch" role="tablist" aria-label="Strand scan range">
              <button
                type="button"
                role="tab"
                aria-selected={!useFull}
                className={`scope-tab${!useFull ? ' active' : ''}`}
                onClick={() => setScope('window')}
              >
                1–120 nt
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={useFull}
                className={`scope-tab${useFull ? ' active' : ''}`}
                onClick={() => setScope('full')}
              >
                All {lengthNt.toLocaleString()} nt
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="unfolding-svg-wrap desktop-only-block">{renderChartSvg(false)}</div>
      <div className="unfolding-svg-wrap mobile-only-block">{renderChartSvg(true)}</div>

      <div className="seven-state-legend" aria-label="7-state loop colors">
        {SEVEN_STATES.map((st) => (
          <span key={st.key} className="legend-item">
            <span className="legend-sq" style={{ background: st.color }} />
            <span>{st.label}</span>
          </span>
        ))}
      </div>

      <div className="inspector-bar" aria-live="polite">
        <div className="inspector-id mono">
          {useFull ? (
            <>
              nt {ntPos0 + 1}–{ntPosEnd} · {domLabel}
            </>
          ) : (
            <>
              nt {activeIdx + 1} · {baseChar} · {domLabel}
            </>
          )}
        </div>

        <div className="inspector-temps mono">
          <span className="temp-24">24°C {Math.round(u24 * 100)}%</span>
          <span className="temp-arrow">→</span>
          <span className="temp-37">37°C {Math.round(u37 * 100)}%</span>
          <span className="temp-arrow">→</span>
          <span className="temp-50">50°C {Math.round(u50 * 100)}%</span>
        </div>

        <div className="inspector-action">
          <span>{swapSuggestion.shortAction}</span>
          <InfoTooltip
            ariaLabel="About codon swap hint"
            align="right"
            content={swapSuggestion.tooltipDetail}
          />
        </div>
      </div>
    </div>
  );
}
