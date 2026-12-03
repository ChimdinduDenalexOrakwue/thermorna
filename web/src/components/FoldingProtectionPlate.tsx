import { useMemo, useState } from 'react';
import { parseStructuralDomains, type StructuralDomain } from '../engine/thermorna.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

interface FoldingProtectionPlateProps {
  targetLabel: string;
  sequence: string;
  mfeStructure: string;
  p37: number[];
  p50: number[];
  caiP37: number[] | null;
  aup37Pct: number;
  baselineAup37Pct: number | null;
  selectedNt: number; // 1-indexed
  onSelectNt: (nt1: number) => void;
}

function smoothSeries(arr: number[], halfWin = 2): number[] {
  const n = arr.length;
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    let c = 0;
    for (let k = Math.max(0, i - halfWin); k <= Math.min(n - 1, i + halfWin); k++) {
      s += arr[k];
      c++;
    }
    out[i] = s / c;
  }
  return out;
}

/**
 * Render an architectural 2D RNA stem with base-pair rungs, optional terracotta internal bulges,
 * and apical loop cap centered at `cx` rising from `baseY` up to `topY`.
 */
function renderHairpinStem(
  cx: number,
  stemW: number,
  baseY: number,
  topY: number,
  domain: StructuralDomain,
  keyPrefix: string,
  showIntactBadge: boolean,
) {
  const halfW = stemW / 2;
  const loopY = topY + 10;
  const rungs: number[] = [];
  for (let y = baseY - 7; y >= loopY + 4; y -= 7.2) {
    rungs.push(y);
  }
  const exposedCap = domain.hotspotProb37 >= 0.45;
  // Pick up to 2 most prominent internal bulges along this stem
  const prominentBulges = domain.bulges.slice(0, 2);

  return (
    <g key={keyPrefix}>
      {/* Double-stranded stem-loop hairpin backbone */}
      <path
        d={`M${(cx - halfW).toFixed(1)} ${baseY.toFixed(1)} L${(cx - halfW).toFixed(1)} ${loopY.toFixed(1)} C${(cx - halfW).toFixed(1)} ${(topY - 2).toFixed(1)}, ${(cx + halfW).toFixed(1)} ${(topY - 2).toFixed(1)}, ${(cx + halfW).toFixed(1)} ${loopY.toFixed(1)} L${(cx + halfW).toFixed(1)} ${baseY.toFixed(1)}`}
        stroke="#14181F"
        strokeWidth="1.75"
        fill="none"
        strokeLinecap="square"
      />

      {/* Base-pair G–C / A–U rungs */}
      {rungs.map((ry, ri) => (
        <line
          key={`${keyPrefix}-r-${ri}`}
          x1={cx - halfW + 1.5}
          y1={ry}
          x2={cx + halfW - 1.5}
          y2={ry}
          stroke={ri % 4 === 2 ? '#14181F' : '#16735B'}
          strokeWidth={ri % 4 === 2 ? '1.35' : '1.75'}
        />
      ))}

      {/* Internal bulge / asymmetric loop swellings drawn in terracotta */}
      {prominentBulges.map((b, bi) => {
        const by = baseY - 12 - b.fracAlongStem * Math.max(16, baseY - loopY - 18);
        const swell = Math.min(13, 6 + b.size * 1.1);
        const leftSide = b.side === 'left' || b.side === 'both';
        const rightSide = b.side === 'right' || b.side === 'both';
        return (
          <g key={`${keyPrefix}-b-${bi}`}>
            {leftSide && (
              <>
                <path
                  d={`M${(cx - halfW).toFixed(1)} ${(by + 7).toFixed(1)} C${(cx - halfW - swell).toFixed(1)} ${(by + 5).toFixed(1)}, ${(cx - halfW - swell).toFixed(1)} ${(by - 5).toFixed(1)}, ${(cx - halfW).toFixed(1)} ${(by - 7).toFixed(1)}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="1.5"
                />
                <circle cx={cx - halfW - swell * 0.72} cy={by} r="2.3" fill="#C84B31" />
              </>
            )}
            {rightSide && (
              <>
                <path
                  d={`M${(cx + halfW).toFixed(1)} ${(by + 7).toFixed(1)} C${(cx + halfW + swell).toFixed(1)} ${(by + 5).toFixed(1)}, ${(cx + halfW + swell).toFixed(1)} ${(by - 5).toFixed(1)}, ${(cx + halfW).toFixed(1)} ${(by - 7).toFixed(1)}`}
                  fill="#FAF0ED"
                  stroke="#C84B31"
                  strokeWidth="1.5"
                />
                <circle cx={cx + halfW + swell * 0.72} cy={by} r="2.3" fill="#C84B31" />
              </>
            )}
          </g>
        );
      })}

      {/* Apical loop cap */}
      <circle
        cx={cx}
        cy={topY + 1.5}
        r={exposedCap ? 3.2 : 2.3}
        fill={exposedCap ? '#C84B31' : '#16735B'}
      />

      {/* Reinforced 50°C intact badge + deflected droplet */}
      {showIntactBadge && (
        <g>
          <rect
            x={Math.min(1096, cx + halfW + 10)}
            y={Math.max(36, topY + 2)}
            width="74"
            height="18"
            rx="2"
            fill="#EBF6F2"
            stroke="#16735B"
            strokeWidth="0.95"
          />
          <text
            x={Math.min(1096, cx + halfW + 10) + 37}
            y={Math.max(36, topY + 2) + 12.2}
            textAnchor="middle"
            fill="#16735B"
            fontSize="9"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            50°C intact
          </text>
        </g>
      )}
    </g>
  );
}

/**
 * Render a top-level structural RNA domain (hairpin with bulges OR multi-branch clover)
 * with subtle basal pairing brackets spanning [domain.start .. domain.end] so the 2D motifs
 * align visually 1-to-1 over their exact nucleotide span.
 */
function renderDomainArchitecture(
  domain: StructuralDomain,
  xOf: (idx0: number) => number,
  backboneY: number,
  isIntactHost: boolean,
  keyIdx: number,
) {
  const xL = xOf(domain.start);
  const xR = xOf(domain.end);
  const spanPx = Math.max(18, xR - xL);
  const cx = (xL + xR) / 2;

  // Multi-branch clover (2-way or 3-way) — render basal closing stem + fanning child stem-loop arms
  if (domain.children.length >= 2) {
    const basalH = Math.min(30, 14 + domain.stemPairs * 1.6);
    const juncY = backboneY - basalH;
    const baseW = Math.min(26, Math.max(16, spanPx * 0.08));
    const baseRungs: number[] = [];
    for (let y = backboneY - 6; y >= juncY + 4; y -= 6.8) baseRungs.push(y);

    // Pick tallest shielded child arm inside this clover for 50°C intact badge
    let bestChild = 0;
    let bestChildPairs = -1;
    domain.children.forEach((ch, idx) => {
      if (ch.pairCount > bestChildPairs) {
        bestChildPairs = ch.pairCount;
        bestChild = idx;
      }
    });

    return (
      <g key={`dom-${keyIdx}`}>
        {/* Subtle basal closing-helix pairing arch connecting domain feet to central junction */}
        <path
          d={`M${xL.toFixed(1)} ${backboneY} Q${xL.toFixed(1)} ${(juncY + 6).toFixed(1)} ${(cx - baseW / 2).toFixed(1)} ${juncY.toFixed(1)}`}
          stroke="#16735B"
          strokeOpacity="0.28"
          strokeWidth="1.25"
          strokeDasharray="3 2.5"
          fill="none"
        />
        <path
          d={`M${xR.toFixed(1)} ${backboneY} Q${xR.toFixed(1)} ${(juncY + 6).toFixed(1)} ${(cx + baseW / 2).toFixed(1)} ${juncY.toFixed(1)}`}
          stroke="#16735B"
          strokeOpacity="0.28"
          strokeWidth="1.25"
          strokeDasharray="3 2.5"
          fill="none"
        />

        {/* Basal closing helix */}
        <path
          d={`M${(cx - baseW / 2).toFixed(1)} ${backboneY} L${(cx - baseW / 2).toFixed(1)} ${juncY.toFixed(1)} M${(cx + baseW / 2).toFixed(1)} ${backboneY} L${(cx + baseW / 2).toFixed(1)} ${juncY.toFixed(1)}`}
          stroke="#14181F"
          strokeWidth="1.75"
          fill="none"
        />
        {baseRungs.map((ry, i) => (
          <line
            key={`br-${keyIdx}-${i}`}
            x1={cx - baseW / 2 + 1.5}
            y1={ry}
            x2={cx + baseW / 2 - 1.5}
            y2={ry}
            stroke="#16735B"
            strokeWidth="1.6"
          />
        ))}

        {/* Child stem-loop arms anchored directly above their exact nucleotide centers */}
        {domain.children.map((ch, ci) => {
          const chCx = (xOf(ch.start) + xOf(ch.end)) / 2;
          const chSpan = Math.max(16, xOf(ch.end) - xOf(ch.start));
          const armW = Math.min(24, Math.max(13, chSpan * 0.24));
          const armH = Math.min(juncY - 36, Math.max(28, 22 + ch.pairCount * 4.2));
          const armTopY = juncY - armH;

          return (
            <g key={`ch-${keyIdx}-${ci}`}>
              {/* Multiloop junction bridge from basal stem to child arm */}
              <path
                d={`M${cx.toFixed(1)} ${juncY.toFixed(1)} Q${((cx + chCx) / 2).toFixed(1)} ${(juncY + 7).toFixed(1)} ${(chCx - armW / 2).toFixed(1)} ${juncY.toFixed(1)}`}
                stroke="#646E7D"
                strokeWidth="1.35"
                fill="none"
              />
              <path
                d={`M${(chCx + armW / 2).toFixed(1)} ${juncY.toFixed(1)} Q${((cx + chCx) / 2).toFixed(1)} ${(juncY + 3).toFixed(1)} ${cx.toFixed(1)} ${juncY.toFixed(1)}`}
                stroke="#646E7D"
                strokeWidth="1.1"
                strokeOpacity="0.55"
                fill="none"
              />
              {/* Subtle vertical guide tether down to child feet on backbone */}
              <line
                x1={chCx}
                y1={juncY}
                x2={chCx}
                y2={backboneY}
                stroke="#16735B"
                strokeOpacity="0.16"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              {renderHairpinStem(
                chCx,
                armW,
                juncY,
                armTopY,
                ch,
                `arm-${keyIdx}-${ci}`,
                isIntactHost && ci === bestChild,
              )}
            </g>
          );
        })}

        {/* Multiloop junction hub ring */}
        <circle cx={cx} cy={juncY} r="3.4" fill="#FFFFFF" stroke="#9E6B43" strokeWidth="1.5" />
      </g>
    );
  }

  // Single-stem hairpin domain (often with prominent internal bulges — e.g. hEPO nt 4..59)
  const stemW = Math.min(26, Math.max(14, spanPx * 0.14));
  const stemH = Math.min(82, Math.max(36, 26 + domain.pairCount * 3.1));
  const topY = backboneY - stemH;

  return (
    <g key={`dom-${keyIdx}`}>
      {/* Subtle pairing arch showing full span [start .. end] feeding the stem */}
      {spanPx > stemW + 24 && (
        <>
          <path
            d={`M${xL.toFixed(1)} ${backboneY} Q${((xL + cx) / 2).toFixed(1)} ${(backboneY - 14).toFixed(1)} ${(cx - stemW / 2).toFixed(1)} ${backboneY}`}
            stroke="#16735B"
            strokeOpacity="0.32"
            strokeWidth="1.25"
            strokeDasharray="3 2.5"
            fill="none"
          />
          <path
            d={`M${(cx + stemW / 2).toFixed(1)} ${backboneY} Q${((xR + cx) / 2).toFixed(1)} ${(backboneY - 14).toFixed(1)} ${xR.toFixed(1)} ${backboneY}`}
            stroke="#16735B"
            strokeOpacity="0.32"
            strokeWidth="1.25"
            strokeDasharray="3 2.5"
            fill="none"
          />
        </>
      )}
      {renderHairpinStem(cx, stemW, backboneY, topY, domain, `hp-${keyIdx}`, isIntactHost)}
    </g>
  );
}

export function FoldingProtectionPlate({
  targetLabel,
  sequence,
  mfeStructure,
  p37,
  p50,
  caiP37,
  aup37Pct,
  baselineAup37Pct,
  selectedNt,
  onSelectNt,
}: FoldingProtectionPlateProps) {
  const [hoverNt, setHoverNt] = useState<number | null>(null);
  const n = p37.length;
  const activeNt = hoverNt ?? selectedNt;
  const activeIdx = Math.max(0, Math.min(n - 1, activeNt - 1));

  const parsed = useMemo(
    () => parseStructuralDomains(mfeStructure, p37, p50),
    [mfeStructure, p37, p50],
  );

  const caiSmooth = useMemo(() => (caiP37 ? smoothSeries(caiP37, 2) : null), [caiP37]);

  // Desktop viewBox 1200 x 248 (DESIGN_SPEC.md §4.3)
  const W = 1200;
  const H = 248;
  const padL = 36;
  const padR = 24;
  const plotW = W - padL - padR;
  const cellW = plotW / Math.max(1, n);
  const xOf = (idx0: number) => padL + (idx0 + 0.5) * cellW;

  const backboneY = 128;
  const barTop = 146;
  const barBot = 224;
  const barH = barBot - barTop;

  // Open 5' AUG zone width (at least first 9 bases so the cobalt 5' AUG start gate is always clear)
  const openGateEnd = Math.max(9, Math.min(28, parsed.open5pEnd));
  const openGateX2 = padL + openGateEnd * cellW;

  // Pick the strongest rightmost shielded domain for the 50°C intact badge
  let intactIdx = parsed.domains.length - 1;
  let maxPairs = -1;
  parsed.domains.forEach((d, idx) => {
    if (d.pairCount >= maxPairs && d.meanUnpaired50 < 0.48) {
      maxPairs = d.pairCount;
      intactIdx = idx;
    }
  });

  const caiPoints = useMemo(() => {
    if (!caiSmooth) return '';
    return caiSmooth
      .map(
        (v, i) =>
          `${xOf(i).toFixed(1)},${(barBot - Math.max(0, Math.min(1, v)) * barH).toFixed(1)}`,
      )
      .join(' ');
  }, [caiSmooth, n]);

  const activeX = xOf(activeIdx);
  const activeBase = sequence[activeIdx] ?? 'N';
  const activeProb37 = p37[activeIdx] ?? 0;
  const isExposedActive = activeProb37 >= 0.35;

  const tooltipCopy =
    baselineAup37Pct !== null
      ? `First ${n} letters folded with exact Turner-2004 math at 37°C and 50°C. Bars show each letter's chance of staying unpaired compared with standard CAI-Optimal mRNA (${baselineAup37Pct.toFixed(1)}% down to ${aup37Pct.toFixed(1)}%).`
      : `First ${n} letters folded live in your browser using Turner-2004 math across 24°C, 37°C, and 50°C (average loose-loop rate ${aup37Pct.toFixed(1)}%).`;

  const ticks = [1, 30, 60, 90, n].filter((v, idx, arr) => v <= n && arr.indexOf(v) === idx);

  // Mobile viewBox 320 x 114
  const mW = 320;
  const mH = 114;
  const mPadL = 8;
  const mPadR = 8;
  const mPlotW = mW - mPadL - mPadR;
  const mCellW = mPlotW / Math.max(1, n);
  const mxOf = (idx0: number) => mPadL + (idx0 + 0.5) * mCellW;
  const mBackboneY = 56;
  const mBarTop = 64;
  const mBarBot = 104;
  const mBarH = mBarBot - mBarTop;
  const mCaiPoints = caiSmooth
    ? caiSmooth
        .map(
          (v, i) =>
            `${mxOf(i).toFixed(1)},${(mBarBot - Math.max(0, Math.min(1, v)) * mBarH).toFixed(1)}`,
        )
        .join(' ')
    : '';

  // Flatten child arms for mobile stem silhouette so clover arms show cleanly on 390px too
  const mobileStems = useMemo(() => {
    const out: StructuralDomain[] = [];
    for (const d of parsed.domains) {
      if (d.children.length >= 2) {
        out.push(...d.children);
      } else {
        out.push(d);
      }
    }
    return out;
  }, [parsed.domains]);

  return (
    <div className="plate folding-plate">
      <div className="plate-header">
        <div className="plate-heading-stack">
          <div className="plate-title-with-tip">
            <h3 className="plate-title">Folding &amp; loop map — {targetLabel}</h3>
            <InfoTooltip
              ariaLabel="About folding and loop map"
              align="left"
              content={tooltipCopy}
            />
          </div>
          <p className="plate-subtitle">
            Green stems lock letters in pairs. Red bars flag loose loops that break faster; hover or tap a bar to inspect it.
          </p>
        </div>

        <div className="plate-legend" aria-label="Map legend">
          <span className="legend-item">
            <span className="legend-sq" style={{ background: '#2457C5' }} />
            <span>Open 5&apos; start</span>
          </span>
          <span className="legend-item">
            <span className="legend-sq" style={{ background: '#16735B' }} />
            <span>Paired stem</span>
          </span>
          <span className="legend-item">
            <span className="legend-sq" style={{ background: '#C84B31' }} />
            <span>Loose loop</span>
          </span>
          {caiSmooth && (
            <span className="legend-item">
              <span className="legend-dashed" />
              <span>Standard mRNA</span>
            </span>
          )}
        </div>
      </div>

      {/* Desktop 2-Layer Structural RNA Stem-Loop & Per-Base Protection Engraving (1200 × 248px) */}
      <div className="folding-svg-wrap desktop-only-block">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          width="100%"
          className="folding-svg"
          role="img"
          aria-label={`Structural RNA secondary structure domains aligned over per-base unpaired exposure bars for ${targetLabel}`}
          onMouseLeave={() => setHoverNt(null)}
        >
          {/* Upper structural canvas background */}
          <rect x="0" y="0" width={W} height={136} fill="#FAF9F6" />
          <line x1={padL} y1={136} x2={W - padR} y2={136} stroke="#DFDDD5" strokeWidth="1" />

          {/* Lower bar strip subtle gridlines */}
          <rect x="0" y="137" width={W} height={H - 137} fill="#FFFFFF" />
          {[0.25, 0.5, 0.75, 1.0].map((frac) => {
            const gy = barBot - frac * barH;
            return (
              <line
                key={frac}
                x1={padL}
                y1={gy}
                x2={W - padR}
                y2={gy}
                stroke="#EFECE4"
                strokeWidth="1"
              />
            );
          })}
          <text
            x={padL - 6}
            y={barTop + 4}
            textAnchor="end"
            fill="#8B94A3"
            fontSize="9"
            fontFamily="IBM Plex Mono, monospace"
          >
            1.0
          </text>
          <text
            x={padL - 6}
            y={barBot}
            textAnchor="end"
            fill="#8B94A3"
            fontSize="9"
            fontFamily="IBM Plex Mono, monospace"
          >
            0.0
          </text>

          {/* Cobalt 5' open initiation window band */}
          <rect
            x={padL}
            y="6"
            width={openGateX2 - padL}
            height={barBot - 6}
            fill="#2457C5"
            fillOpacity="0.055"
          />

          {/* 5'→3' Backbone baseline */}
          <line x1={padL} y1={backboneY} x2={W - padR} y2={backboneY} stroke="#C7C4B8" strokeWidth="1.5" />
          <line x1={padL} y1={backboneY} x2={openGateX2} y2={backboneY} stroke="#2457C5" strokeWidth="2.8" />
          <polygon
            points={`${padL},${backboneY - 3.5} ${padL - 4},${backboneY} ${padL},${backboneY + 3.5} ${padL + 4},${backboneY}`}
            fill="#2457C5"
          />

          {/* Gliding ribosome dome on open 5' AUG runway */}
          <path
            d={`M${padL + 10} ${backboneY - 5} C${padL + 10} ${backboneY - 22}, ${padL + 30} ${backboneY - 28}, ${padL + 44} ${backboneY - 22} C${padL + 52} ${backboneY - 18}, ${padL + 55} ${backboneY - 11}, ${padL + 55} ${backboneY - 5} Z`}
            fill="#2457C5"
            fillOpacity="0.18"
            stroke="#2457C5"
            strokeWidth="1.35"
          />
          <line
            x1={padL + 18}
            y1={backboneY - 33}
            x2={padL + 52}
            y2={backboneY - 33}
            stroke="#2457C5"
            strokeWidth="1.3"
          />
          <path
            d={`M${padL + 48} ${backboneY - 36} L${padL + 53} ${backboneY - 33} L${padL + 48} ${backboneY - 30}`}
            stroke="#2457C5"
            strokeWidth="1.3"
            fill="none"
          />
          <text
            x={padL + 10}
            y={backboneY - 41}
            fill="#2457C5"
            fontSize="9.8"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            5&apos; AUG
          </text>

          {/* Architectural 2D RNA stem-loop, bulge & clover domains */}
          {parsed.domains.map((dom, idx) =>
            renderDomainArchitecture(dom, xOf, backboneY, idx === intactIdx, idx),
          )}

          {/* Active selected/hovered base vertical calibration crosshair */}
          <line
            x1={activeX}
            y1="28"
            x2={activeX}
            y2={barBot}
            stroke={isExposedActive ? '#C84B31' : '#16735B'}
            strokeWidth="1.15"
            strokeDasharray="2.5 2.5"
          />

          {/* Clean top callout tag for active base (zero collision with stems below) */}
          {(() => {
            const tagW = 166;
            const tagX = Math.max(padL + 74, Math.min(W - padR - tagW, activeX - tagW / 2));
            const tagY = 8;
            const tagBg = isExposedActive ? '#FAF0ED' : '#EBF6F2';
            const tagStroke = isExposedActive ? '#C84B31' : '#16735B';
            const tagText = isExposedActive ? '#A63923' : '#16735B';
            return (
              <g>
                <rect
                  x={tagX}
                  y={tagY}
                  width={tagW}
                  height="20"
                  rx="2"
                  fill={tagBg}
                  stroke={tagStroke}
                  strokeWidth="1"
                />
                <text
                  x={tagX + tagW / 2}
                  y={tagY + 13.5}
                  textAnchor="middle"
                  fill={tagText}
                  fontSize="9.5"
                  fontWeight="600"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  nt {activeNt} · {activeBase} · {isExposedActive ? `${Math.round(activeProb37 * 100)}% unpaired` : 'shielded'}
                </text>
              </g>
            );
          })()}

          {/* Lower Layer: 1-to-1 Aligned Squared Per-Base Protection Bars */}
          {p37.map((val, i) => {
            const clamped = Math.max(0.02, Math.min(1, val));
            const h = clamped * barH;
            const x = padL + i * cellW + 0.8;
            const bw = Math.max(1.5, cellW - 1.6);
            const inGate = i < openGateEnd;
            const fill = inGate ? '#2457C5' : val >= 0.35 ? '#C84B31' : '#16735B';
            const isSel = i === activeIdx;
            return (
              <g key={i}>
                <rect
                  x={x}
                  y={barBot - h}
                  width={bw}
                  height={h}
                  fill={fill}
                  fillOpacity={isSel ? 1 : inGate ? 0.78 : val >= 0.35 ? 0.86 : 0.76}
                  stroke={isSel ? '#14181F' : 'none'}
                  strokeWidth={isSel ? 1 : 0}
                />
                <rect
                  x={padL + i * cellW}
                  y="30"
                  width={cellW}
                  height={barBot - 30}
                  fill="transparent"
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverNt(i + 1)}
                  onClick={() => onSelectNt(i + 1)}
                />
              </g>
            );
          })}

          {/* Standard mRNA (CAI-Optimal) dashed comparison curve */}
          {caiPoints && (
            <polyline
              points={caiPoints}
              fill="none"
              stroke="#A63923"
              strokeWidth="1.65"
              strokeDasharray="4.5 3.5"
              strokeOpacity="0.82"
              pointerEvents="none"
            />
          )}

          {/* Baseline rule & calibrated nucleotide ticks */}
          <line x1={padL} y1={barBot} x2={W - padR} y2={barBot} stroke="#C7C4B8" strokeWidth="1" />
          {ticks.map((t) => {
            const tx = xOf(t - 1);
            return (
              <g key={t}>
                <line x1={tx} y1={barBot} x2={tx} y2={barBot + 4} stroke="#8B94A3" strokeWidth="1" />
                <text
                  x={tx}
                  y={barBot + 15}
                  textAnchor={t === 1 ? 'start' : t === n ? 'end' : 'middle'}
                  fill="#646E7D"
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {t}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Mobile Condensed Engraving (320 × 114px) */}
      <div className="folding-svg-wrap mobile-only-block">
        <svg
          viewBox={`0 0 ${mW} ${mH}`}
          width="100%"
          className="folding-svg-mobile"
          role="img"
          aria-label={`Mobile folding and protection map for ${targetLabel}`}
        >
          <rect x="0" y="0" width={mW} height={60} fill="#FAF9F6" />
          <rect x="0" y="60" width={mW} height={mH - 60} fill="#FFFFFF" />
          <line x1={mPadL} y1={mBackboneY} x2={mW - mPadR} y2={mBackboneY} stroke="#C7C4B8" strokeWidth="1.1" />
          <line
            x1={mPadL}
            y1={mBackboneY}
            x2={mPadL + openGateEnd * mCellW}
            y2={mBackboneY}
            stroke="#2457C5"
            strokeWidth="2.2"
          />
          <text
            x={mPadL + 2}
            y={15}
            fill="#2457C5"
            fontSize="7.5"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            5&apos; AUG
          </text>

          {/* All stems & clover arms shown cleanly on mobile */}
          {mobileStems.map((dom, idx) => {
            const dcx = (mxOf(dom.start) + mxOf(dom.end)) / 2;
            const sw = Math.min(11, Math.max(6, (mxOf(dom.end) - mxOf(dom.start)) * 0.25));
            const dh = Math.min(41, 16 + dom.pairCount * 1.45);
            const ty = mBackboneY - dh;
            return (
              <g key={`md-${idx}`}>
                <path
                  d={`M${dcx - sw / 2} ${mBackboneY} L${dcx - sw / 2} ${ty + 4} C${dcx - sw / 2} ${ty - 2}, ${dcx + sw / 2} ${ty - 2}, ${dcx + sw / 2} ${ty + 4} L${dcx + sw / 2} ${mBackboneY}`}
                  stroke="#14181F"
                  strokeWidth="1.15"
                  fill="none"
                />
                <line x1={dcx - sw / 2 + 1} y1={ty + 9} x2={dcx + sw / 2 - 1} y2={ty + 9} stroke="#16735B" strokeWidth="1.2" />
                <line x1={dcx - sw / 2 + 1} y1={ty + 16} x2={dcx + sw / 2 - 1} y2={ty + 16} stroke="#16735B" strokeWidth="1.2" />
                {dh > 26 && (
                  <line x1={dcx - sw / 2 + 1} y1={ty + 23} x2={dcx + sw / 2 - 1} y2={ty + 23} stroke="#16735B" strokeWidth="1.2" />
                )}
                <circle cx={dcx} cy={ty + 1} r="1.8" fill={dom.hotspotProb37 >= 0.45 ? '#C84B31' : '#16735B'} />
              </g>
            );
          })}

          {p37.map((val, i) => {
            const h = Math.max(0.03, Math.min(1, val)) * mBarH;
            const fill = i < openGateEnd ? '#2457C5' : val >= 0.35 ? '#C84B31' : '#16735B';
            return (
              <rect
                key={`mb-${i}`}
                x={mPadL + i * mCellW}
                y={mBarBot - h}
                width={Math.max(1.2, mCellW - 0.5)}
                height={h}
                fill={fill}
                fillOpacity="0.82"
              />
            );
          })}

          {mCaiPoints && (
            <polyline
              points={mCaiPoints}
              fill="none"
              stroke="#A63923"
              strokeWidth="1.15"
              strokeDasharray="3 2.5"
              strokeOpacity="0.8"
            />
          )}
          <line x1={mPadL} y1={mBarBot} x2={mW - mPadR} y2={mBarBot} stroke="#C7C4B8" strokeWidth="0.9" />
        </svg>
      </div>
    </div>
  );
}
