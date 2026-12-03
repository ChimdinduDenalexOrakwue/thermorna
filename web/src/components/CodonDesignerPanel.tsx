import { useState } from 'react';
import {
  PRESET_BY_ID,
  THERAPEUTIC_PRESETS,
  type TargetId,
  type TherapeuticDesignPoint,
} from '../data/verifiedData.ts';
import { CheckIcon, ClipboardIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

export type DesignGoalId = 'cold_chain' | 'balanced' | 'max_speed';

interface CodonDesignerPanelProps {
  activeTargetId: TargetId;
  onSelectTarget: (id: TargetId) => void;
  goal: DesignGoalId;
  onChangeGoal: (goal: DesignGoalId) => void;
}

const PANEL_ORDER: TargetId[] = ['hEPO', 'eGFP', 'Firefly_Luciferase', 'Human_CFTR'];

export function CodonDesignerPanel({
  activeTargetId,
  onSelectTarget,
  goal,
  onChangeGoal,
}: CodonDesignerPanelProps) {
  const [guardOpen5p, setGuardOpen5p] = useState(true);
  const [guardHp4, setGuardHp4] = useState(true);
  const [guardUpa, setGuardUpa] = useState(true);
  const [hoveredPoint, setHoveredPoint] = useState<{
    targetName: string;
    point: TherapeuticDesignPoint;
  } | null>(null);
  const [copiedSeq, setCopiedSeq] = useState(false);

  const activePreset = PRESET_BY_ID[activeTargetId];

  const getDesignForGoal = (targetId: TargetId, g: DesignGoalId): TherapeuticDesignPoint => {
    const p = PRESET_BY_ID[targetId];
    const targetLabel =
      g === 'cold_chain'
        ? p.flagshipLabel
        : g === 'balanced'
          ? p.balancedLabel
          : p.highCaiLabel;
    return p.designs.find((d) => d.label === targetLabel) ?? p.designs[0];
  };

  const coldChainPt = getDesignForGoal(activeTargetId, 'cold_chain');
  const balancedPt = getDesignForGoal(activeTargetId, 'balanced');
  const maxSpeedPt = getDesignForGoal(activeTargetId, 'max_speed');
  const selectedPt =
    goal === 'cold_chain' ? coldChainPt : goal === 'balanced' ? balancedPt : maxSpeedPt;

  const selectedSequence =
    goal === 'cold_chain'
      ? activePreset.flagshipSequence
      : goal === 'balanced'
        ? activePreset.balancedSequence
        : activePreset.highCaiSequence;

  const priorityRows: Array<{
    id: DesignGoalId;
    title: string;
    gain: string;
    tooltip: string;
  }> = [
    {
      id: 'cold_chain',
      title: 'Best 50°C stability (est.)',
      gain: `${coldChainPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${coldChainPt.label} (computer estimate): Human codon match ${coldChainPt.cai.toFixed(3)} CAI, loose loops ${(coldChainPt.aup37 * 100).toFixed(1)}% at 37°C and ${(coldChainPt.aup50 * 100).toFixed(1)}% at 50°C, 5' start gate ${coldChainPt.dg5pInit.toFixed(1)} kcal/mol, max repeat ${coldChainPt.maxHomopolymer} nt.`,
    },
    {
      id: 'balanced',
      title: 'Balanced stability & speed',
      gain: `${balancedPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${balancedPt.label} (computer estimate): Human codon match ${balancedPt.cai.toFixed(3)} CAI, loose loops ${(balancedPt.aup37 * 100).toFixed(1)}% at 37°C and ${(balancedPt.aup50 * 100).toFixed(1)}% at 50°C, 5' start gate ${balancedPt.dg5pInit.toFixed(1)} kcal/mol, max repeat ${balancedPt.maxHomopolymer} nt.`,
    },
    {
      id: 'max_speed',
      title: 'Fastest cell reading',
      gain: `${maxSpeedPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${maxSpeedPt.label} (computer estimate): Human codon match ${maxSpeedPt.cai.toFixed(3)} CAI, loose loops ${(maxSpeedPt.aup37 * 100).toFixed(1)}% at 37°C and ${(maxSpeedPt.aup50 * 100).toFixed(1)}% at 50°C, 5' start gate ${maxSpeedPt.dg5pInit.toFixed(1)} kcal/mol, max repeat ${maxSpeedPt.maxHomopolymer} nt.`,
    },
  ];

  const handleCopySequence = () => {
    if (!navigator.clipboard?.writeText) return;
    navigator.clipboard
      .writeText(selectedSequence)
      .then(() => {
        setCopiedSeq(true);
        window.setTimeout(() => setCopiedSeq(false), 1600);
      })
      .catch(() => {});
  };

  const handleDownloadFasta = () => {
    const header = `>${activePreset.id}_${selectedPt.label.replace(/\s+/g, '_')} length=${selectedPt.lengthNt} CAI=${selectedPt.cai} t12_50C=${selectedPt.relHalfLife50}x dg5p=${selectedPt.dg5pInit} max_homopolymer=${selectedPt.maxHomopolymer}`;
    const wrapped = selectedSequence.match(/.{1,80}/g)?.join('\n') ?? selectedSequence;
    const blob = new Blob([`${header}\n${wrapped}\n`], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `thermorna_${activePreset.id.toLowerCase()}_${goal}.fa`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const violatesGuardrails = (pt: TherapeuticDesignPoint) => {
    if (guardHp4 && pt.maxHomopolymer > 4) return true;
    if (guardOpen5p && pt.dg5pInit < -10.5) return true;
    if (guardUpa && pt.category === 'mfe' && pt.upaCount > selectedPt.upaCount + 4) return true;
    return false;
  };

  const inspected = hoveredPoint ?? { targetName: activePreset.shortName, point: selectedPt };

  // Desktop 2×2 Pareto Frontier SVG layout
  const svgW = 748;
  const svgH = 364;
  const axisPadL = 16;
  const axisPadB = 18;
  const gapX = 18;
  const gapY = 14;
  const cellW = (svgW - axisPadL - gapX) / 2;
  const cellH = (svgH - axisPadB - gapY) / 2;

  // Mobile single-panel focused SVG layout for active target
  const mW = 336;
  const mH = 218;
  const mPadL = 44;
  const mPadR = 14;
  const mPadT = 26;
  const mPadB = 38;
  const mPw = mW - mPadL - mPadR;
  const mPh = mH - mPadT - mPadB;
  const mXMin = activeTargetId === 'eGFP' ? 0.72 : 0.74;
  const mXMax = 1.01;
  const mYMin = activeTargetId === 'eGFP' ? 0.74 : 0.94;
  const mYMax = activeTargetId === 'hEPO' ? 1.43 : activeTargetId === 'eGFP' ? 1.33 : 1.25;
  const mPx = (cai: number) => mPadL + ((cai - mXMin) / (mXMax - mXMin)) * mPw;
  const mPy = (hl: number) => mPadT + (1 - (hl - mYMin) / (mYMax - mYMin)) * mPh;
  const mPareto = activePreset.designs
    .filter((d) => d.isPareto3Obj)
    .sort((a, b) => a.cai - b.cai);
  const mCaiBase = activePreset.designs.find((d) => d.category === 'cai');
  const mMfeBase = activePreset.designs.find((d) => d.category === 'mfe');
  const mModernaBase = activePreset.designs.find((d) => d.category === 'moderna');
  const mXTicks = [0.75, 0.85, 0.95, 1.0].filter((v) => v >= mXMin);
  const mYTicks =
    activeTargetId === 'hEPO'
      ? [1.0, 1.2, 1.4]
      : activeTargetId === 'eGFP'
        ? [0.8, 1.0, 1.2]
        : [1.0, 1.1, 1.2];

  return (
    <div className="designer-grid">
      {/* Left Panel: 1. Pick a goal */}
      <div className="plate designer-controls">
        <div className="plate-heading-stack" style={{ marginBottom: 12 }}>
          <div className="plate-title-with-tip">
            <h3 className="plate-title">1. Pick a design goal</h3>
            <InfoTooltip
              ariaLabel="About design goal"
              align="left"
              content="Every option produces the exact same protein by swapping matching three-letter codons. All stability gains are computer estimates that still need lab tests."
            />
          </div>
          <p className="plate-subtitle">
            Every option builds the exact same protein by swapping matching codons.
          </p>
        </div>

        <div className="priority-list" role="radiogroup" aria-label="Design priority">
          {priorityRows.map((row) => {
            const isSelected = goal === row.id;
            return (
              <div
                key={row.id}
                role="radio"
                aria-checked={isSelected}
                tabIndex={0}
                className={`priority-row${isSelected ? ' active' : ''}`}
                onClick={() => onChangeGoal(row.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onChangeGoal(row.id);
                  }
                }}
              >
                <span className="priority-left">
                  <span className={`priority-radio${isSelected ? ' checked' : ''}`} aria-hidden="true" />
                  <span className="priority-title">{row.title}</span>
                  <InfoTooltip
                    ariaLabel={`Details for ${row.title}`}
                    align="left"
                    content={row.tooltip}
                  />
                </span>
                <span className="priority-gain mono">{row.gain}</span>
              </div>
            );
          })}
        </div>

        <div className="guardrail-group">
          <div className="guardrail-row">
            <label className="guardrail-check">
              <input
                type="checkbox"
                checked={guardOpen5p}
                onChange={(e) => setGuardOpen5p(e.target.checked)}
              />
              <span>Keep 5&apos; start gate open</span>
            </label>
            <InfoTooltip
              ariaLabel="About keeping 5-prime start gate open"
              align="left"
              content="Keeps the first 42 letters around the AUG start signal loose so ribosomes can attach and start reading (e.g., hEPO −6.5 vs. −17.3 kcal/mol in fold-only designs)."
            />
          </div>

          <div className="guardrail-row">
            <label className="guardrail-check">
              <input
                type="checkbox"
                checked={guardHp4}
                onChange={(e) => setGuardHp4(e.target.checked)}
              />
              <span>No repeats over 4 letters</span>
            </label>
            <InfoTooltip
              ariaLabel="About letter repeat limit"
              align="left"
              content="Blocks runs of 5 or more identical letters (like AAAAA or CCCCC). This helps labs print clean DNA templates without slippage errors."
            />
          </div>

          <div className="guardrail-row">
            <label className="guardrail-check">
              <input
                type="checkbox"
                checked={guardUpa}
                onChange={(e) => setGuardUpa(e.target.checked)}
              />
              <span>Cut immune-triggering UpA pairs</span>
            </label>
            <InfoTooltip
              ariaLabel="About reducing UpA pairs"
              align="left"
              content="Reduces fragile U-A letter pairs and extra uridine (U) bases. Those spots break faster in water and can trigger cell stress sensors."
            />
          </div>
        </div>

        {/* Compact Selected Design Summary (eliminates vertical void & shows active specs cleanly) */}
        <div className="selected-design-summary" aria-label="Selected design summary">
          <div className="summary-stat">
            <span className="summary-stat-label">50°C gain (est.)</span>
            <span className="summary-stat-val mono tone-pine">
              {selectedPt.relHalfLife50.toFixed(2)}×
            </span>
          </div>
          <div className="summary-stat">
            <span className="summary-stat-label">Codon match (CAI)</span>
            <span className="summary-stat-val mono">{selectedPt.cai.toFixed(3)}</span>
          </div>
          <div className="summary-stat">
            <span className="summary-stat-label">5&apos; start gate</span>
            <span className="summary-stat-val mono tone-cobalt">
              {selectedPt.dg5pInit.toFixed(1)} kcal/mol
            </span>
          </div>
          <div className="summary-stat">
            <span className="summary-stat-label">Max repeat</span>
            <span className="summary-stat-val mono tone-pine">
              {selectedPt.maxHomopolymer} nt
            </span>
          </div>
        </div>

        <div className="designer-export-bar">
          <button type="button" className="secondary-btn" onClick={handleCopySequence}>
            {copiedSeq ? <CheckIcon /> : <ClipboardIcon />}
            <span>{copiedSeq ? 'Copied mRNA' : 'Copy mRNA'}</span>
          </button>
          <button type="button" className="primary-btn" onClick={handleDownloadFasta}>
            Download FASTA
          </button>
        </div>
      </div>

      {/* Right Panel: 2. Stability vs. reading speed frontier */}
      <div className="plate frontier-plate">
        <div className="plate-header" style={{ marginBottom: 10 }}>
          <div className="plate-heading-stack">
            <div className="plate-title-with-tip">
              <h3 className="plate-title">2. Stability vs. reading speed</h3>
              <InfoTooltip
                ariaLabel="About stability vs reading speed chart"
                align="left"
                content="Shows computer-modeled 50°C stability gain (vertical axis) against human codon match CAI (horizontal axis) across four non-pathogen proteins. All dots are computer designs that still need lab tests."
              />
            </div>
            <p className="plate-subtitle">
              Higher dots resist 50°C heat better (modeled). Dots farther right use more common human codons.
            </p>
          </div>

          <div className="frontier-readout mono" aria-live="polite">
            {inspected.targetName} · CAI {inspected.point.cai.toFixed(3)} ·{' '}
            <span className="tone-pine">{inspected.point.relHalfLife50.toFixed(2)}× est.</span> · 5&apos;{' '}
            {inspected.point.dg5pInit.toFixed(1)} kcal/mol · max {inspected.point.maxHomopolymer} nt
          </div>
        </div>

        {/* Desktop & Tablet 2×2 Comparison SVG */}
        <div className="frontier-svg-wrap desktop-only-block">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            width="100%"
            style={{ display: 'block' }}
            role="img"
            aria-label="Two by two chart of modeled 50 degree Celsius stability versus human codon match across hEPO, eGFP, Firefly Luciferase, and Human CFTR"
            onMouseLeave={() => setHoveredPoint(null)}
          >
            {/* Shared Y-axis label */}
            <text
              x="9"
              y={(svgH - axisPadB) / 2}
              textAnchor="middle"
              fill="#646E7D"
              fontSize="9.5"
              fontWeight="500"
              fontFamily="Instrument Sans, sans-serif"
              transform={`rotate(-90 9 ${(svgH - axisPadB) / 2})`}
            >
              Modeled 50°C stability (higher = stronger)
            </text>

            {/* Shared X-axis label */}
            <text
              x={axisPadL + (svgW - axisPadL) / 2}
              y={svgH - 3}
              textAnchor="middle"
              fill="#646E7D"
              fontSize="9.5"
              fontWeight="500"
              fontFamily="Instrument Sans, sans-serif"
            >
              Human codon match (CAI · farther right = more common human codons)
            </text>

            {PANEL_ORDER.map((tid, idx) => {
              const preset = THERAPEUTIC_PRESETS.find((p) => p.id === tid)!;
              const col = idx % 2;
              const row = Math.floor(idx / 2);
              const ox = axisPadL + col * (cellW + gapX);
              const oy = row * (cellH + gapY);
              const isActivePanel = tid === activeTargetId;

              const padL = 42;
              const padR = 14;
              const padT = 26;
              const padB = 26;
              const pw = cellW - padL - padR;
              const ph = cellH - padT - padB;

              const xMin = tid === 'eGFP' ? 0.72 : 0.74;
              const xMax = 1.01;
              const yMin = tid === 'eGFP' ? 0.74 : 0.94;
              const yMax = tid === 'hEPO' ? 1.43 : tid === 'eGFP' ? 1.33 : 1.25;

              const px = (cai: number) => ox + padL + ((cai - xMin) / (xMax - xMin)) * pw;
              const py = (hl: number) => oy + padT + (1 - (hl - yMin) / (yMax - yMin)) * ph;

              const paretoChain = preset.designs
                .filter((d) => d.isPareto3Obj)
                .sort((a, b) => a.cai - b.cai);

              const caiBase = preset.designs.find((d) => d.category === 'cai');
              const mfeBase = preset.designs.find((d) => d.category === 'mfe');
              const modernaBase = preset.designs.find((d) => d.category === 'moderna');
              const activeDesign = isActivePanel ? selectedPt : null;

              const y100 = py(1.0);
              const xTicks = [0.75, 0.85, 0.95, 1.0].filter((v) => v >= xMin);
              const yTicks =
                tid === 'hEPO'
                  ? [1.0, 1.2, 1.4]
                  : tid === 'eGFP'
                    ? [0.8, 1.0, 1.2]
                    : [1.0, 1.1, 1.2];

              return (
                <g
                  key={tid}
                  style={{ cursor: 'pointer' }}
                  onClick={() => onSelectTarget(tid)}
                >
                  <rect
                    x={ox + 0.5}
                    y={oy + 0.5}
                    width={cellW - 1}
                    height={cellH - 1}
                    rx="3"
                    fill={isActivePanel ? '#FAF9F6' : '#FFFFFF'}
                    stroke={isActivePanel ? '#16735B' : '#DFDDD5'}
                    strokeWidth={isActivePanel ? '1.35' : '1'}
                  />

                  <text
                    x={ox + 12}
                    y={oy + 17}
                    fill="#14181F"
                    fontSize="11"
                    fontWeight="600"
                    fontFamily="Instrument Sans, sans-serif"
                  >
                    {preset.name}
                  </text>
                  <text
                    x={ox + cellW - 12}
                    y={oy + 17}
                    textAnchor="end"
                    fill={isActivePanel ? '#16735B' : '#646E7D'}
                    fontSize="9.5"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {preset.lengthNt.toLocaleString()} nt
                  </text>

                  <line
                    x1={ox + padL}
                    y1={y100}
                    x2={ox + cellW - padR}
                    y2={y100}
                    stroke="#D6D3C9"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                  />

                  <line
                    x1={ox + padL}
                    y1={oy + padT}
                    x2={ox + padL}
                    y2={oy + cellH - padB}
                    stroke="#C7C4B8"
                    strokeWidth="1"
                  />
                  <line
                    x1={ox + padL}
                    y1={oy + cellH - padB}
                    x2={ox + cellW - padR}
                    y2={oy + cellH - padB}
                    stroke="#C7C4B8"
                    strokeWidth="1"
                  />

                  {yTicks.map((yt) => (
                    <text
                      key={yt}
                      x={ox + padL - 6}
                      y={py(yt) + 3}
                      textAnchor="end"
                      fill="#646E7D"
                      fontSize="8.8"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {yt.toFixed(1)}×
                    </text>
                  ))}

                  {xTicks.map((xt) => (
                    <text
                      key={xt}
                      x={px(xt)}
                      y={oy + cellH - padB + 12}
                      textAnchor="middle"
                      fill="#646E7D"
                      fontSize="8.8"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {xt.toFixed(2)}
                    </text>
                  ))}

                  {paretoChain.length > 1 && (
                    <polyline
                      points={paretoChain
                        .map((d) => `${px(d.cai).toFixed(1)},${py(d.relHalfLife50).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke="#16735B"
                      strokeWidth="1.9"
                    />
                  )}

                  {modernaBase && (
                    <g
                      onMouseEnter={() =>
                        setHoveredPoint({ targetName: preset.shortName, point: modernaBase })
                      }
                    >
                      <polygon
                        points={`${px(modernaBase.cai)},${py(modernaBase.relHalfLife50) - 5} ${px(modernaBase.cai) + 5},${py(modernaBase.relHalfLife50) + 4} ${px(modernaBase.cai) - 5},${py(modernaBase.relHalfLife50) + 4}`}
                        fill="#2457C5"
                        stroke="#FFFFFF"
                        strokeWidth="1"
                      />
                      <text
                        x={px(modernaBase.cai) + 8}
                        y={py(modernaBase.relHalfLife50) + 3}
                        fill="#2457C5"
                        fontSize="8.5"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        Moderna
                      </text>
                    </g>
                  )}

                  {caiBase && (
                    <rect
                      x={px(caiBase.cai) - 4}
                      y={py(caiBase.relHalfLife50) - 4}
                      width="8"
                      height="8"
                      fill={violatesGuardrails(caiBase) ? '#FFFFFF' : '#646E7D'}
                      stroke="#646E7D"
                      strokeWidth="1.5"
                      onMouseEnter={() =>
                        setHoveredPoint({ targetName: preset.shortName, point: caiBase })
                      }
                    />
                  )}

                  {mfeBase && (
                    <polygon
                      points={`${px(mfeBase.cai)},${py(mfeBase.relHalfLife50) - 5} ${px(mfeBase.cai) + 5},${py(mfeBase.relHalfLife50)} ${px(mfeBase.cai)},${py(mfeBase.relHalfLife50) + 5} ${px(mfeBase.cai) - 5},${py(mfeBase.relHalfLife50)}`}
                      fill={violatesGuardrails(mfeBase) ? '#FFFFFF' : '#C84B31'}
                      stroke="#C84B31"
                      strokeWidth="1.5"
                      onMouseEnter={() =>
                        setHoveredPoint({ targetName: preset.shortName, point: mfeBase })
                      }
                    />
                  )}

                  {paretoChain.map((d) => {
                    const cx = px(d.cai);
                    const cy = py(d.relHalfLife50);
                    const isFocused = activeDesign?.label === d.label;
                    return (
                      <g
                        key={d.label}
                        onMouseEnter={() => setHoveredPoint({ targetName: preset.shortName, point: d })}
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectTarget(tid);
                          if (d.label === preset.flagshipLabel) onChangeGoal('cold_chain');
                          else if (d.label === preset.balancedLabel) onChangeGoal('balanced');
                          else if (d.label === preset.highCaiLabel) onChangeGoal('max_speed');
                        }}
                      >
                        {isFocused && (
                          <circle
                            cx={cx}
                            cy={cy}
                            r="7.5"
                            fill="none"
                            stroke="#14181F"
                            strokeWidth="1.35"
                          />
                        )}
                        <circle
                          cx={cx}
                          cy={cy}
                          r={isFocused ? 4.4 : 3.6}
                          fill="#16735B"
                          stroke="#FFFFFF"
                          strokeWidth="1"
                        />
                      </g>
                    );
                  })}
                </g>
              );
            })}
          </svg>
        </div>

        {/* Mobile Focused Single-Protein SVG (crisp, legible labels on 390px screens) */}
        <div className="frontier-svg-wrap mobile-only-block">
          <svg
            viewBox={`0 0 ${mW} ${mH}`}
            width="100%"
            style={{ display: 'block' }}
            role="img"
            aria-label={`Modeled 50 degree Celsius stability versus human codon match for ${activePreset.name}`}
          >
            <rect
              x="0.5"
              y="0.5"
              width={mW - 1}
              height={mH - 1}
              rx="3"
              fill="#FAF9F6"
              stroke="#16735B"
              strokeWidth="1.2"
            />
            <text
              x="12"
              y="18"
              fill="#14181F"
              fontSize="11.5"
              fontWeight="600"
              fontFamily="Instrument Sans, sans-serif"
            >
              {activePreset.name}
            </text>
            <text
              x={mW - 12}
              y="18"
              textAnchor="end"
              fill="#16735B"
              fontSize="10"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {activePreset.lengthNt.toLocaleString()} nt
            </text>

            <line
              x1={mPadL}
              y1={mPy(1.0)}
              x2={mW - mPadR}
              y2={mPy(1.0)}
              stroke="#D6D3C9"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <line x1={mPadL} y1={mPadT} x2={mPadL} y2={mH - mPadB} stroke="#C7C4B8" strokeWidth="1" />
            <line
              x1={mPadL}
              y1={mH - mPadB}
              x2={mW - mPadR}
              y2={mH - mPadB}
              stroke="#C7C4B8"
              strokeWidth="1"
            />

            {mYTicks.map((yt) => (
              <text
                key={yt}
                x={mPadL - 6}
                y={mPy(yt) + 3.5}
                textAnchor="end"
                fill="#646E7D"
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                {yt.toFixed(1)}×
              </text>
            ))}
            {mXTicks.map((xt) => (
              <text
                key={xt}
                x={mPx(xt)}
                y={mH - mPadB + 14}
                textAnchor="middle"
                fill="#646E7D"
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                {xt.toFixed(2)}
              </text>
            ))}

            <text
              x={mPadL + mPw / 2}
              y={mH - 8}
              textAnchor="middle"
              fill="#646E7D"
              fontSize="9.5"
              fontFamily="Instrument Sans, sans-serif"
            >
              Human codon match (CAI) · tap a protein above to switch
            </text>

            {mPareto.length > 1 && (
              <polyline
                points={mPareto
                  .map((d) => `${mPx(d.cai).toFixed(1)},${mPy(d.relHalfLife50).toFixed(1)}`)
                  .join(' ')}
                fill="none"
                stroke="#16735B"
                strokeWidth="2"
              />
            )}

            {mModernaBase && (
              <g>
                <polygon
                  points={`${mPx(mModernaBase.cai)},${mPy(mModernaBase.relHalfLife50) - 5.5} ${mPx(mModernaBase.cai) + 5.5},${mPy(mModernaBase.relHalfLife50) + 4.5} ${mPx(mModernaBase.cai) - 5.5},${mPy(mModernaBase.relHalfLife50) + 4.5}`}
                  fill="#2457C5"
                  stroke="#FFFFFF"
                  strokeWidth="1"
                />
                <text
                  x={mPx(mModernaBase.cai) + 8}
                  y={mPy(mModernaBase.relHalfLife50) + 3.5}
                  fill="#2457C5"
                  fontSize="9.5"
                  fontWeight="600"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  Moderna
                </text>
              </g>
            )}

            {mCaiBase && (
              <rect
                x={mPx(mCaiBase.cai) - 4.5}
                y={mPy(mCaiBase.relHalfLife50) - 4.5}
                width="9"
                height="9"
                fill={violatesGuardrails(mCaiBase) ? '#FFFFFF' : '#646E7D'}
                stroke="#646E7D"
                strokeWidth="1.5"
              />
            )}

            {mMfeBase && (
              <polygon
                points={`${mPx(mMfeBase.cai)},${mPy(mMfeBase.relHalfLife50) - 5.5} ${mPx(mMfeBase.cai) + 5.5},${mPy(mMfeBase.relHalfLife50)} ${mPx(mMfeBase.cai)},${mPy(mMfeBase.relHalfLife50) + 5.5} ${mPx(mMfeBase.cai) - 5.5},${mPy(mMfeBase.relHalfLife50)}`}
                fill={violatesGuardrails(mMfeBase) ? '#FFFFFF' : '#C84B31'}
                stroke="#C84B31"
                strokeWidth="1.5"
              />
            )}

            {mPareto.map((d) => {
              const cx = mPx(d.cai);
              const cy = mPy(d.relHalfLife50);
              const isFocused = selectedPt.label === d.label;
              return (
                <g
                  key={d.label}
                  onClick={() => {
                    if (d.label === activePreset.flagshipLabel) onChangeGoal('cold_chain');
                    else if (d.label === activePreset.balancedLabel) onChangeGoal('balanced');
                    else if (d.label === activePreset.highCaiLabel) onChangeGoal('max_speed');
                  }}
                >
                  {isFocused && (
                    <circle cx={cx} cy={cy} r="8.5" fill="none" stroke="#14181F" strokeWidth="1.5" />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isFocused ? 5 : 4}
                    fill="#16735B"
                    stroke="#FFFFFF"
                    strokeWidth="1"
                  />
                </g>
              );
            })}
          </svg>
        </div>

        {/* Compact frontier legend */}
        <div className="frontier-legend" aria-label="Trade-off chart legend">
          <span className="legend-item">
            <span className="legend-dot" style={{ background: '#16735B' }} />
            <span>ThermoRNA (safe repeats, open 5&apos;)</span>
          </span>
          <span className="legend-item">
            <span className="legend-diamond" />
            <span>Fold-only (MFE)</span>
          </span>
          <span className="legend-item">
            <span className="legend-sq-outline" />
            <span>Speed-only (CAI)</span>
          </span>
          <span className="legend-item">
            <span className="legend-tri" />
            <span>Moderna ref</span>
          </span>
        </div>
      </div>
    </div>
  );
}
