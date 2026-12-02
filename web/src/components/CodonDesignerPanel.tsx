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
      title: 'Modeled 50°C stability',
      gain: `${coldChainPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${coldChainPt.label} (in silico modeled estimate): Human CAI ${coldChainPt.cai.toFixed(3)}, 37°C/50°C exposure ${(coldChainPt.aup37 * 100).toFixed(1)}% / ${(coldChainPt.aup50 * 100).toFixed(1)}%, 5' start gate ${coldChainPt.dg5pInit.toFixed(1)} kcal/mol, max homopolymer ${coldChainPt.maxHomopolymer}.`,
    },
    {
      id: 'balanced',
      title: 'Balanced stability & speed',
      gain: `${balancedPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${balancedPt.label}: Human CAI ${balancedPt.cai.toFixed(3)}, 37°C/50°C exposure ${(balancedPt.aup37 * 100).toFixed(1)}% / ${(balancedPt.aup50 * 100).toFixed(1)}%, 5' start gate ${balancedPt.dg5pInit.toFixed(1)} kcal/mol, max homopolymer ${balancedPt.maxHomopolymer}.`,
    },
    {
      id: 'max_speed',
      title: 'Maximum reading speed',
      gain: `${maxSpeedPt.relHalfLife50.toFixed(2)}×`,
      tooltip: `${maxSpeedPt.label}: Human CAI ${maxSpeedPt.cai.toFixed(3)}, 37°C/50°C exposure ${(maxSpeedPt.aup37 * 100).toFixed(1)}% / ${(maxSpeedPt.aup50 * 100).toFixed(1)}%, 5' start gate ${maxSpeedPt.dg5pInit.toFixed(1)} kcal/mol, max homopolymer ${maxSpeedPt.maxHomopolymer}.`,
    },
  ];

  const handleCopySequence = () => {
    navigator.clipboard?.writeText(selectedSequence).catch(() => {});
    setCopiedSeq(true);
    window.setTimeout(() => setCopiedSeq(false), 1600);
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

  // Helper to check if a baseline design violates the user's checked clinical guardrails
  const violatesGuardrails = (pt: TherapeuticDesignPoint) => {
    if (guardHp4 && pt.maxHomopolymer > 4) return true;
    if (guardOpen5p && pt.dg5pInit < -10.5) return true;
    if (guardUpa && pt.category === 'mfe' && pt.upaCount > selectedPt.upaCount + 4) return true;
    return false;
  };

  const inspected = hoveredPoint ?? { targetName: activePreset.shortName, point: selectedPt };

  // 2×2 Pareto Frontier SVG layout (748 × 360px, DESIGN_SPEC.md §4.5)
  const svgW = 748;
  const svgH = 360;
  const gapX = 20;
  const gapY = 18;
  const cellW = (svgW - gapX) / 2; // 364
  const cellH = (svgH - gapY) / 2; // 171

  return (
    <div className="designer-grid">
      {/* Left Panel: 1. Target & design goal */}
      <div className="plate designer-controls">
        <div className="plate-title-with-tip" style={{ marginBottom: 14 }}>
          <h3 className="plate-title">1. Target &amp; design goal</h3>
          <InfoTooltip
            ariaLabel="About target and design goal"
            align="left"
            content="Choose a design priority along the synonymous trade-off (Pareto) frontier. All candidates are in silico designs translating to the exact same amino-acid sequence while balancing modeled 50°C in-solution stability against human codon readability (Codon Adaptation Index, CAI)."
          />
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
              content="Explicitly decouples the first 42 bases around AUG so strong downstream folding never traps ribosome initiation (e.g., hEPO −6.5 vs. −17.3 kcal/mol in MFE-only)."
            />
          </div>

          <div className="guardrail-row">
            <label className="guardrail-check">
              <input
                type="checkbox"
                checked={guardHp4}
                onChange={(e) => setGuardHp4(e.target.checked)}
              />
              <span>Homopolymer ≤ 4 nt</span>
            </label>
            <InfoTooltip
              ariaLabel="About homopolymer guardrail"
              align="left"
              content="Forbids runs of 5 or more identical nucleotides (AAAAA, CCCCC, GGGGG, UUUUU) to prevent DNA template synthesis failure and polymerase slippage."
            />
          </div>

          <div className="guardrail-row">
            <label className="guardrail-check">
              <input
                type="checkbox"
                checked={guardUpa}
                onChange={(e) => setGuardUpa(e.target.checked)}
              />
              <span>Reduce immune-triggering UpA pairs</span>
            </label>
            <InfoTooltip
              ariaLabel="About UpA minimization"
              align="left"
              content="Penalizes hyper-labile UpA dinucleotides and excess uridine during synonymous codon refinement, lowering both chemical hydrolysis and cellular immune sensing."
            />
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

      {/* Right Panel: 2. Modeled 50°C stability vs. readability frontier (2×2 SVG) */}
      <div className="plate frontier-plate">
        <div className="plate-header" style={{ marginBottom: 10 }}>
          <div className="plate-title-with-tip">
            <h3 className="plate-title">2. Modeled 50°C stability vs. readability frontier</h3>
            <InfoTooltip
              ariaLabel="About Pareto frontier plot"
              align="left"
              content="Modeled 50°C relative in-solution stability (computational mechanistic estimate, Y-axis) vs. Human Codon Adaptation Index CAI (X-axis) across four non-pathogen therapeutic and reference proteins. All candidates are in silico designs requiring prospective experimental validation."
            />
          </div>

          <div className="frontier-readout mono" aria-live="polite">
            {inspected.targetName} · CAI {inspected.point.cai.toFixed(3)} ·{' '}
            <span className="tone-pine">{inspected.point.relHalfLife50.toFixed(2)}×</span> · 5&apos;{' '}
            {inspected.point.dg5pInit.toFixed(1)} kcal/mol · Homopolymer {inspected.point.maxHomopolymer} nt
          </div>
        </div>

        <div className="frontier-svg-wrap">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            width="100%"
            style={{ display: 'block' }}
            role="img"
            aria-label="Two by two Pareto frontier chart of modeled 50 degree Celsius relative stability versus Human CAI across hEPO, eGFP, Firefly Luciferase, and Human CFTR"
            onMouseLeave={() => setHoveredPoint(null)}
          >
            {PANEL_ORDER.map((tid, idx) => {
              const preset = THERAPEUTIC_PRESETS.find((p) => p.id === tid)!;
              const col = idx % 2;
              const row = Math.floor(idx / 2);
              const ox = col * (cellW + gapX);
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

                  {/* Panel Header */}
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

                  {/* 1.00× baseline dashed reference line */}
                  <line
                    x1={ox + padL}
                    y1={y100}
                    x2={ox + cellW - padR}
                    y2={y100}
                    stroke="#D6D3C9"
                    strokeWidth="1"
                    strokeDasharray="3 3"
                  />

                  {/* Axes */}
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

                  {/* Y-axis ticks */}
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

                  {/* X-axis ticks */}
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

                  {/* Connected ThermoRNA-Pareto frontier curve */}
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

                  {/* Moderna reference triangle on eGFP */}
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

                  {/* CAI-Optimal baseline square */}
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

                  {/* MFE-Only baseline diamond */}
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

                  {/* Feasible ThermoRNA-Pareto nodes */}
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

        {/* Compact single-row frontier legend */}
        <div className="frontier-legend" aria-label="Trade-off frontier legend">
          <span className="legend-item">
            <span className="legend-dot" style={{ background: '#16735B' }} />
            <span>ThermoRNA-Pareto (Homopolymer ≤ 4 nt, open 5&apos;)</span>
          </span>
          <span className="legend-item">
            <span className="legend-diamond" />
            <span>MFE-Only</span>
          </span>
          <span className="legend-item">
            <span className="legend-sq-outline" />
            <span>CAI-Optimal</span>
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
