import { useMemo, useState } from 'react';
import {
  PRESET_BY_ID,
  THERAPEUTIC_PRESETS,
  type TargetId,
} from './data/verifiedData.ts';
import {
  cleanRnaSequence,
  scoreCustomRna,
  type CustomScoredRna,
} from './engine/thermorna.ts';
import { BenchmarksSection } from './components/BenchmarksSection.tsx';
import { CodonDesignerPanel, type DesignGoalId } from './components/CodonDesignerPanel.tsx';
import { FoldingProtectionPlate } from './components/FoldingProtectionPlate.tsx';
import {
  FullStrandUnfoldingMap,
  type UnfoldingSeries,
} from './components/FullStrandUnfoldingMap.tsx';
import { GlossaryAndFooter, PAPER_URL } from './components/GlossaryAndFooter.tsx';
import {
  GitHubIcon,
  HeroDiagramDesktop,
  HeroDiagramMobile,
  ThermoRnaEmblem,
} from './components/Icons.tsx';
import { InfoTooltip } from './components/InfoTooltip.tsx';
import { ScorecardStrip, type ScorecardMetrics } from './components/ScorecardStrip.tsx';
import { SdkTerminalSection } from './components/SdkTerminalSection.tsx';

type WorkbenchMode = 'score' | 'design';

const VALID_TARGETS: TargetId[] = ['hEPO', 'eGFP', 'Firefly_Luciferase', 'Human_CFTR'];

function getInitialQuery() {
  if (typeof window === 'undefined') {
    return { target: 'hEPO' as TargetId, mode: 'score' as WorkbenchMode, scan: false };
  }
  const q = new URLSearchParams(window.location.search);
  const rawPreset = q.get('preset');
  const target: TargetId =
    rawPreset && (VALID_TARGETS as string[]).includes(rawPreset)
      ? (rawPreset as TargetId)
      : 'hEPO';
  const mode: WorkbenchMode = q.get('mode') === 'design' ? 'design' : 'score';
  const scan = q.get('scan') === '1' || q.get('scan') === 'true';
  return { target, mode, scan };
}

function unquantize(arr: number[]): number[] {
  return arr.map((v) => v / 1000);
}

const DEFAULT_CUSTOM_RNA =
  '>Custom_mRNA_5prime\nAUGGCGCUUCGGCGCCUGGCUGUGGCUGCUGCUGAGCCUCCUGUCGCUGCCGCUCGGGCUCCCGGUUCUCGGGGCGCCGCCCCGGCUGAUCUGCGAUAGCCGGGUGCUCGAGGCCAAG';

export default function App() {
  const initial = useMemo(() => getInitialQuery(), []);
  const [activeTargetId, setActiveTargetId] = useState<TargetId>(initial.target);
  const [workbenchMode, setWorkbenchMode] = useState<WorkbenchMode>(initial.mode);
  const [designGoal, setDesignGoal] = useState<DesignGoalId>('cold_chain');
  const [showUnfoldingScan, setShowUnfoldingScan] = useState<boolean>(initial.scan);
  const [isCustomMode, setIsCustomMode] = useState<boolean>(false);
  const [customInput, setCustomInput] = useState<string>(DEFAULT_CUSTOM_RNA);
  const [focusNt, setFocusNt] = useState<number>(PRESET_BY_ID[initial.target].defaultFocusNt);
  const [activeNav, setActiveNav] = useState<'try' | 'benchmarks' | 'sdk'>('try');

  const activePreset = PRESET_BY_ID[activeTargetId];

  // Live browser Turner-2004 multi-temperature folding when user pastes a custom RNA
  const customEval = useMemo<{
    scored: CustomScoredRna | null;
    error: string | null;
  }>(() => {
    if (!isCustomMode) return { scored: null, error: null };
    const cleaned = cleanRnaSequence(customInput);
    if (cleaned.error) return { scored: null, error: cleaned.error };
    const scored = scoreCustomRna(cleaned.sequence);
    return { scored, error: null };
  }, [isCustomMode, customInput]);

  // Preset unquantized 120-nt & full-strand profiles
  const presetProfiles = useMemo(() => {
    const w = activePreset.window120;
    const f = activePreset.fullStrandBinned;
    const windowSeries: UnfoldingSeries = {
      p24: unquantize(w.p24),
      p37: unquantize(w.p37),
      p50: unquantize(w.p50),
      pDeep: unquantize(w.pDeep),
      pClose: unquantize(w.pClose),
      pHp: unquantize(w.pHp),
      pInt: unquantize(w.pInt),
      pBulge: unquantize(w.pBulge),
      pMl: unquantize(w.pMl),
      pExt: unquantize(w.pExt),
    };
    const fullBinnedSeries: UnfoldingSeries = {
      p24: unquantize(f.p24),
      p37: unquantize(f.p37),
      p50: unquantize(f.p50),
      pDeep: unquantize(f.pDeep),
      pClose: unquantize(f.pClose),
      pHp: unquantize(f.pHp),
      pInt: unquantize(f.pInt),
      pBulge: unquantize(f.pBulge),
      pMl: unquantize(f.pMl),
      pExt: unquantize(f.pExt),
    };
    return {
      windowSeries,
      fullBinnedSeries,
      caiP37: unquantize(w.caiP37),
    };
  }, [activePreset]);

  const flagshipRow = useMemo(
    () => activePreset.designs.find((d) => d.label === activePreset.flagshipLabel)!,
    [activePreset],
  );
  const caiRow = useMemo(
    () => activePreset.designs.find((d) => d.label === 'CAI-Optimal')!,
    [activePreset],
  );

  const usingCustom = isCustomMode && customEval.scored !== null;

  const activeScorecard: ScorecardMetrics = useMemo(() => {
    if (usingCustom && customEval.scored) {
      const c = customEval.scored;
      return {
        aup37Pct: c.aup37 * 100,
        baselineAup37Pct: null,
        aup50Pct: c.aup50 * 100,
        shelfLife50x: c.estShelfLife50,
        dg5pInit: c.dg5pInit,
        baselineDg5pInit: null,
        maxHomopolymer: c.stats.maxHomopolymer,
        baselineMaxHomopolymer: null,
        isCustom: true,
      };
    }
    return {
      aup37Pct: flagshipRow.aup37 * 100,
      baselineAup37Pct: caiRow.aup37 * 100,
      aup50Pct: flagshipRow.aup50 * 100,
      shelfLife50x: flagshipRow.relHalfLife50,
      dg5pInit: flagshipRow.dg5pInit,
      baselineDg5pInit: caiRow.dg5pInit,
      maxHomopolymer: flagshipRow.maxHomopolymer,
      baselineMaxHomopolymer: caiRow.maxHomopolymer,
      isCustom: false,
    };
  }, [usingCustom, customEval.scored, flagshipRow, caiRow]);

  const activeSequence = usingCustom && customEval.scored
    ? customEval.scored.sequence
    : activePreset.flagshipSequence;
  const activeLengthNt = activeSequence.length;
  const activeLabel = usingCustom ? 'Custom RNA' : activePreset.name;

  const activeWindowSeries: UnfoldingSeries =
    usingCustom && customEval.scored
      ? {
          p24: customEval.scored.p24,
          p37: customEval.scored.p37,
          p50: customEval.scored.p50,
          pDeep: customEval.scored.pDeep,
          pClose: customEval.scored.pClose,
          pHp: customEval.scored.pHp,
          pInt: customEval.scored.pInt,
          pBulge: customEval.scored.pBulge,
          pMl: customEval.scored.pMl,
          pExt: customEval.scored.pExt,
        }
      : presetProfiles.windowSeries;

  const activeMfeStructure =
    usingCustom && customEval.scored
      ? customEval.scored.mfeStructure
      : activePreset.window120.mfeStructure;

  const activeCaiP37 = usingCustom ? null : presetProfiles.caiP37;

  const handleSelectPreset = (id: TargetId) => {
    setIsCustomMode(false);
    setActiveTargetId(id);
    setFocusNt(PRESET_BY_ID[id].defaultFocusNt);
  };

  const handleTogglePaste = () => {
    if (!isCustomMode) {
      setIsCustomMode(true);
      setWorkbenchMode('score');
      const cleaned = cleanRnaSequence(customInput);
      if (!cleaned.error) {
        const s = scoreCustomRna(cleaned.sequence);
        setFocusNt(s.defaultFocusNt);
      }
    } else {
      setIsCustomMode(false);
      setFocusNt(activePreset.defaultFocusNt);
    }
  };

  const handleToggleScan = () => {
    setShowUnfoldingScan((prev) => {
      const next = !prev;
      if (next) {
        window.setTimeout(() => {
          document
            .getElementById('unfolding-scan')
            ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 40);
      }
      return next;
    });
  };

  return (
    <div className="page-shell">
      {/* Header (60px desktop / 50px mobile) */}
      <header className="site-header">
        <div className="container header-inner">
          <div className="header-left">
            <a href="#top" className="brand-link" onClick={() => setActiveNav('try')}>
              <ThermoRnaEmblem />
              <span>ThermoRNA.</span>
            </a>

            <nav className="nav-links" aria-label="Primary navigation">
              <a
                href="#try-it"
                className={`nav-link${activeNav === 'try' ? ' active' : ''}`}
                onClick={() => setActiveNav('try')}
              >
                Try it
              </a>
              <a
                href="#benchmarks"
                className={`nav-link${activeNav === 'benchmarks' ? ' active' : ''}`}
                onClick={() => setActiveNav('benchmarks')}
              >
                Benchmarks
              </a>
              <a
                href="#sdk"
                className={`nav-link${activeNav === 'sdk' ? ' active' : ''}`}
                onClick={() => setActiveNav('sdk')}
              >
                Rust &amp; Python
              </a>
              <a
                href={PAPER_URL}
                target="_blank"
                rel="noreferrer"
                className="nav-link"
              >
                Paper
              </a>
            </nav>
          </div>

          <div className="header-right">
            <a
              href="https://github.com/ChimdinduDenalexOrakwue/thermorna"
              target="_blank"
              rel="noreferrer"
              className="header-ext"
            >
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>

          <div className="mobile-header-links">
            <a
              href={PAPER_URL}
              target="_blank"
              rel="noreferrer"
              className="header-ext"
            >
              <span>Paper</span>
            </a>
            <a
              href="https://github.com/ChimdinduDenalexOrakwue/thermorna"
              target="_blank"
              rel="noreferrer"
              className="header-ext"
            >
              <GitHubIcon />
              <span>GitHub</span>
            </a>
          </div>
        </div>
      </header>

      <main id="top">
        {/* Hero Section */}
        <section className="hero-section">
          <div className="container">
            <div className="hero-grid">
              <div className="hero-left">
                <p className="hero-kicker">Open-source mRNA stability &amp; codon tool</p>
                <h1 className="hero-title">Protect fragile mRNA loops without changing the protein</h1>
                <p className="hero-body">
                  An mRNA strand breaks fastest where its letters hang loose in open loops. If you
                  fold the whole strand too tight, cells struggle to read the start signal.
                  ThermoRNA maps how mRNA folds at 24°C, 37°C, and 50°C. It then swaps matching
                  three-letter codons to shield weak loops while keeping the protein identical.
                </p>

                <div className="hero-actions desktop-only-flex">
                  <a
                    href="#try-it"
                    className="primary-btn"
                    onClick={() => {
                      setWorkbenchMode('score');
                      setActiveNav('try');
                    }}
                  >
                    Score an mRNA ↓
                  </a>
                  <a
                    href="#try-it"
                    className="hero-text-link"
                    onClick={() => {
                      setWorkbenchMode('design');
                      setIsCustomMode(false);
                      setActiveNav('try');
                    }}
                  >
                    Design stable codons →
                  </a>
                  <a
                    href={PAPER_URL}
                    target="_blank"
                    rel="noreferrer"
                    className="hero-text-link"
                  >
                    Read the paper ↗
                  </a>
                </div>
              </div>

              <div className="hero-right">
                <div className="desktop-only-block">
                  <HeroDiagramDesktop />
                  <div className="hero-why-row">
                    <InfoTooltip
                      triggerText="Why does mRNA stability matter?"
                      ariaLabel="Why does mRNA stability matter?"
                      align="right"
                      content="Loose single-stranded RNA loops snap easily in water. Swapping matching codons lets the strand pair into sturdy stems while keeping the 5'-AUG start open for cells to read. All codon designs here are computer estimates that still need lab tests."
                    />
                  </div>
                </div>

                <div className="mobile-only-block">
                  <HeroDiagramMobile />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Interactive mRNA Workbench */}
        <section id="try-it" className="workbench-section">
          <div className="container">
            <div className="workbench-top-row">
              <div className="section-heading-stack">
                <div className="heading-with-tip">
                  <h2 className="section-title">Try an mRNA sequence</h2>
                  <InfoTooltip
                    ariaLabel="About the mRNA sequence workbench"
                    align="left"
                    content="Uses exact Turner-2004 RNA folding math at 24°C, 37°C, and 50°C. Presets show four non-pathogen proteins, and pasted sequences fold live in your browser."
                  />
                </div>
                <p className="section-intro">
                  Pick a real non-pathogen protein below, or paste your own RNA letters (A, C, G, U).
                </p>
              </div>

              <div className="mode-switch desktop-mode-switch" role="tablist" aria-label="Workbench mode">
                <button
                  type="button"
                  role="tab"
                  aria-selected={workbenchMode === 'score'}
                  className={`mode-tab${workbenchMode === 'score' ? ' active' : ''}`}
                  onClick={() => setWorkbenchMode('score')}
                >
                  Score mRNA stability
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={workbenchMode === 'design'}
                  className={`mode-tab${workbenchMode === 'design' ? ' active' : ''}`}
                  onClick={() => {
                    setWorkbenchMode('design');
                    setIsCustomMode(false);
                  }}
                >
                  Design stable codons
                </button>
              </div>
            </div>

            {/* 4 Verified Therapeutic Presets (Single-Row Aligned Name + Mono Length) */}
            <div className="preset-grid" role="group" aria-label="Select therapeutic mRNA preset">
              {THERAPEUTIC_PRESETS.map((preset) => {
                const isActive = !isCustomMode && activeTargetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`preset-card${isActive ? ' active' : ''}`}
                    onClick={() => handleSelectPreset(preset.id)}
                  >
                    <span className="preset-name-full">{preset.name}</span>
                    <span className="preset-name-short">{preset.shortName}</span>
                    <span className="preset-len mono">{preset.lengthNt.toLocaleString()} nt</span>
                  </button>
                );
              })}
            </div>

            {/* Mobile Mode Switch below presets */}
            <div className="mode-switch mobile-mode-switch" role="tablist" aria-label="Workbench mode">
              <button
                type="button"
                role="tab"
                aria-selected={workbenchMode === 'score'}
                className={`mode-tab${workbenchMode === 'score' ? ' active' : ''}`}
                onClick={() => setWorkbenchMode('score')}
              >
                Score mRNA stability
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={workbenchMode === 'design'}
                className={`mode-tab${workbenchMode === 'design' ? ' active' : ''}`}
                onClick={() => {
                  setWorkbenchMode('design');
                  setIsCustomMode(false);
                }}
              >
                Design stable codons
              </button>
            </div>

            {/* Mode 1: Score mRNA stability */}
            {workbenchMode === 'score' && (
              <>
                {/* Sequence Input Bar */}
                <div className="seq-bar">
                  <div className="seq-bar-field">
                    <span className="seq-badge mono">5&apos;→3&apos;</span>
                    <span className="seq-excerpt mono" title={activeSequence}>
                      {activeSequence.slice(0, 78)}…
                    </span>
                  </div>

                  <div className="seq-bar-actions">
                    <button
                      type="button"
                      className={`secondary-btn${isCustomMode ? ' active' : ''}`}
                      onClick={handleTogglePaste}
                    >
                      {isCustomMode ? 'Use preset' : 'Paste RNA'}
                    </button>
                    <button
                      type="button"
                      className="primary-btn scan-btn"
                      onClick={handleToggleScan}
                    >
                      <span className="desktop-only-inline">
                        {showUnfoldingScan
                          ? 'Hide strand map'
                          : `Scan all ${activeLengthNt.toLocaleString()} bases →`}
                      </span>
                      <span className="mobile-only-inline">
                        {showUnfoldingScan ? 'Hide scan' : 'Scan all →'}
                      </span>
                    </button>
                  </div>
                </div>

                {/* Custom RNA Live Folding Input Drawer */}
                {isCustomMode && (
                  <div className="custom-rna-box">
                    <div className="custom-rna-header">
                      <span className="plate-title">Paste RNA or FASTA sequence (A, C, G, U / T)</span>
                      <span className="custom-rna-status mono">
                        {customEval.scored
                          ? `${customEval.scored.lengthNt} nt · GC ${customEval.scored.stats.gcPct.toFixed(1)}% · U ${customEval.scored.stats.uPct.toFixed(1)}%`
                          : 'Waiting for valid RNA'}
                      </span>
                    </div>
                    <textarea
                      className="custom-rna-textarea mono"
                      value={customInput}
                      onChange={(e) => setCustomInput(e.target.value)}
                      spellCheck={false}
                      aria-label="Custom RNA sequence input"
                    />
                    {customEval.error && <div className="inline-error">{customEval.error}</div>}
                  </div>
                )}

                {/* Upgraded 2-Layer Structural RNA Stem-Loop & Per-Base Protection Engraving */}
                <FoldingProtectionPlate
                  targetLabel={activeLabel}
                  sequence={activeSequence}
                  mfeStructure={activeMfeStructure}
                  p37={activeWindowSeries.p37}
                  p50={activeWindowSeries.p50}
                  caiP37={activeCaiP37}
                  aup37Pct={activeScorecard.aup37Pct}
                  baselineAup37Pct={activeScorecard.baselineAup37Pct}
                  selectedNt={Math.min(activeWindowSeries.p37.length, Math.max(1, focusNt))}
                  onSelectNt={(nt1) => setFocusNt(nt1)}
                />

                {/* Zero-Microtext 4-Column Scorecard */}
                <ScorecardStrip metrics={activeScorecard} />
              </>
            )}

            {/* Mode 2: Design stable codons */}
            {workbenchMode === 'design' && (
              <>
                <CodonDesignerPanel
                  activeTargetId={activeTargetId}
                  onSelectTarget={handleSelectPreset}
                  goal={designGoal}
                  onChangeGoal={setDesignGoal}
                />

                <div className="design-scan-bar">
                  <button type="button" className="secondary-btn design-scan-btn" onClick={handleToggleScan}>
                    {showUnfoldingScan
                      ? 'Hide heat map across temperatures'
                      : `See base-by-base heat map (${activePreset.shortName}) →`}
                  </button>
                </div>
              </>
            )}

            {/* Full Strand Vulnerability Scan (24°C / 37°C / 50°C + 7-State Map + Base Inspector) */}
            {showUnfoldingScan && (
              <FullStrandUnfoldingMap
                targetLabel={activeLabel}
                sequence={activeSequence}
                lengthNt={activeLengthNt}
                windowSeries={activeWindowSeries}
                fullBinnedSeries={usingCustom ? null : presetProfiles.fullBinnedSeries}
                focusNt={Math.min(activeWindowSeries.p37.length, Math.max(1, focusNt))}
                onSelectNt={(nt1) => setFocusNt(nt1)}
              />
            )}
          </div>
        </section>

        {/* Verified Experimental Benchmarks */}
        <BenchmarksSection
          activeTargetId={activeTargetId}
          onSelectTarget={(id) => {
            handleSelectPreset(id);
            setActiveNav('try');
          }}
        />

        {/* Rust & Python SDK Terminal */}
        <SdkTerminalSection activeSequence={activeSequence} />

        {/* Quiet Title-Only Glossary Drawer & Centered ants-bench Footer */}
        <GlossaryAndFooter />
      </main>
    </div>
  );
}
