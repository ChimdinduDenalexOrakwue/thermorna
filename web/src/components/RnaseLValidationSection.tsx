import { useState } from 'react';
import {
  LOOP_CLEAVAGE_METRICS,
  SECTION_TOOLTIPS,
  STEM_STRATIFICATION_VIEWS,
  type StemStratificationView,
} from '../data/rnaseLValidationData.ts';
import { InfoTooltip } from './InfoTooltip.tsx';

export function RnaseLValidationSection() {
  const [activeStratId, setActiveStratId] = useState<StemStratificationView['id']>('all');
  const activeStrat =
    STEM_STRATIFICATION_VIEWS.find((v) => v.id === activeStratId) ?? STEM_STRATIFICATION_VIEWS[0];

  return (
    <section id="validation" className="band-section">
      <div className="container">
        <div className="section-header-row">
          <div className="heading-with-tip">
            <h2 className="section-title">Real-cell check</h2>
            <InfoTooltip
              ariaLabel="About this real-cell RNA check"
              align="left"
              title={SECTION_TOOLTIPS.headingTitle}
              content={SECTION_TOOLTIPS.heading}
            />
          </div>

          <span className="parity-badge mono">Human cell cuts</span>
        </div>

        {/* Simultaneous Side-by-Side Plates: Exposed-Loop Dual Bar Chart + Zipper Table */}
        <div className="bench-grid">
          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Exposed-loop scores</span>
                <InfoTooltip
                  ariaLabel="About exposed-loop score comparison"
                  align="left"
                  title={SECTION_TOOLTIPS.leftPlateTitle}
                  content={SECTION_TOOLTIPS.leftPlate}
                />
              </div>
              <span className="bench-headline-tag tone-pine mono">Real cuts vs. controls</span>
            </div>

            <div className="rnase-legend-row">
              <span className="legend-item">
                <span className="legend-sq" style={{ background: '#16735B' }} />
                <span>Real cuts</span>
              </span>
              <span className="legend-item">
                <span className="legend-sq" style={{ background: '#C7C4B8' }} />
                <span>Controls</span>
              </span>
              <span className="legend-item">
                <span className="rnase-xbp-tick" aria-hidden="true" />
                <span>Reference</span>
              </span>
            </div>

            <div className="rnase-metric-list">
              {LOOP_CLEAVAGE_METRICS.map((m) => (
                <div key={m.id} className="rnase-metric-item">
                  <div className="rnase-metric-top">
                    <span className="rnase-metric-label-row">
                      <span className="rnase-metric-label">{m.label}</span>
                      <InfoTooltip
                        ariaLabel={`Technical details for ${m.label}`}
                        align="left"
                        title={m.tooltipTitle}
                        content={m.tooltip}
                      />
                    </span>
                  </div>
                  <div className="rnase-dual-bar-wrap">
                    <div className="rnase-dual-bars" aria-hidden="true">
                      <div className="rnase-bar-track">
                        <div
                          className="rnase-bar-fill fill-pine"
                          style={{ width: `${(m.realMean * 100).toFixed(1)}%` }}
                        />
                        <span
                          className="rnase-bar-marker"
                          style={{ left: `${(m.benchmarkValue * 100).toFixed(1)}%` }}
                          title={`Known example: ${m.benchmarkValue.toFixed(2)}`}
                        />
                      </div>
                      <div className="rnase-bar-track rnase-bar-track-ctrl">
                        <div
                          className="rnase-bar-fill fill-ctrl"
                          style={{ width: `${(m.ctrlMean * 100).toFixed(1)}%` }}
                        />
                      </div>
                    </div>
                    <span className="rnase-metric-nums mono">
                      <strong className="tone-ink">{m.realMean.toFixed(2)}</strong>
                      <span className="muted-num"> / {m.ctrlMean.toFixed(2)}</span>
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <div className="bench-table-foot rnase-foot-row">
              <span>Pattern confirmed across two independent labs.</span>
              <InfoTooltip
                ariaLabel="Two-lab replication details"
                align="right"
                title={SECTION_TOOLTIPS.labReplicationTitle}
                content={SECTION_TOOLTIPS.labReplication}
              />
            </div>
          </div>

          <div className="plate bench-card">
            <div className="bench-card-header">
              <div className="bench-card-title">
                <span>Zipper near stitched ends</span>
                <InfoTooltip
                  ariaLabel="About zipper comparison and filter tabs"
                  align="right"
                  title={SECTION_TOOLTIPS.rightPlateTitle}
                  content={SECTION_TOOLTIPS.rightPlate}
                />
              </div>

              <div className="scope-switch rnase-scope-switch" role="tablist" aria-label="Filter stitched sites">
                {STEM_STRATIFICATION_VIEWS.map((view) => (
                  <button
                    key={view.id}
                    type="button"
                    role="tab"
                    aria-selected={activeStratId === view.id}
                    className={`scope-tab${activeStratId === view.id ? ' active' : ''}`}
                    onClick={() => setActiveStratId(view.id)}
                  >
                    {view.tabLabel}
                  </button>
                ))}
              </div>
            </div>

            <div className="table-scroll">
              <table className="compact-table rnase-compact-table">
                <thead>
                  <tr>
                    <th>Measure</th>
                    <th className="num">Stitched</th>
                    <th className="num hide-mobile-col">Control</th>
                    <th className="num">Difference</th>
                  </tr>
                </thead>
                <tbody>
                  {activeStrat.rows.map((row) => (
                    <tr
                      key={row.metric}
                      className={row.highlight ? 'rnase-row-highlight' : undefined}
                    >
                      <td className="rnase-cell-metric">
                        <span className="rnase-metric-label-row">
                          <span>{row.metric}</span>
                          <InfoTooltip
                            ariaLabel={`Technical details for ${row.metric}`}
                            align="left"
                            title={row.tooltipTitle}
                            content={row.tooltip}
                          />
                        </span>
                      </td>
                      <td className="num mono bold-num tone-ink">{row.realDisplay}</td>
                      <td className="num mono muted-num hide-mobile-col">{row.ctrlDisplay}</td>
                      <td className="num mono tone-pine bold-num">{row.effectDisplay}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="bench-table-foot rnase-foot-row">
              <span>{activeStrat.sampleNote}</span>
              <InfoTooltip
                ariaLabel="Benchmark calibration details"
                align="right"
                title={SECTION_TOOLTIPS.benchmarkFooterTitle}
                content={SECTION_TOOLTIPS.benchmarkFooter}
              />
            </div>
          </div>
        </div>

        {/* Full-Width Validation Figure Plate */}
        <div className="plate rnase-figure-plate">
          <div className="plate-header">
            <div className="plate-title-with-tip">
              <h3 className="plate-title">Human-cell cuts &amp; zippers</h3>
              <InfoTooltip
                ariaLabel="Figure axes and caveats"
                align="left"
                title={SECTION_TOOLTIPS.figureTitle}
                content={SECTION_TOOLTIPS.figure}
              />
            </div>
            <InfoTooltip
              triggerText="Caveats"
              ariaLabel="Takeaway and lab caveats"
              align="right"
              title={SECTION_TOOLTIPS.caveatsTitle}
              content={SECTION_TOOLTIPS.caveats}
            />
          </div>

          <div className="rnase-figure-frame">
            <img
              src="/conj26-rnasel-validation.png"
              alt="Human-cell validation chart: left bars show viral-defense mRNA cuts scoring higher on loop exposure than controls across two labs; right plot shows stitched sites clustering where folded RNA zippers hold loose ends together."
              className="rnase-figure-img"
            />
          </div>
        </div>
      </div>
    </section>
  );
}
