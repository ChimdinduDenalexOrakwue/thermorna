import { useState } from 'react';
import { GLOSSARY_ITEMS, TECHNICAL_DETAILS } from '../data/verifiedData.ts';
import { BookIcon, DocIcon, GitHubIcon, XLogoIcon } from './Icons.tsx';
import { FooterSuiteNav } from './ProjectSwitcher.tsx';

export const PAPER_URL = 'https://doi.org/10.5281/zenodo.24733469';

export function GlossaryAndFooter() {
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [techOpen, setTechOpen] = useState(false);

  return (
    <>
      {/* Quiet Collapsible Drawers */}
      <section className="drawers-section">
        <div className="container">
          <div className="drawer-row">
            <button
              type="button"
              className="drawer-trigger"
              aria-expanded={glossaryOpen}
              onClick={() => setGlossaryOpen((v) => !v)}
            >
              <span className="drawer-title-wrap">
                <BookIcon />
                <span className="drawer-title">Glossary</span>
              </span>
              <span className="drawer-icon">{glossaryOpen ? '−' : '+'}</span>
            </button>

            {glossaryOpen && (
              <div className="drawer-body">
                <div className="glossary-grid">
                  {GLOSSARY_ITEMS.map((item) => (
                    <div key={item.term}>
                      <div className="glossary-term">{item.term}</div>
                      <div className="glossary-def">{item.definition}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="drawer-row">
            <button
              type="button"
              className="drawer-trigger"
              aria-expanded={techOpen}
              onClick={() => setTechOpen((v) => !v)}
            >
              <span className="drawer-title-wrap">
                <DocIcon color="#646E7D" />
                <span className="drawer-title">Methods</span>
              </span>
              <span className="drawer-icon">{techOpen ? '−' : '+'}</span>
            </button>

            {techOpen && (
              <div className="drawer-body">
                <div className="glossary-grid">
                  {TECHNICAL_DETAILS.map((item) => (
                    <div key={item.term}>
                      <div className="glossary-term">{item.term}</div>
                      <div className="glossary-def">{item.definition}</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Centered ants-bench-style Footer */}
      <footer className="site-footer">
        <div className="container">
          <FooterSuiteNav currentId="thermorna" />
          <div className="footer-ants-row">
            <a
              href={PAPER_URL}
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
            >
              <DocIcon />
              <span>Paper</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href="https://github.com/ChimdinduDenalexOrakwue/thermorna"
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
            >
              <GitHubIcon />
              <span>GitHub</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href="https://thermoidp.com"
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
            >
              <span>ThermoIDP</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href="https://thermoab.dev"
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
            >
              <span>ThermoAb</span>
            </a>
            <span className="footer-vrule" aria-hidden="true" />
            <a
              href="https://x.com/denalexorakwue"
              target="_blank"
              rel="noreferrer"
              className="footer-icon-link"
            >
              <XLogoIcon />
              <span>Denalex Orakwue</span>
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
