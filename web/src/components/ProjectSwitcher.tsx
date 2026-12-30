import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export const RESEARCH_HUB_URL = 'https://denalex-computational-science.pages.dev/';

export type SuiteProjectId =
  | 'hub'
  | 'efficient-learning'
  | 'thermoab'
  | 'thermorna'
  | 'thermoidp'
  | 'openadmet'
  | 'bbb'
  | 'huntington'
  | 'qldpc'
  | 'electrolytes'
  | 'kernels'
  | 'combinatorics'
  | 'lefttosolve'
  | 'history-scripts';

export type ExplorerProjectId = Exclude<SuiteProjectId, 'hub' | 'history-scripts'>;

interface SuiteItem {
  id: SuiteProjectId;
  title: string;
  href: string;
  subtitle: string;
}

interface SuiteGroup {
  label: string;
  items: readonly SuiteItem[];
}

const SUITE_GROUPS: readonly SuiteGroup[] = [
  {
    label: 'Overall Hub',
    items: [
      {
        id: 'hub',
        title: 'All Research Hub',
        href: RESEARCH_HUB_URL,
        subtitle: 'All 12 tools, papers & videos',
      },
    ],
  },
  {
    label: 'Efficient AI',
    items: [
      {
        id: 'efficient-learning',
        title: 'Efficient Learning Lab',
        href: 'https://denalex-efficient-learning.pages.dev',
        subtitle: '5 faster, smaller AI papers',
      },
    ],
  },
  {
    label: 'Proteins & RNA',
    items: [
      {
        id: 'thermoab',
        title: 'ThermoAb',
        href: 'https://thermoab.dev',
        subtitle: 'Antibody stability and clumping physics',
      },
      {
        id: 'thermorna',
        title: 'ThermoRNA',
        href: 'https://thermorna.com',
        subtitle: 'RNA folding and loop protection',
      },
      {
        id: 'thermoidp',
        title: 'ThermoIDP',
        href: 'https://thermoidp.com',
        subtitle: 'Flexible proteins, droplets & tangles',
      },
    ],
  },
  {
    label: 'Drug Safety & Brain',
    items: [
      {
        id: 'openadmet',
        title: 'OpenADMET',
        href: 'https://openadmet-physics.pages.dev',
        subtitle: 'Drug safety and liver tests',
      },
      {
        id: 'bbb',
        title: 'Blood-Brain Barrier',
        href: 'https://bbb-kpuu.pages.dev',
        subtitle: 'How medicines enter brain tissue',
      },
      {
        id: 'huntington',
        title: "Huntington's DNA Kinetics",
        href: 'https://huntington-kinetics.pages.dev',
        subtitle: 'DNA repeat growth & proofs',
      },
    ],
  },
  {
    label: 'Quantum, Materials & Hardware',
    items: [
      {
        id: 'qldpc',
        title: 'Quantum Error Codes',
        href: 'https://qldpc-codes.pages.dev',
        subtitle: 'Two-layer quantum bit protection',
      },
      {
        id: 'electrolytes',
        title: 'Solid Battery Crystals',
        href: 'https://solid-electrolytes.pages.dev',
        subtitle: '305 sulfur-free lithium crystals',
      },
      {
        id: 'kernels',
        title: 'GPU Serving Kernels',
        href: 'https://exact-decode-kernels.pages.dev',
        subtitle: 'Memory-speed AI chip kernels',
      },
    ],
  },
  {
    label: 'Math & History',
    items: [
      {
        id: 'combinatorics',
        title: 'DNA Storage Bounds',
        href: 'https://combinatorial-certificates.pages.dev',
        subtitle: 'Proved limits for DNA storage',
      },
      {
        id: 'lefttosolve',
        title: 'LeftToSolve Math Proofs',
        href: 'https://open-math-agents.pages.dev',
        subtitle: '16 machine-checked Lean 4 proofs',
      },
      {
        id: 'history-scripts',
        title: 'History & Ancient Scripts',
        href: 'https://denalex-computational-science.pages.dev/#history-scripts',
        subtitle: '1520 cipher, khipus & Linear A',
      },
    ],
  },
];

const EXPLORER_LOOP: readonly { id: ExplorerProjectId; title: string; href: string }[] = [
  { id: 'efficient-learning', title: 'Efficient Learning Lab', href: 'https://denalex-efficient-learning.pages.dev' },
  { id: 'thermoab', title: 'ThermoAb', href: 'https://thermoab.dev' },
  { id: 'thermorna', title: 'ThermoRNA', href: 'https://thermorna.com' },
  { id: 'thermoidp', title: 'ThermoIDP', href: 'https://thermoidp.com' },
  { id: 'openadmet', title: 'OpenADMET', href: 'https://openadmet-physics.pages.dev' },
  { id: 'bbb', title: 'Blood-Brain Barrier', href: 'https://bbb-kpuu.pages.dev' },
  { id: 'huntington', title: "Huntington's DNA Kinetics", href: 'https://huntington-kinetics.pages.dev' },
  { id: 'qldpc', title: 'Quantum Error Codes', href: 'https://qldpc-codes.pages.dev' },
  { id: 'electrolytes', title: 'Solid Battery Crystals', href: 'https://solid-electrolytes.pages.dev' },
  { id: 'kernels', title: 'GPU Serving Kernels', href: 'https://exact-decode-kernels.pages.dev' },
  { id: 'combinatorics', title: 'DNA Storage Bounds', href: 'https://combinatorial-certificates.pages.dev' },
  { id: 'lefttosolve', title: 'LeftToSolve Math Proofs', href: 'https://open-math-agents.pages.dev' },
];

interface PanelGeometry {
  left: number;
  top: number;
  width: number;
  maxHeight: number;
}

interface ProjectSwitcherProps {
  currentId: SuiteProjectId;
  compact?: boolean;
}

export function ProjectSwitcher({ currentId, compact = false }: ProjectSwitcherProps) {
  const [open, setOpen] = useState(false);
  const [geom, setGeom] = useState<PanelGeometry | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const menuId = useId();

  useLayoutEffect(() => {
    if (!open) return;

    const updateGeometry = () => {
      const trigger = triggerRef.current;
      if (!trigger) return;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const rect = trigger.getBoundingClientRect();
      const width = Math.min(vw >= 640 ? 520 : 340, vw - 24);
      const left = Math.max(12, Math.min(rect.right - width, vw - width - 12));
      const top = Math.max(12, rect.bottom + 8);
      const maxHeight = Math.max(180, Math.min(540, vh - top - 16));
      setGeom({
        left: Math.round(left),
        top: Math.round(top),
        width: Math.round(width),
        maxHeight: Math.round(maxHeight),
      });
    };

    updateGeometry();
    window.addEventListener('scroll', updateGeometry, { passive: true });
    return () => {
      window.removeEventListener('scroll', updateGeometry);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        triggerRef.current?.contains(target) ||
        panelRef.current?.contains(target)
      ) {
        return;
      }
      setOpen(false);
    };

    const handleResize = () => {
      setOpen(false);
    };

    document.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('resize', handleResize);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('resize', handleResize);
    };
  }, [open]);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`project-switcher-btn${compact ? ' project-switcher-btn-compact' : ''}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((v) => !v)}
      >
        <span>Projects</span>
        <svg
          className={`project-switcher-chevron${open ? ' open' : ''}`}
          width="10"
          height="10"
          viewBox="0 0 12 12"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M2.5 4.25L6 7.75L9.5 4.25"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="square"
          />
        </svg>
      </button>

      {open &&
        geom &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={panelRef}
            id={menuId}
            role="menu"
            aria-label="Research projects"
            className="project-switcher-panel"
            style={{
              left: `${geom.left}px`,
              top: `${geom.top}px`,
              width: `${geom.width}px`,
              maxHeight: `${geom.maxHeight}px`,
            }}
          >
            <div className="project-switcher-groups">
              {SUITE_GROUPS.map((group) => (
                <div key={group.label} className="project-switcher-group">
                  <div className="project-switcher-group-label">{group.label}</div>
                  <div className="project-switcher-list">
                    {group.items.map((item) => {
                      const isCurrent = item.id === currentId;
                      return (
                        <a
                          key={item.id}
                          href={item.href}
                          role="menuitem"
                          aria-current={isCurrent ? 'page' : undefined}
                          className={`project-switcher-item${isCurrent ? ' is-current' : ''}`}
                          onClick={(e) => {
                            if (isCurrent) e.preventDefault();
                            setOpen(false);
                          }}
                        >
                          <span className="project-switcher-item-head">
                            <span className="project-switcher-item-title">{item.title}</span>
                            {isCurrent && (
                              <span className="project-switcher-current-badge">Current</span>
                            )}
                          </span>
                          <span className="project-switcher-item-sub">{item.subtitle}</span>
                        </a>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>,
          document.body,
        )}
    </>
  );
}

export function FooterSuiteNav({ currentId }: { currentId: ExplorerProjectId }) {
  const idx = EXPLORER_LOOP.findIndex((item) => item.id === currentId);
  const safeIdx = idx >= 0 ? idx : 0;
  const prev = EXPLORER_LOOP[(safeIdx - 1 + EXPLORER_LOOP.length) % EXPLORER_LOOP.length];
  const next = EXPLORER_LOOP[(safeIdx + 1) % EXPLORER_LOOP.length];

  return (
    <nav className="footer-suite-nav" aria-label="Research suite navigation">
      <a href={prev.href} className="footer-suite-link footer-suite-prev">
        <span className="footer-suite-kicker">
          <span aria-hidden="true">←</span> Prev project
        </span>
        <span className="footer-suite-title">{prev.title}</span>
      </a>

      <a href={RESEARCH_HUB_URL} className="footer-suite-hub">
        All Research Hub
      </a>

      <a href={next.href} className="footer-suite-link footer-suite-next">
        <span className="footer-suite-kicker">
          Next project <span aria-hidden="true">→</span>
        </span>
        <span className="footer-suite-title">{next.title}</span>
      </a>
    </nav>
  );
}
