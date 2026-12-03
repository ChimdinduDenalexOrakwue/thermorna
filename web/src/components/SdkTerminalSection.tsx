import { useState, type ReactNode } from 'react';
import { CheckIcon, ClipboardIcon } from './Icons.tsx';
import { InfoTooltip } from './InfoTooltip.tsx';

type PkgManager = 'uv' | 'cargo' | 'pip';
type ConsoleTab = 'python' | 'rust' | 'cli';

interface InstallCmd {
  id: PkgManager;
  label: string;
  promptColor: string;
  cmd: string;
  renderCmd: () => ReactNode;
}

const INSTALL_COMMANDS: InstallCmd[] = [
  {
    id: 'uv',
    label: 'uv',
    promptColor: '#E07A5F',
    cmd: 'uv add thermorna',
    renderCmd: () => (
      <>
        uv add <span className="tok-str">thermorna</span>
      </>
    ),
  },
  {
    id: 'cargo',
    label: 'cargo',
    promptColor: '#81C9A8',
    cmd: 'cargo add --git https://github.com/ChimdinduDenalexOrakwue/thermorna',
    renderCmd: () => (
      <>
        cargo add --git{' '}
        <span className="tok-str">https://github.com/ChimdinduDenalexOrakwue/thermorna</span>
      </>
    ),
  },
  {
    id: 'pip',
    label: 'pip',
    promptColor: '#7D8899',
    cmd: 'pip install thermorna',
    renderCmd: () => (
      <>
        pip install <span className="tok-str">thermorna</span>
      </>
    ),
  },
];

interface SdkTerminalSectionProps {
  activeSequence: string;
}

export function SdkTerminalSection({ activeSequence }: SdkTerminalSectionProps) {
  const [pkgManager, setPkgManager] = useState<PkgManager>('uv');
  const [activeTab, setActiveTab] = useState<ConsoleTab>('python');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeInstall = INSTALL_COMMANDS.find((c) => c.id === pkgManager) ?? INSTALL_COMMANDS[0];
  const sampleSeq = `${activeSequence.slice(0, 27)}...`;

  const rawSnippets: Record<ConsoleTab, string> = {
    python: [
      `import thermorna_rs`,
      ``,
      `pf = thermorna_rs.fold_partition_py(seq, 50.0, 150)`,
      `suite = thermorna_rs.run_pareto_design_suite_py(protein_aa)`,
      `safe = [d for d in suite if d["max_homopolymer"] <= 4]`,
      `best = min(safe, key=lambda d: d["hyd_per_nt_50"])`,
      `print(best["label"], f"AUP50={best['aup_50']:.3f}")`,
    ].join('\n'),
    rust: [
      `use thermorna_rs::energy::EnergyParams;`,
      `use thermorna_rs::partition::fold_partition;`,
      `use thermorna_rs::designer::run_pareto_design_suite;`,
      ``,
      `let p50 = EnergyParams::at_temperature(50.0);`,
      `let pf = fold_partition(seq, &p50, 150, 1e-4, false);`,
      `let designs = run_pareto_design_suite(protein_aa, 150, 3);`,
    ].join('\n'),
    cli: [
      `# Fold an RNA strand at 50°C and print JSON loop scores`,
      `thermorna-cli "${sampleSeq}" 50.0 150`,
      ``,
      `# Run Rust tests and full verification checks`,
      `cargo test --release --no-default-features`,
      `python verify_thermorna.py`,
    ].join('\n'),
  };

  const copyText = (text: string, id: string) => {
    if (!navigator.clipboard?.writeText) return;
    navigator.clipboard
      .writeText(text)
      .then(() => {
        setCopiedId(id);
        window.setTimeout(() => setCopiedId((cur) => (cur === id ? null : cur)), 1500);
      })
      .catch(() => {});
  };

  return (
    <section id="sdk" className="band-section">
      <div className="container">
        <div className="sdk-grid">
          {/* Left: Heading + Single-Row Segmented [ uv | cargo | pip ] Dark Terminal */}
          <div>
            <div className="section-heading-stack" style={{ marginBottom: 18 }}>
              <div className="heading-with-tip">
                <h2 className="section-title">Use in Python or Rust</h2>
                <InfoTooltip
                  ariaLabel="About Python and Rust SDK"
                  align="left"
                  content="Safe Rust folding core (thermorna_rs, zero unsafe code) with fast Python bindings (PyO3) and a standalone command-line tool."
                />
              </div>
              <p className="section-intro">
                Run the exact same folding math and codon designer from your own code or terminal.
              </p>
            </div>

            <div className="terminal-box">
              <div className="terminal-chrome">
                <div className="terminal-chrome-left">
                  <span className="terminal-dots" aria-hidden="true">
                    <span className="terminal-dot" />
                    <span className="terminal-dot" />
                    <span className="terminal-dot" />
                  </span>
                  <span className="terminal-title mono">terminal</span>
                </div>

                <div className="terminal-switcher" role="tablist" aria-label="Package manager">
                  {INSTALL_COMMANDS.map((item) => {
                    const isActive = pkgManager === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        className={`terminal-switch-tab mono${isActive ? ' active' : ''}`}
                        onClick={() => setPkgManager(item.id)}
                      >
                        {item.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div
                className="terminal-row"
                role="tabpanel"
                aria-label={`${activeInstall.label} install command`}
              >
                <code className="terminal-cmd mono">
                  <span style={{ color: activeInstall.promptColor }}>$ </span>
                  {activeInstall.renderCmd()}
                </code>
                <button
                  type="button"
                  className="term-copy-btn"
                  aria-label="Copy install command"
                  title={copiedId === activeInstall.id ? 'Copied' : 'Copy'}
                  onClick={() => copyText(activeInstall.cmd, activeInstall.id)}
                >
                  {copiedId === activeInstall.id ? <CheckIcon /> : <ClipboardIcon />}
                </button>
              </div>
            </div>
          </div>

          {/* Right: Clean Code Console (fits cleanly at 1280px & 1440px without clipping) */}
          <div className="console-box">
            <div className="console-tabs-bar">
              <div className="console-tabs" role="tablist" aria-label="Code examples">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'python'}
                  className={`console-tab${activeTab === 'python' ? ' active' : ''}`}
                  onClick={() => setActiveTab('python')}
                >
                  Python
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'rust'}
                  className={`console-tab${activeTab === 'rust' ? ' active' : ''}`}
                  onClick={() => setActiveTab('rust')}
                >
                  Rust crate
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'cli'}
                  className={`console-tab${activeTab === 'cli' ? ' active' : ''}`}
                  onClick={() => setActiveTab('cli')}
                >
                  Command line
                </button>
              </div>

              <button
                type="button"
                className="console-copy-icon-btn"
                aria-label="Copy code snippet"
                title={copiedId === 'console' ? 'Copied' : 'Copy'}
                onClick={() => copyText(rawSnippets[activeTab], 'console')}
              >
                {copiedId === 'console' ? <CheckIcon /> : <ClipboardIcon />}
              </button>
            </div>

            <pre className="console-pre">
              {activeTab === 'python' && (
                <code>
                  <span className="tok-kw">import</span> thermorna_rs{'\n\n'}
                  pf = thermorna_rs.fold_partition_py(seq, 50.0, 150){'\n'}
                  suite = thermorna_rs.run_pareto_design_suite_py(protein_aa){'\n'}
                  safe = [d <span className="tok-kw">for</span> d{' '}
                  <span className="tok-kw">in</span> suite{' '}
                  <span className="tok-kw">if</span> d[
                  <span className="tok-str">&quot;max_homopolymer&quot;</span>] &lt;= 4]{'\n'}
                  best = min(safe, key=<span className="tok-kw">lambda</span> d: d[
                  <span className="tok-str">&quot;hyd_per_nt_50&quot;</span>]){'\n'}
                  print(best[<span className="tok-str">&quot;label&quot;</span>],{' '}
                  <span className="tok-str">f&quot;AUP50={'{best[\'aup_50\']:.3f}'}&quot;</span>)
                </code>
              )}

              {activeTab === 'rust' && (
                <code>
                  <span className="tok-kw">use</span> thermorna_rs::energy::EnergyParams;{'\n'}
                  <span className="tok-kw">use</span> thermorna_rs::partition::fold_partition;{'\n'}
                  <span className="tok-kw">use</span>{' '}
                  thermorna_rs::designer::run_pareto_design_suite;{'\n\n'}
                  <span className="tok-kw">let</span> p50 = EnergyParams::at_temperature(50.0);
                  {'\n'}
                  <span className="tok-kw">let</span> pf = fold_partition(seq, &amp;p50, 150,
                  1e-4, <span className="tok-kw">false</span>);{'\n'}
                  <span className="tok-kw">let</span> designs =
                  run_pareto_design_suite(protein_aa, 150, 3);
                </code>
              )}

              {activeTab === 'cli' && (
                <code>
                  <span className="tok-com">
                    # Fold an RNA strand at 50°C and print JSON loop scores
                  </span>
                  {'\n'}
                  thermorna-cli <span className="tok-str">&quot;{sampleSeq}&quot;</span> 50.0 150
                  {'\n\n'}
                  <span className="tok-com">
                    # Run Rust tests and full verification checks
                  </span>
                  {'\n'}
                  cargo test --release --no-default-features{'\n'}
                  python verify_thermorna.py
                </code>
              )}
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}
