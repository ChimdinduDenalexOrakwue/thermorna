/** Option A · Stem-Loop Hairpin engraving mark (DESIGN_SPEC.md §2) */
export function ThermoRnaEmblem() {
  return (
    <svg
      className="brand-emblem"
      width="26"
      height="26"
      viewBox="0 0 44 44"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M4 9.5V4H9.5M34.5 4H40V9.5M40 34.5V40H34.5M9.5 40H4V34.5"
        stroke="#9AA3B0"
        strokeWidth="1.15"
        strokeLinecap="square"
      />
      <path
        d="M9.5 31.5H15.5V16.2C15.5 9.6 28.5 9.6 28.5 16.2V31.5H34.5"
        stroke="#14181F"
        strokeWidth="2.15"
        strokeLinecap="square"
      />
      <line
        x1="9.5"
        y1="31.5"
        x2="14.5"
        y2="31.5"
        stroke="#2457C5"
        strokeWidth="2.3"
        strokeLinecap="square"
      />
      <polygon points="9.2,29.3 7.2,31.5 9.2,33.7 11.2,31.5" fill="#2457C5" />
      <path
        d="M16.5 17.8H27.5M16.5 21.8H27.5M16.5 29.8H27.5"
        stroke="#16735B"
        strokeWidth="1.85"
        strokeLinecap="square"
      />
      <path
        d="M16.5 25.8H27.5"
        stroke="#14181F"
        strokeWidth="1.7"
        strokeLinecap="square"
      />
      <polygon points="22,8.7 24,10.7 22,12.7 20,10.7" fill="#C84B31" />
    </svg>
  );
}

export function GitHubIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M12 1.5C6.2 1.5 1.5 6.2 1.5 12c0 4.64 3.01 8.57 7.18 9.96.52.1.72-.23.72-.5 0-.25-.01-1.08-.01-1.96-2.92.64-3.54-1.24-3.54-1.24-.48-1.21-1.17-1.53-1.17-1.53-.96-.65.07-.64.07-.64 1.06.08 1.62 1.09 1.62 1.09.94 1.61 2.47 1.15 3.07.88.09-.68.37-1.15.67-1.41-2.33-.27-4.78-1.17-4.78-5.19 0-1.15.41-2.08 1.08-2.82-.11-.26-.47-1.34.1-2.79 0 0 .88-.28 2.89 1.08a10.05 10.05 0 0 1 5.26 0c2-1.36 2.88-1.08 2.88-1.08.58 1.45.22 2.53.11 2.79.67.74 1.08 1.67 1.08 2.82 0 4.03-2.46 4.92-4.8 5.18.38.33.72.97.72 1.96 0 1.42-.01 2.56-.01 2.91 0 .28.19.61.73.5A10.51 10.51 0 0 0 22.5 12c0-5.8-4.7-10.5-10.5-10.5Z" />
    </svg>
  );
}

export function XLogoIcon() {
  return (
    <svg width="13.5" height="13.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231 5.45-6.231Zm-1.161 17.52h1.833L7.084 4.126H5.117L17.083 19.77Z" />
    </svg>
  );
}

export function InfoIcon() {
  return (
    <svg className="info-svg" width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" stroke="currentColor" strokeWidth="1.35" />
      <line x1="8" y1="7.2" x2="8" y2="11.2" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
      <circle cx="8" cy="4.8" r="0.65" fill="currentColor" />
    </svg>
  );
}

/** Shared Clipboard Copy SVG Icon (DESIGN_SPEC.md §3 — 14x14px) */
export function ClipboardIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="5.2" y="5.2" width="8.3" height="8.3" rx="1.2" stroke="currentColor" strokeWidth="1.3" />
      <path
        d="M10.8 5.2V3.6C10.8 2.94 10.26 2.4 9.6 2.4H3.6C2.94 2.4 2.4 2.94 2.4 3.6V9.6C2.4 10.26 2.94 10.8 3.6 10.8H5.2"
        stroke="currentColor"
        strokeWidth="1.3"
      />
    </svg>
  );
}

export function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M3.2 8.4L6.4 11.6L12.8 4.8" stroke="#81C9A8" strokeWidth="1.6" strokeLinecap="square" />
    </svg>
  );
}

export function DocIcon({ color = 'currentColor' }: { color?: string }) {
  return (
    <svg width="14.5" height="14.5" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="2.5" y="1.75" width="11" height="12.5" rx="1" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="5.5" x2="11" y2="5.5" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="8.2" x2="11" y2="8.2" stroke={color} strokeWidth="1.2" />
      <line x1="5" y1="10.9" x2="9" y2="10.9" stroke={color} strokeWidth="1.2" />
    </svg>
  );
}

export function BookIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M2 3.2C3.8 2.6 6 2.8 8 4C10 2.8 12.2 2.6 14 3.2V12.8C12.2 12.2 10 12.4 8 13.5C6 12.4 3.8 12.2 2 12.8V3.2Z"
        stroke="#646E7D"
        strokeWidth="1.2"
      />
      <line x1="8" y1="4" x2="8" y2="13.5" stroke="#646E7D" strokeWidth="1.2" />
    </svg>
  );
}

/**
 * 2-Stage Hero Scientific Engraving (624 × 240px, DESIGN_SPEC.md §4.2):
 * Stage 01: Vulnerable single-stranded RNA loop attacked by H2O·Mg2+ with backbone snap marker.
 * Connector: Squared Pareto badge + horizontal arrow.
 * Stage 02: ThermoRNA Pareto — open cobalt 5' AUG ribosome glide + shielded pine G-C stems deflecting water at 50°C.
 */
export function HeroDiagramDesktop() {
  const loopBases: Array<[number, number, string, boolean]> = [
    [52, 166, 'C', false],
    [66, 152, 'A', false],
    [76, 132, 'U', true],
    [88, 108, 'A', true],
    [110, 91, 'U', true],
    [136, 86, 'A', true],
    [160, 95, 'U', true],
    [175, 117, 'C', false],
    [186, 144, 'G', false],
    [206, 162, 'A', false],
  ];

  return (
    <svg
      viewBox="0 0 624 240"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Two-stage scientific diagram comparing a vulnerable single-stranded RNA loop snapping under water and magnesium ions against a ThermoRNA trade-off frontier design with an open cobalt 5-prime AUG ribosome runway and paired pine G-C stems holding up to 50 degrees Celsius"
    >
      {/* Stage 01: Vulnerable Loop (#FAF0ED) */}
      <rect x="0.5" y="0.5" width="256" height="239" rx="4" fill="#FAF0ED" stroke="#E9D1C9" />
      <text
        x="16"
        y="24"
        fill="#A63923"
        fontSize="9.8"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="IBM Plex Mono, monospace"
      >
        01 · VULNERABLE LOOP
      </text>

      {/* Thermal vibration ghost arc showing loop fraying */}
      <path
        d="M22 172 C56 172, 64 78, 128 74 C188 70, 188 164, 236 168"
        stroke="#C84B31"
        strokeOpacity="0.28"
        strokeWidth="1.25"
        strokeDasharray="3 3"
        fill="none"
      />

      {/* Main floppy single-stranded RNA backbone (broken at cleavage site) */}
      <path
        d="M20 169 C46 169, 58 162, 70 144 C82 124, 88 94, 122 87"
        stroke="#14181F"
        strokeWidth="2.2"
        fill="none"
        strokeLinecap="square"
      />
      <path
        d="M144 88 C166 93, 174 114, 182 138 C190 160, 206 167, 238 167"
        stroke="#14181F"
        strokeWidth="2.2"
        fill="none"
        strokeLinecap="square"
      />

      {/* Cleavage gap highlight + jagged snap */}
      <line x1="125" y1="87" x2="141" y2="88" stroke="#C84B31" strokeWidth="1.6" strokeDasharray="2 2.5" />
      <path
        d="M127 77 L133 87 L129 94 L137 102"
        stroke="#C84B31"
        strokeWidth="1.9"
        fill="none"
        strokeLinejoin="miter"
      />

      {/* Base beads along vulnerable loop */}
      {loopBases.map(([cx, cy, , exposed], idx) => (
        <circle
          key={idx}
          cx={cx}
          cy={cy}
          r={exposed ? 4.3 : 3.1}
          fill={exposed ? '#C84B31' : '#646E7D'}
          stroke="#FAF0ED"
          strokeWidth="1.1"
        />
      ))}

      {/* H2O · Mg2+ attack droplet + vector arrow */}
      <path
        d="M133 43 C133 43, 140 53, 140 58 C140 62, 136.8 65, 133 65 C129.2 65, 126 62, 126 58 C126 53, 133 43, 133 43 Z"
        fill="#FFFFFF"
        stroke="#C84B31"
        strokeWidth="1.35"
      />
      <circle cx="133" cy="58.5" r="2.2" fill="#C84B31" />
      <line x1="133" y1="66.5" x2="133" y2="78" stroke="#A63923" strokeWidth="1.35" />
      <path d="M129.8 74.5 L133 78.8 L136.2 74.5" stroke="#A63923" strokeWidth="1.35" fill="none" />

      <text
        x="148"
        y="55"
        fill="#A63923"
        fontSize="10"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        H₂O·Mg²⁺
      </text>
      <text
        x="148"
        y="68"
        fill="#7A3222"
        fontSize="9.2"
        fontFamily="Instrument Sans, sans-serif"
      >
        backbone snap
      </text>

      {/* Weak dashed unpaired interior space */}
      <rect x="94" y="126" width="76" height="22" rx="2" fill="#FFFFFF" fillOpacity="0.8" stroke="#E5C4B9" />
      <text
        x="132"
        y="140.5"
        textAnchor="middle"
        fill="#A63923"
        fontSize="9.5"
        fontWeight="500"
        fontFamily="IBM Plex Mono, monospace"
      >
        2&apos;-OH exposed
      </text>

      {/* 5' and 3' ticks */}
      <text x="18" y="184" fill="#646E7D" fontSize="9" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        5&apos;
      </text>
      <text x="231" y="184" fill="#646E7D" fontSize="9" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3&apos;
      </text>

      {/* Single concise bottom caption */}
      <text x="16" y="220" fill="#47505E" fontSize="11" fontWeight="500" fontFamily="Instrument Sans, sans-serif">
        Unpaired loops fray at 37–50°C
      </text>

      {/* Center Transition Connector */}
      <rect x="266" y="84" width="92" height="32" rx="2" fill="#FFFFFF" stroke="#16735B" strokeWidth="1.25" />
      <text
        x="312"
        y="97.5"
        textAnchor="middle"
        fill="#16735B"
        fontSize="10"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        Trade-off
      </text>
      <text
        x="312"
        y="109.5"
        textAnchor="middle"
        fill="#16735B"
        fontSize="10"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        frontier
      </text>
      <line x1="266" y1="128" x2="352" y2="128" stroke="#47505E" strokeWidth="1.45" />
      <path d="M347 123.5 L354 128 L347 132.5" stroke="#47505E" strokeWidth="1.45" fill="none" />

      {/* Stage 02: ThermoRNA Design (#EBF6F2) */}
      <rect x="367.5" y="0.5" width="256" height="239" rx="4" fill="#EBF6F2" stroke="#C5E2D7" />
      <text
        x="384"
        y="24"
        fill="#16735B"
        fontSize="9.8"
        fontWeight="600"
        letterSpacing="0.06em"
        fontFamily="IBM Plex Mono, monospace"
      >
        02 · THERMORNA DESIGN
      </text>

      {/* Open cobalt 5' AUG ribosome runway */}
      <rect x="383" y="156" width="68" height="22" fill="#2457C5" fillOpacity="0.11" />
      <line x1="383" y1="167" x2="451" y2="167" stroke="#2457C5" strokeWidth="2.8" strokeLinecap="square" />
      <polygon points="384,163.5 380,167 384,170.5 388,167" fill="#2457C5" />

      {/* Gliding ribosome dome (large + small subunit architectural silhouette) */}
      <path
        d="M394 162 C394 147, 412 141, 424 147 C432 151, 434 157, 434 162 Z"
        fill="#2457C5"
        fillOpacity="0.18"
        stroke="#2457C5"
        strokeWidth="1.35"
      />
      <path
        d="M398 172 C398 179, 410 182, 422 179 C428 177.5, 431 175, 431 172 Z"
        fill="#2457C5"
        fillOpacity="0.12"
        stroke="#2457C5"
        strokeWidth="1.15"
      />
      {/* Ribosome glide arrow */}
      <line x1="402" y1="136" x2="432" y2="136" stroke="#2457C5" strokeWidth="1.3" />
      <path d="M428 133 L433 136 L428 139" stroke="#2457C5" strokeWidth="1.3" fill="none" />
      <text
        x="417"
        y="128"
        textAnchor="middle"
        fill="#2457C5"
        fontSize="9.2"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        5&apos; AUG open
      </text>

      {/* Shielded double-stranded G-C stem 1 */}
      <path
        d="M451 167 L466 167 L466 86 C466 67, 502 67, 502 86 L502 167 L522 167"
        stroke="#14181F"
        strokeWidth="2.1"
        fill="none"
        strokeLinecap="square"
      />
      {[92, 104, 116, 128, 140, 152, 162].map((y, idx) => (
        <line
          key={`s1-${y}`}
          x1="468"
          y1={y}
          x2="500"
          y2={y}
          stroke={idx % 3 === 1 ? '#14181F' : '#16735B'}
          strokeWidth={idx % 3 === 1 ? '1.6' : '2.1'}
        />
      ))}
      <circle cx="484" cy="72" r="2.6" fill="#16735B" />

      {/* Shielded double-stranded G-C stem 2 (reinforced 50°C stem) */}
      <path
        d="M522 167 L532 167 L532 72 C532 53, 568 53, 568 72 L568 167 L606 167"
        stroke="#14181F"
        strokeWidth="2.1"
        fill="none"
        strokeLinecap="square"
      />
      {[78, 90, 102, 114, 126, 138, 150, 162].map((y, idx) => (
        <line
          key={`s2-${y}`}
          x1="534"
          y1={y}
          x2="566"
          y2={y}
          stroke={idx % 3 === 2 ? '#14181F' : '#16735B'}
          strokeWidth={idx % 3 === 2 ? '1.6' : '2.1'}
        />
      ))}
      <circle cx="550" cy="58" r="2.6" fill="#16735B" />

      {/* Deflected H2O droplet bouncing off 50°C G-C stem */}
      <path
        d="M594 56 C594 56, 600 64, 600 68 C600 71.2, 597.3 73.5, 594 73.5 C590.7 73.5, 588 71.2, 588 68 C588 64, 594 56, 594 56 Z"
        fill="#FFFFFF"
        stroke="#52A58C"
        strokeWidth="1.25"
      />
      <path
        d="M585 72 Q575 78 584 86"
        stroke="#16735B"
        strokeWidth="1.25"
        fill="none"
      />
      <path d="M580.5 85.5 L585 87 L584 82" stroke="#16735B" strokeWidth="1.2" fill="none" />
      <text
        x="593"
        y="48"
        textAnchor="middle"
        fill="#16735B"
        fontSize="8.8"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        50°C
      </text>

      {/* G-C shield label */}
      <text
        x="516"
        y="186"
        textAnchor="middle"
        fill="#16735B"
        fontSize="9.2"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        G–C shielded stems
      </text>

      {/* Single concise bottom caption */}
      <text x="384" y="220" fill="#47505E" fontSize="11" fontWeight="500" fontFamily="Instrument Sans, sans-serif">
        Paired G–C stems hold fold up to 50°C
      </text>
    </svg>
  );
}

/** Condensed Mobile Hero SVG (350 × 138px, DESIGN_SPEC.md §4.2) */
export function HeroDiagramMobile() {
  return (
    <svg
      viewBox="0 0 350 138"
      width="100%"
      style={{ display: 'block' }}
      role="img"
      aria-label="Vulnerable single-stranded RNA loop fraying under water compared to ThermoRNA shielded G-C stems with an open 5-prime AUG gate"
    >
      {/* Left: Vulnerable Loop */}
      <rect x="0.5" y="0.5" width="144" height="137" rx="4" fill="#FAF0ED" stroke="#E9D1C9" />
      <text
        x="10"
        y="19"
        fill="#A63923"
        fontSize="8.4"
        fontWeight="600"
        letterSpacing="0.05em"
        fontFamily="IBM Plex Mono, monospace"
      >
        01 · VULNERABLE
      </text>

      <path
        d="M12 96 C32 96, 36 48, 66 48"
        stroke="#14181F"
        strokeWidth="1.9"
        fill="none"
      />
      <path
        d="M80 49 C104 52, 108 94, 134 95"
        stroke="#14181F"
        strokeWidth="1.9"
        fill="none"
      />
      <path d="M69 41 L74 49 L71 54 L77 60" stroke="#C84B31" strokeWidth="1.6" fill="none" />
      {[
        [44, 70],
        [56, 52],
        [92, 54],
        [104, 72],
      ].map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r="3" fill="#C84B31" />
      ))}
      <text x="90" y="39" fill="#A63923" fontSize="8.2" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        H₂O·Mg²⁺
      </text>
      <text x="10" y="123" fill="#47505E" fontSize="9.2" fontWeight="500" fontFamily="Instrument Sans, sans-serif">
        Loops fray at 37–50°C
      </text>

      {/* Center Trade-off Frontier Arrow */}
      <rect x="148" y="42" width="54" height="25" rx="2" fill="#FFFFFF" stroke="#16735B" strokeWidth="1.1" />
      <text
        x="175"
        y="52.8"
        textAnchor="middle"
        fill="#16735B"
        fontSize="7.4"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        Trade-off
      </text>
      <text
        x="175"
        y="62.2"
        textAnchor="middle"
        fill="#16735B"
        fontSize="7.4"
        fontWeight="600"
        fontFamily="IBM Plex Mono, monospace"
      >
        frontier
      </text>
      <line x1="152" y1="76" x2="196" y2="76" stroke="#47505E" strokeWidth="1.25" />
      <path d="M192 72.8 L197.2 76 L192 79.2" stroke="#47505E" strokeWidth="1.25" fill="none" />

      {/* Right: ThermoRNA Pareto */}
      <rect x="205.5" y="0.5" width="144" height="137" rx="4" fill="#EBF6F2" stroke="#C5E2D7" />
      <text
        x="215"
        y="19"
        fill="#16735B"
        fontSize="8.4"
        fontWeight="600"
        letterSpacing="0.05em"
        fontFamily="IBM Plex Mono, monospace"
      >
        02 · THERMORNA
      </text>

      {/* Open 5' AUG */}
      <line x1="215" y1="95" x2="250" y2="95" stroke="#2457C5" strokeWidth="2.4" />
      <path
        d="M220 91 C220 82, 232 78, 240 82 C244 85, 246 88, 246 91 Z"
        fill="#2457C5"
        fillOpacity="0.2"
        stroke="#2457C5"
        strokeWidth="1.1"
      />
      <text x="216" y="72" fill="#2457C5" fontSize="8" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        5&apos; AUG
      </text>

      {/* Two G-C stems */}
      <path
        d="M250 95 L260 95 L260 47 C260 35, 282 35, 282 47 L282 95 L296 95 L296 40 C296 28, 318 28, 318 40 L318 95 L339 95"
        stroke="#14181F"
        strokeWidth="1.8"
        fill="none"
      />
      {[52, 62, 72, 82, 90].map((y) => (
        <line key={`m1-${y}`} x1="262" y1={y} x2="280" y2={y} stroke="#16735B" strokeWidth="1.8" />
      ))}
      {[46, 56, 66, 76, 86, 91].map((y) => (
        <line key={`m2-${y}`} x1="298" y1={y} x2="316" y2={y} stroke="#16735B" strokeWidth="1.8" />
      ))}
      <text x="326" y="45" fill="#16735B" fontSize="7.8" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        50°C
      </text>
      <text x="215" y="123" fill="#47505E" fontSize="9.2" fontWeight="500" fontFamily="Instrument Sans, sans-serif">
        G–C stems hold to 50°C
      </text>
    </svg>
  );
}
