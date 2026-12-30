// Verified real-cell RNA cleavage and religation validation data
// (human A549 cells under antiviral dsRNA stimulation across two independent labs).

export interface LoopCleavageMetric {
  id: string;
  label: string;
  tooltipTitle: string;
  tooltip: string;
  realMean: number;
  ctrlMean: number;
  benchmarkValue: number;
}

export interface StemStratificationRow {
  metric: string;
  tooltipTitle: string;
  tooltip: string;
  realDisplay: string;
  ctrlDisplay: string;
  effectDisplay: string;
  highlight?: boolean;
}

export interface StemStratificationView {
  id: 'all' | 'zero_mh' | 'high_access';
  tabLabel: string;
  sampleNote: string;
  rows: StemStratificationRow[];
}

export const RNASE_L_COHORT = {
  wtOnlyJunctions: 185,
  scoredJunctions: 184,
  distinctGenes: 95,
  matchedControlsTotal: 4416,
  koMockReads: 0,
  frameCheck: {
    mod0Count: 51,
    mod0Pct: 27.7,
    mod1Count: 76,
    mod1Pct: 41.3,
    mod2Count: 57,
    mod2Pct: 31.0,
    chi2P: '0.062',
  },
} as const;

export const SECTION_TOOLTIPS = {
  headingTitle: 'How cells cut and stitch mRNA',
  heading:
    'When human cells fight a virus, a defense enzyme (RNase L) cuts open mRNA loops. A repair enzyme (RTCB) sometimes stitches those broken ends back together. Without human-cell training, ThermoRNA predicts cuts across 184 sites in 95 genes and shows stitched ends are five times more likely to sit by a folded zipper.',
  scorecardCutTitle: 'Exposed cuts (no training)',
  scorecardCut:
    'Across 184 real viral-defense cuts, ThermoRNA scores cut spots at 0.60 on loop exposure versus 0.49 at matched uncut sites on the same human mRNAs. That confirms the enzyme prefers loose, open loops.',
  scorecardZipperTitle: 'Strong folded zipper nearby',
  scorecardZipper:
    'About 21% of stitched sites (38 of 184) have a strong nearby stem zipper matching the classic human XBP1 mRNA. Only 5% of equally open uncut controls (9 of 184) reach that level.',
  scorecardHoldTitle: 'Ends stay held after cutting',
  scorecardHold:
    'After cutting, 16% of stitched sites (30 of 184) hold their broken ends as tightly as the classic human XBP1 switch. Only 2% of matched uncut controls (4 of 184) hold that tightly.',
  scorecardFrameTitle: 'No protein-code preference',
  scorecardFrame:
    'Only 28% of deleted chunks are multiples of three letters (which would preserve the protein code), close to the 33% expected by chance. That points to accidental repair of nearby ends rather than an evolved genetic switch.',
  leftPlateTitle: 'Real cuts vs. uncut controls',
  leftPlate:
    'Compares average loop-openness scores at 184 verified cut sites against 4,416 matched uncut sites on the exact same human mRNAs. The red marker shows XBP1, a famous human mRNA that cells intentionally cut and stitch.',
  labReplicationTitle: 'Confirmed in two separate labs',
  labReplication:
    'Two independent human-cell studies (2019 and 2024) found 10.5× to 12.3× more stitched sites in normal cells than in cells missing the RNase L defense enzyme. None of the 184 verified sites appeared in enzyme-free control cells.',
  rightPlateTitle: 'Testing the nearby RNA zipper',
  rightPlate:
    'Compares stitched sites against uncut controls on the same mRNA with the exact same gap size and the same loop openness. Switch tabs to see that the zipper still holds with no extra matching letters at the break and inside wide-open loops.',
  benchmarkFooterTitle: 'Comparison with human XBP1',
  benchmarkFooter:
    'We use human XBP1, a classic mRNA that cells cut and stitch under stress, as our yardstick. Its zipper pairs about 6.1 bases nearby and holds the cut ends together at −10.6 kcal/mol.',
  figureTitle: 'How to read the two panels',
  figure:
    'Left: real cell cuts (green) score higher on loop exposure than uncut controls (gray) in both labs. Gold stars mark the XBP1 reference. Right: stitched sites (blue and orange) cluster toward stronger zippers (right) and tighter end holds (lower) than controls.',
  caveatsTitle: 'What this means (and limits)',
  caveats:
    'This looks like accidental repair, not a built-in switch. Cut sizes show no three-letter pattern and mostly hit common mRNAs whose stems hold broken ends close. Direct native-RNA reads confirmed 51% to 63% of repeat sites, while the rest in short-read data can be copying errors at tight stems. Inside open loops (115 sites), 20% still have a strong zipper.',
} as const;

export const LOOP_CLEAVAGE_METRICS: LoopCleavageMetric[] = [
  {
    id: 'reactivity',
    label: 'Chemical exposure',
    tooltipTitle: 'Predicted chemical exposure',
    tooltip:
      'Without seeing human cells in training, ThermoRNA gives real cut sites a 0.60 exposure score versus 0.49 at matched uncut sites. The classic XBP1 reference sits at 0.51.',
    realMean: 0.598,
    ctrlMean: 0.488,
    benchmarkValue: 0.511,
  },
  {
    id: 'a_theta',
    label: 'Openness score',
    tooltipTitle: 'Predicted loop openness',
    tooltip:
      "ThermoRNA's openness score averages 0.61 at real cut sites versus 0.54 at matched uncut sites on the same mRNAs. The XBP1 reference sits at 0.72.",
    realMean: 0.609,
    ctrlMean: 0.537,
    benchmarkValue: 0.724,
  },
  {
    id: 'p_unp',
    label: 'Unpaired at 37°C',
    tooltipTitle: 'Chance of staying unpaired at body heat',
    tooltip:
      'Standard folding physics at 37°C gives real cut sites a 56% chance of being unpaired, compared with 49% at matched uncut sites. The XBP1 reference is 84% unpaired.',
    realMean: 0.557,
    ctrlMean: 0.487,
    benchmarkValue: 0.841,
  },
  {
    id: 'deg_mg50',
    label: 'Warm break risk (50°C)',
    tooltipTitle: 'Predicted break risk at 50°C',
    tooltip:
      "Even the model's heat-stress break score picks out real enzyme cuts in living cells, scoring 0.60 versus 0.54 at matched uncut controls.",
    realMean: 0.599,
    ctrlMean: 0.54,
    benchmarkValue: 0.378,
  },
];

export const STEM_STRATIFICATION_VIEWS: StemStratificationView[] = [
  {
    id: 'all',
    tabLabel: 'All (184)',
    sampleNote: 'Compared with equally open uncut sites.',
    rows: [
      {
        metric: 'Folded zipper',
        tooltipTitle: 'Strong nearby zipper (≥ 6 base pairs)',
        tooltip:
          'About 21% of stitched sites (38 of 184) have at least 6 paired bases bridging the two sides of the cut, matching the XBP1 benchmark. Only 5% of equally open uncut controls (9 of 184) reach that mark.',
        realDisplay: '21%',
        ctrlDisplay: '5%',
        effectDisplay: '5× odds',
        highlight: true,
      },
      {
        metric: 'Strong end hold',
        tooltipTitle: 'Tight grip after cutting',
        tooltip:
          'About 16% of stitched sites (30 of 184) hold their broken ends together at −10.6 kcal/mol or tighter after being sliced. Only 2% of matched uncut controls (4 of 184) hold that tightly.',
        realDisplay: '16%',
        ctrlDisplay: '2%',
        effectDisplay: '9× odds',
        highlight: true,
      },
      {
        metric: 'Paired bases nearby',
        tooltipTitle: 'Average paired bases within 20 letters',
        tooltip:
          'Within 20 letters of the break, stitched sites average 2.9 base pairs bridging the two sides, compared with 1.1 base pairs at matched uncut controls.',
        realDisplay: '2.9 bp',
        ctrlDisplay: '1.1 bp',
        effectDisplay: '2.5×',
      },
      {
        metric: 'Average end-to-end hold',
        tooltipTitle: 'Average holding energy after cutting',
        tooltip:
          'After cutting, the loose ends of stitched sites cling together with an average energy of −6.1 kcal/mol versus −4.2 kcal/mol in controls. More negative numbers mean a tighter grip.',
        realDisplay: '−6.1 kcal/mol',
        ctrlDisplay: '−4.2 kcal/mol',
        effectDisplay: '1.4× tighter',
      },
      {
        metric: 'Bases right next to cut',
        tooltipTitle: 'Paired bases within 8 letters of the cut',
        tooltip:
          'Looking just 8 letters away from the break, stitched sites average 0.70 paired bases bridging the gap versus 0.20 in matched controls — about 3.5 times more.',
        realDisplay: '0.70 bp',
        ctrlDisplay: '0.20 bp',
        effectDisplay: '3.5×',
      },
      {
        metric: 'Folded gap shortcut',
        tooltipTitle: 'Shortcut distance in the folded RNA',
        tooltip:
          'Measures the shortest path between the two cuts along the folded RNA divided by their straight-line distance. Stitched sites score 0.72 versus 0.81 in controls, showing folding pulls the cut ends closer.',
        realDisplay: '0.72',
        ctrlDisplay: '0.81',
        effectDisplay: 'Closer',
      },
    ],
  },
  {
    id: 'zero_mh',
    tabLabel: 'No repeats (122)',
    sampleNote: 'Cuts with no extra matching letters at the break.',
    rows: [
      {
        metric: 'Paired bases nearby',
        tooltipTitle: 'Zipper strength with no extra matching letters',
        tooltip:
          'Looking only at the 122 breaks with no extra matching letters at the cut, stitched sites still average 3.2 paired bases bridging the gap versus 0.9 in controls. That rules out simple copying slips.',
        realDisplay: '3.2',
        ctrlDisplay: '0.9',
        effectDisplay: '3.4×',
        highlight: true,
      },
      {
        metric: 'End-to-end hold',
        tooltipTitle: 'Holding energy with no extra matching letters',
        tooltip:
          'Even without extra matching letters at the break, stitched ends hold together at −6.4 kcal/mol versus −4.4 kcal/mol in controls.',
        realDisplay: '−6.4 kcal/mol',
        ctrlDisplay: '−4.4 kcal/mol',
        effectDisplay: '1.5× tighter',
        highlight: true,
      },
      {
        metric: 'With extra repeats (62)',
        tooltipTitle: 'Sites that do have extra matching letters',
        tooltip:
          'Across the 62 sites that do share extra letters at the break, the zipper is smaller (2.4 vs. 1.2 paired bases). The zipper signal is actually strongest where extra repeats are absent.',
        realDisplay: '2.4',
        ctrlDisplay: '1.2',
        effectDisplay: '2.0×',
      },
    ],
  },
  {
    id: 'high_access',
    tabLabel: 'Open loops (115)',
    sampleNote: 'Only cuts inside clearly exposed single-stranded loops.',
    rows: [
      {
        metric: 'Folded zipper',
        tooltipTitle: 'Strong zipper inside wide-open loops',
        tooltip:
          'Even when restricted to 115 clearly open loop cuts (at least 50% unpaired), 20% still have a strong XBP1-level zipper versus 5% in controls. That means the zipper is not just an artifact of buried stems.',
        realDisplay: '20%',
        ctrlDisplay: '5%',
        effectDisplay: '4× rate',
        highlight: true,
      },
      {
        metric: 'End-to-end hold',
        tooltipTitle: 'End grip inside wide-open loops',
        tooltip:
          'Inside clearly open loops, cut ends still hold together at −6.0 kcal/mol versus −4.1 kcal/mol in matched controls.',
        realDisplay: '−6.0 kcal/mol',
        ctrlDisplay: '−4.1 kcal/mol',
        effectDisplay: '1.5× tighter',
        highlight: true,
      },
      {
        metric: 'Passes all 3 checks',
        tooltipTitle: 'Sites meeting every structural rule',
        tooltip:
          'Twenty stitched sites (11%) pass all three checks at once: a strong nearby zipper, a wide-open cut loop, and tight holding energy after cutting. Several, such as FTL and PABPC1, appear in both labs.',
        realDisplay: '20 sites (11%)',
        ctrlDisplay: '—',
        effectDisplay: 'Both labs',
      },
    ],
  },
];
