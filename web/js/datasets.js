/**
 * All 13 CellGemma Stage 2 ExpressionDecoder datasets, plus default baseline
 * control profiles and CRISPR/Cytokine KG gene entries (enriched when
 * controls_sample.json & kg_sentences.json are loaded from model assets).
 */

export const DATASETS = [
  { id: "sciplex", name: "SciPlex3", cellLine: "A549 / K562 / MCF7", modality: "Small Molecule", desc: "High-throughput single-cell chemical perturbation screen (Srivatsan et al.)" },
  { id: "l1000", name: "LINCS L1000", cellLine: "Multi-lineage", modality: "Small Molecule / Genetic", desc: "Broad-scale connectivity map landmark gene perturbation signatures" },
  { id: "tahoe", name: "Tahoe-100M", cellLine: "50 Cancer Cell Lines", modality: "Small Molecule", desc: "100M-cell single-cell drug perturbation atlas across diverse oncology lines" },
  { id: "norman", name: "Norman 2019", cellLine: "K562", modality: "Combinatorial CRISPRa", desc: "Genetic interaction & combinatorial CRISPR activation screen" },
  { id: "k562", name: "Replogle K562", cellLine: "K562 (CML)", modality: "CRISPRi Perturb-seq", desc: "Genome-scale essential gene Perturb-seq in K562" },
  { id: "rpe1", name: "Replogle RPE1", cellLine: "RPE1 (Retinal Epithelial)", modality: "CRISPRi Perturb-seq", desc: "Genome-scale Perturb-seq in non-transformed hTERT-RPE1" },
  { id: "jurkat", name: "Nadig Jurkat", cellLine: "Jurkat (T-cell)", modality: "CRISPRi Perturb-seq", desc: "Perturb-seq in Jurkat T-lymphoblasts" },
  { id: "hepg2", name: "Nadig HepG2", cellLine: "HepG2 (Hepatocellular)", modality: "CRISPRi Perturb-seq", desc: "Perturb-seq in HepG2 liver carcinoma cells" },
  { id: "parse", name: "Parse 10M PBMC", cellLine: "Human PBMCs", modality: "Cytokine", desc: "90-cytokine single-cell immune stimulation atlas across PBMC subtypes" },
  { id: "vcc", name: "Virtual Cell Challenge", cellLine: "H1 hESC", modality: "CRISPR", desc: "Arc Institute Virtual Cell Challenge benchmark" },
  { id: "dong", name: "Dong Perturb-seq", cellLine: "Primary / Cancer", modality: "Perturbation", desc: "Dong et al. single-cell perturbation cohort" },
  { id: "emeraldbay", name: "EmeraldBay", cellLine: "Multi-tissue", modality: "Drug / Perturbation", desc: "EmeraldBay translational perturbation dataset" },
  { id: "tisch", name: "TISCH2", cellLine: "Tumor Microenvironment", modality: "Clinical / TME", desc: "Tumor Immune Single-Cell Hub clinical treatment & cytokine signatures" },
];

export const DEFAULT_KG_GENES = {
  TP53: "Tumor protein p53, a master transcription factor and tumor suppressor that regulates cell cycle arrest, apoptosis, senescence, and DNA repair in response to cellular stress.",
  MYC: "MYC proto-oncogene bHLH transcription factor that drives cell proliferation, ribosome biogenesis, metabolic reprogramming, and G1/S cell cycle progression.",
  KRAS: "KRAS proto-oncogene GTPase that transduces extracellular growth factor signals through the RAF-MEK-ERK MAPK and PI3K-AKT pathways.",
  EGFR: "Epidermal growth factor receptor tyrosine kinase that activates MAPK, PI3K-AKT, and STAT signaling cascades upon ligand binding.",
  BRD4: "Bromodomain-containing protein 4, an epigenetic reader binding acetylated histones to recruit P-TEFb and drive RNA Polymerase II transcription elongation.",
  HDAC1: "Histone deacetylase 1, a class I nuclear deacetylase that removes acetyl groups from lysine residues on core histones, mediating transcriptional repression.",
  CDK4: "Cyclin-dependent kinase 4, which complexes with D-type cyclins to phosphorylate RB1 and drive G1-to-S phase cell cycle entry.",
  MTOR: "Mechanistic target of rapamycin kinase, the catalytic subunit of mTORC1/2 complexes integrating nutrient, energy, and growth factor signals.",
  STAT3: "Signal transducer and activator of transcription 3, mediating cytokine and growth factor transcriptional programs including IL-6/JAK signaling.",
  IFNG: "Interferon gamma, a type II interferon cytokine that activates JAK1/2-STAT1 signaling, antigen presentation (MHC-I/II), and ISG expression.",
  TNF: "Tumor necrosis factor alpha, a pro-inflammatory cytokine activating NF-kB, MAPK, and extrinsic apoptotic pathways.",
  IL6: "Interleukin 6, a pleiotropic cytokine signaling via IL6R/gp130 to activate JAK-STAT3 and acute-phase inflammatory responses.",
  TGFB1: "Transforming growth factor beta 1, a cytokine signaling via SMAD2/3 to regulate EMT, extracellular matrix remodeling, and immune suppression.",
  IL1B: "Interleukin 1 beta, a potent inflammasome-processed cytokine driving NF-kB-mediated inflammatory gene programs.",
  BCL2: "B-cell lymphoma 2 anti-apoptotic mitochondrial outer membrane protein that sequesters pro-apoptotic BH3-only proteins and BAX/BAK.",
  PARP1: "Poly(ADP-ribose) polymerase 1, a nuclear sensor of DNA single-strand breaks that recruits base excision repair machinery.",
  MDM2: "MDM2 proto-oncogene E3 ubiquitin ligase that binds and targets TP53 for proteasomal degradation.",
  EZH2: "Enhancer of zeste 2 polycomb repressive complex 2 subunit, catalyzing H3K27me3 trimethylation to silence target genes.",
  KEAP1: "Kelch-like ECH-associated protein 1, an adaptor for CUL3-based E3 ligase that represses NRF2 (NFE2L2) oxidative stress response.",
  NFE2L2: "Nuclear factor erythroid 2-related factor 2 (NRF2), master transcriptional regulator of antioxidant and cytoprotective phase II detoxification genes.",
};

export const DEFAULT_CONTROL_PROFILES = [
  {
    placeholder: true,
    id: "a549_sciplex_ctrl",
    name: "A549 Lung Adenocarcinoma (SciPlex Vehicle)",
    dataset: "sciplex",
    cellType: "A549",
    genes: [
      { gene: "MALAT1", expr: 6.42 }, { gene: "EEF1A1", expr: 5.88 }, { gene: "FTL", expr: 5.64 },
      { gene: "TMSB4X", expr: 5.51 }, { gene: "ACTB", expr: 5.44 }, { gene: "RPL10", expr: 5.31 },
      { gene: "GAPDH", expr: 5.19 }, { gene: "RPS18", expr: 5.08 }, { gene: "TPT1", expr: 4.95 },
      { gene: "FTH1", expr: 4.89 }, { gene: "RPLP1", expr: 4.82 }, { gene: "B2M", expr: 4.71 },
      { gene: "HSP90AA1", expr: 4.58 }, { gene: "VIM", expr: 4.42 }, { gene: "KRT18", expr: 4.35 },
      { gene: "ENO1", expr: 4.21 }, { gene: "PKM", expr: 4.12 }, { gene: "NPM1", expr: 4.03 },
      { gene: "MYC", expr: 3.15 }, { gene: "CDKN1A", expr: 2.18 }, { gene: "TP53", expr: 2.41 },
      { gene: "EGFR", expr: 2.85 }, { gene: "MDM2", expr: 1.94 }, { gene: "BCL2", expr: 1.42 },
    ],
  },
  {
    placeholder: true,
    id: "k562_perturb_ctrl",
    name: "K562 CML Erythroleukemia (Non-Targeting)",
    dataset: "k562",
    cellType: "K562",
    genes: [
      { gene: "HBA1", expr: 6.12 }, { gene: "HBG1", expr: 5.95 }, { gene: "EEF1A1", expr: 5.79 },
      { gene: "GAPDH", expr: 5.52 }, { gene: "ACTB", expr: 5.41 }, { gene: "RPS6", expr: 5.26 },
      { gene: "RPL13A", expr: 5.14 }, { gene: "HSP90AB1", expr: 4.92 }, { gene: "NPM1", expr: 4.78 },
      { gene: "ENO1", expr: 4.55 }, { gene: "MYC", expr: 4.28 }, { gene: "GATA1", expr: 3.94 },
      { gene: "BCR", expr: 3.21 }, { gene: "ABL1", expr: 3.18 }, { gene: "STAT5A", expr: 2.84 },
      { gene: "CDKN1A", expr: 1.65 }, { gene: "DDIT3", expr: 1.38 }, { gene: "TP53", expr: 1.12 },
    ],
  },
  {
    placeholder: true,
    id: "pbmc_parse_ctrl",
    name: "Human CD14+ Monocyte / PBMC (Unstimulated)",
    dataset: "parse",
    cellType: "PBMC",
    genes: [
      { gene: "B2M", expr: 6.18 }, { gene: "S100A9", expr: 5.94 }, { gene: "S100A8", expr: 5.87 },
      { gene: "LYZ", expr: 5.72 }, { gene: "FTL", expr: 5.51 }, { gene: "HLA-A", expr: 5.18 },
      { gene: "HLA-DRA", expr: 4.95 }, { gene: "CD14", expr: 4.42 }, { gene: "STAT1", expr: 3.12 },
      { gene: "IRF1", expr: 2.88 }, { gene: "NFKBIA", expr: 3.45 }, { gene: "IL1B", expr: 2.15 },
      { gene: "CXCL10", expr: 1.24 }, { gene: "ISG15", expr: 1.85 }, { gene: "IFIT1", expr: 1.12 },
    ],
  },
];

/**
 * Normalize controls_sample.json into an array of { id, name, dataset, cellType, genes, meanGlobalGenes }
 * regardless of exact dict/array shape shipped in the model folder.
 */
export function normalizeControlsJson(raw) {
  if (!raw) return [];
  const out = [];
  const pushItem = (key, item, idx) => {
    if (!item || typeof item !== "object") return;
    let genes = [];
    if (Array.isArray(item.source_genes)) {
      genes = item.source_genes.map((g, i) =>
        typeof g === "string"
          ? { gene: g, expr: Math.max(0.5, 6.0 - i * 0.02) }
          : { gene: g.gene || g.symbol, expr: Number(g.expr ?? g.value ?? 1.0) }
      );
    } else if (item.control_expr && typeof item.control_expr === "object") {
      genes = Object.entries(item.control_expr)
        .map(([gene, expr]) => ({ gene, expr: Number(expr) }))
        .sort((a, b) => b.expr - a.expr);
    } else if (Array.isArray(item.genes)) {
      genes = item.genes.map((g, i) =>
        typeof g === "string"
          ? { gene: g, expr: Math.max(0.5, 6.0 - i * 0.02) }
          : { gene: g.gene || g.symbol, expr: Number(g.expr ?? 1.0) }
      );
    } else if (typeof item.source === "string") {
      genes = item.source
        .split(/\s+/)
        .filter(Boolean)
        .map((gene, i) => ({ gene, expr: Math.max(0.5, 6.0 - i * 0.02) }));
    }

    let meanGlobalGenes = [];
    if (Array.isArray(item.mean_global_genes)) {
      meanGlobalGenes = item.mean_global_genes.map((g) =>
        typeof g === "string" ? { gene: g, expr: 1.0 } : { gene: g.gene, expr: Number(g.expr ?? 1.0) }
      );
    } else if (typeof item.mean_global === "string") {
      meanGlobalGenes = item.mean_global
        .split(/\s+/)
        .filter(Boolean)
        .map((gene, i) => ({ gene, expr: Math.max(0.5, 6.0 - i * 0.02) }));
    }

    out.push({
      id: item.id || key || `ctrl_${idx}`,
      name: item.name || item.label || key || `Control Profile ${idx + 1}`,
      dataset: item.dataset || "sciplex",
      cellType: item.cell_type || item.cellType || "Custom",
      genes,
      meanGlobalGenes,
    });
  };

  if (Array.isArray(raw)) {
    raw.forEach((item, idx) => pushItem(null, item, idx));
  } else if (typeof raw === "object") {
    Object.entries(raw).forEach(([k, v], idx) => {
      if (Array.isArray(v?.genes) && Array.isArray(v?.cells?.[0]?.expression)) {
        const cell = v.cells[0];
        const genes = v.genes.map((gene, i) => ({ gene, expr: Number(cell.expression[i]) }))
          .filter(row => typeof row.gene === "string" && Number.isFinite(row.expr))
          .sort((a, b) => b.expr - a.expr);
        out.push({ id: `upstream_${k}_0`, name: `${v.cell_line || k} (upstream reference)`,
          dataset: k, cellType: v.cell_line || k, genes, meanGlobalGenes: [] });
      } else {
        pushItem(k, v, idx);
      }
    });
  }
  return out.filter((c) => c.genes.length > 0);
}

/**
 * Parse a user-uploaded CSV or JSON control profile.
 */
export function parseCustomControlFile(filename, text) {
  const trimmed = text.trim();
  if (filename.toLowerCase().endsWith(".json") || trimmed.startsWith("{") || trimmed.startsWith("[")) {
    const parsed = JSON.parse(trimmed);
    const normalized = normalizeControlsJson(parsed);
    if (normalized.length > 0) return normalized[0];
    // Flat { GENE: expr } map
    const genes = Object.entries(parsed)
      .filter(([, v]) => typeof v === "number")
      .map(([gene, expr]) => ({ gene: gene.toUpperCase(), expr }))
      .sort((a, b) => b.expr - a.expr);
    if (genes.length === 0) throw new Error("No gene expression entries found in JSON.");
    return {
      id: `custom_${Date.now()}`,
      name: filename,
      dataset: "sciplex",
      cellType: "Custom Upload",
      genes,
      meanGlobalGenes: [],
    };
  }

  // CSV / TSV: gene,expr
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const genes = [];
  for (let i = 0; i < lines.length; i++) {
    const parts = lines[i].split(/[,\t;]/).map((s) => s.trim());
    if (parts.length < 2) continue;
    const val = Number(parts[1]);
    if (i === 0 && Number.isNaN(val)) continue; // skip header
    if (!Number.isNaN(val) && parts[0]) {
      genes.push({ gene: parts[0].toUpperCase(), expr: val });
    }
  }
  if (genes.length === 0) throw new Error("Could not parse any (gene, expr) rows from CSV.");
  genes.sort((a, b) => b.expr - a.expr);
  return {
    id: `custom_${Date.now()}`,
    name: filename,
    dataset: "sciplex",
    cellType: "Custom CSV",
    genes,
    meanGlobalGenes: [],
  };
}
