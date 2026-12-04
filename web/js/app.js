import { CURATED_MOLECULES } from "./molecules.js";
import { parseSmiles, computeDescriptors, renderSmilesSvg } from "./smiles_renderer.js";
import {
  DATASETS,
  DEFAULT_KG_GENES,
  DEFAULT_CONTROL_PROFILES,
  normalizeControlsJson,
  parseCustomControlFile,
} from "./datasets.js";
import {
  renderVolcanoScatter,
  renderDivergingBarChart,
  renderRunComparison,
} from "./charts.js";
import { WasmBridge } from "./wasm_bridge.js";

import { shareCard, compounds } from "./community-contract.js";
import { communityAvailable, shareRun } from "./community-share.js";
import { DEFAULT_SIGNATURE_LIMIT, prepareSignature } from "./signature.js";

const bridge = new WasmBridge();
const LOCAL_MODEL = "/models/cellgemma-e4b-q4/manifest.json";
const HOSTED_MODEL = "https://huggingface.co/lhemerly/cellgemma-e4b-q4-webgpu/resolve/main/manifest.json";
const BASIC_AMOUNTS = {panobinostat:[0.05,0.5,1],vorinostat:[0.1,1,5],trametinib:[0.01,0.1,0.5]};
const AMOUNT_LABEL = ["a little","a middle amount","more"];
const isPublicDemo = ["lhemerly.github.io","cellgemma-workbench.lhemerly.chatgpt.site"].includes(location.hostname);
const PRECISIONS = {
  q4: { label: "Q4", local: LOCAL_MODEL, pleMode: "cpu", budgetGiB: 8 },
  q8: { label: "Q8", local: "/models/cellgemma-e4b-q8/manifest.json", pleMode: "cpu", budgetGiB: 8 },
  bf16: { label: "BF16", local: "/models/cellgemma-e4b-bf16/manifest.json", pleMode: "gpu", budgetGiB: 24 },
};
const esc = value => String(value).replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[c]));

const state = {
  selectedMolId: "vorinostat",
  perturbations: [
    {
      type: "small_molecule",
      drugName: "Vorinostat (SAHA)",
      smiles: "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
      concentration: "1 uM",
    },
  ],
  dataset: "sciplex",
  controls: [...DEFAULT_CONTROL_PROFILES],
  selectedControlId: DEFAULT_CONTROL_PROFILES[0].id,
  activeControlTab: "source", // "source" | "meanglobal"
  kgGenes: { ...DEFAULT_KG_GENES },
  precision: "q4",
  pleMode: "cpu",
  loadingModel: false,
  trustedCheckpoint: false,
  basicLoading: false,
  browserGpuReady: false,
  communityConnected: false,
  activeChart: "volcano",
  isRunning: false,
  queue: [],
  history: [],
  activeRunId: null,
  compareRunAId: null,
  compareRunBId: null,
};

const $ = (id) => document.getElementById(id);

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB"];
  let i = 0;
  let v = bytes;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(i >= 2 ? 2 : 0)} ${units[i]}`;
}

function activeControl() {
  return state.controls.find((c) => c.id === state.selectedControlId) || state.controls[0];
}

// ============================================================================
// Initialization
// ============================================================================
async function initApp() {
  applyPrecision("q4");
  initMoleculeLibrary();
  initDatasets();
  initControls();
  initKgDatalist();
  wireEvents();

  updateSmilesPreview();
  renderPerturbationStack();
  updatePromptPreview();
  updateVramMeter();
  renderActiveChart();

  const diag = await bridge.init();
  updateDiagnosticsUi(diag);
  state.browserGpuReady = Boolean(diag.adapter?.supported && diag.wasmAvailable);
  communityAvailable().then(connected => {
    state.communityConnected = connected;
    const run = state.history.find(x => x.id === state.activeRunId);
    if (run) displayRun(run);
  });
  if (!isPublicDemo) await autoDetectLocalAssets();
}

function applyPrecision(key) {
  const selection = PRECISIONS[key];
  if (!selection) return;
  state.precision = key;
  state.pleMode = selection.pleMode;
  $("ple-toggle").value = selection.pleMode;
  $("ple-toggle").disabled = key === "bf16";
  $("manifest-url").value = isPublicDemo ? (key === "q4" ? HOSTED_MODEL : "") : selection.local;
  $("btn-load-url").textContent = isPublicDemo && key === "q4" ? "Download and load model" : "Load from URL";
  $("precision-note").textContent = key === "bf16"
    ? "BF16 uses GPU-resident weights. A 24 GiB GPU is a practical target; choose a packaged BF16 folder or manifest URL."
    : isPublicDemo && key === "q8"
      ? "Use a packaged Q8 folder or paste its manifest URL. CPU offload reduces GPU memory use."
      : "Inference runs in this browser. CPU offload reduces GPU memory use.";
  if (bridge.modelLoaded) $("auto-detect-note").textContent =
    "The current model stays loaded until you load the new selection.";
}
function setLoading(loading) {
  state.loadingModel = loading;
  for (const id of ["btn-load-url","btn-fs-picker","folder-picker","precision-select","btn-run"]) $(id).disabled = loading;
  $("ple-toggle").disabled = loading || state.precision === "bf16";
  $("basic-run").disabled = loading || state.isRunning;
}
function canLoad() {
  return !state.loadingModel && !state.isRunning;
}

function updateDiagnosticsUi(diag) {
  const gpuPill = $("pill-webgpu");
  const wasmPill = $("pill-wasm");
  const a = diag.adapter || {};

  if (a.supported) {
    gpuPill.textContent = `WebGPU: ${a.name || a.architecture || "available"}`;
    gpuPill.className = "status-pill ok";
  } else {
    gpuPill.textContent = `WebGPU: ${a.name || "unavailable"}`;
    gpuPill.className = "status-pill err";
  }

  if (diag.wasmAvailable) {
    wasmPill.textContent = "Wasm: ready";
    wasmPill.className = "status-pill ok";
  } else {
    wasmPill.textContent = diag.wasmError ? "Wasm: unavailable" : "Wasm: not ready";
    wasmPill.title = diag.wasmError || "";
    wasmPill.className = "status-pill warn";
  }

  $("diag-name").textContent = a.name || "—";
  $("diag-type").textContent = `${a.deviceType || "—"} (${a.vendor || "—"})`;
  $("diag-max-buf").textContent = a.maxBufferSize ? formatBytes(a.maxBufferSize) : "—";
  $("diag-max-storage").textContent = a.maxStorageBufferBindingSize
    ? formatBytes(a.maxStorageBufferBindingSize)
    : "—";
  $("diag-wg-mem").textContent = a.maxComputeWorkgroupStorageSize
    ? formatBytes(a.maxComputeWorkgroupStorageSize)
    : "—";

  updateVramMeter();
}

async function autoDetectLocalAssets() {
  const note = $("auto-detect-note");
  try {
    const res = await fetch(LOCAL_MODEL, { method: "HEAD" });
    if (res.ok) {
      note.textContent =
        "Detected /models/cellgemma-e4b-q4/manifest.json on local server. Click 'Load from URL' to load into WebGPU.";
      note.style.color = "var(--up)";
    } else {
      note.textContent =
        "No local manifest at /models/cellgemma-e4b-q4/manifest.json yet. Use URL or local folder picker.";
    }
  } catch {
    note.textContent = "Server manifest probe skipped; use URL or local folder picker.";
  }

  // Enrich controls_sample.json & kg_sentences.json if served
  for (const base of ["/models/cellgemma-e4b-q4", "/models/cellgemma-e4b-raw"]) {
    try {
      const cRes = await fetch(`${base}/controls_sample.json`);
      if (cRes.ok) {
        const raw = await cRes.json();
        const norm = normalizeControlsJson(raw);
        if (norm.length > 0) {
          state.controls = [...norm, ...DEFAULT_CONTROL_PROFILES];
          state.selectedControlId = norm[0].id;
          state.dataset = norm[0].dataset;
          initDatasets();
          initControls();
          updatePromptPreview();
          break;
        }
      }
    } catch { /* ignore */ }
  }

  for (const base of ["/models/cellgemma-e4b-q4", "/models/cellgemma-e4b-raw"]) {
    try {
      const kRes = await fetch(`${base}/kg_sentences.json`);
      if (kRes.ok) {
        const raw = await kRes.json();
        if (raw && typeof raw === "object") {
          state.kgGenes = { ...state.kgGenes, ...raw };
          initKgDatalist();
          break;
        }
      }
    } catch { /* ignore */ }
  }
}

// ============================================================================
// VRAM Meter
// ============================================================================
function updateVramMeter(progress = null) {
  const stats = progress || (bridge.modelLoaded ? bridge.getVramStats(state.pleMode) : null);
  const budget = PRECISIONS[state.precision].budgetGiB * 1024 ** 3;
  if (!stats) {
    for (const id of ["seg-weights","seg-ple","seg-kv","seg-scratch"]) $(id).style.width = "0%";
    $("vram-numbers").textContent = "Load a model to see its GPU allocations.";
    $("ple-mode-label").textContent = state.pleMode === "cpu" ? "CPU offload" : "GPU";
    return;
  }
  const pct = (bytes) => `${Math.min(100, (bytes / budget) * 100).toFixed(2)}%`;

  $("seg-weights").style.width = pct(stats.weightsBytes);
  $("seg-ple").style.width = pct(stats.pleBytes);
  $("seg-kv").style.width = pct(stats.kvCacheBytes);
  $("seg-scratch").style.width = pct(stats.scratchBytes);

  $("vram-numbers").textContent = `${formatBytes(stats.totalAllocatedBytes)} allocated by the engine`;
  $("ple-mode-label").textContent = stats.pleMode === "cpu" ? "CPU-offload" : "GPU";
}

// ============================================================================
// Molecule Library & SMILES Studio
// ============================================================================
function initMoleculeLibrary() {
  const classes = [...new Set(CURATED_MOLECULES.map((m) => m.targetClass))].sort();
  const sel = $("mol-class-filter");
  classes.forEach((cls) => {
    const opt = document.createElement("option");
    opt.value = cls;
    opt.textContent = cls;
    sel.appendChild(opt);
  });
  renderMoleculeList();
}

function renderMoleculeList() {
  const q = $("mol-search").value.trim().toLowerCase();
  const cls = $("mol-class-filter").value;
  const list = $("mol-list");
  list.innerHTML = "";

  const filtered = CURATED_MOLECULES.filter((m) => {
    if (cls && m.targetClass !== cls) return false;
    if (!q) return true;
    return (
      m.name.toLowerCase().includes(q) ||
      m.moa.toLowerCase().includes(q) ||
      m.targetClass.toLowerCase().includes(q) ||
      m.smiles.toLowerCase().includes(q)
    );
  });

  $("mol-count-badge").textContent = `${filtered.length} compounds`;

  filtered.forEach((m) => {
    const item = document.createElement("div");
    item.className = `mol-item${m.id === state.selectedMolId ? " active" : ""}`;
    item.innerHTML = `
      <div>
        <div class="mol-item-name">${m.name}</div>
        <div class="mol-item-moa">${m.moa} · ${m.doseRange}</div>
      </div>
      <span class="badge">${m.targetClass.split("/")[0].trim()}</span>
    `;
    item.addEventListener("click", () => {
      state.selectedMolId = m.id;
      $("drug-name-input").value = m.name;
      $("smiles-input").value = m.smiles;
      setDoseValue(m.typicalDoseUm, "uM");
      renderMoleculeList();
      updateSmilesPreview();
    });
    list.appendChild(item);
  });
}

function updateSmilesPreview() {
  const smiles = $("smiles-input").value.trim();
  const parsed = parseSmiles(smiles);
  const badge = $("smiles-valid-badge");

  if (parsed.valid) {
    badge.textContent = "Valid SMILES";
    badge.className = "badge ok";
  } else {
    badge.textContent = "Invalid SMILES";
    badge.className = "badge err";
  }

  $("mol-svg-container").innerHTML = renderSmilesSvg(smiles, { width: 340, height: 168 });

  const desc = computeDescriptors(parsed);
  const grid = $("descriptor-grid");
  if (!desc) {
    grid.innerHTML = `<div class="desc-cell"><span>Status</span>${esc(parsed.error || "Invalid")}</div>`;
    return;
  }

  grid.innerHTML = `
    <div class="desc-cell"><span>Formula</span>${desc.formula}</div>
    <div class="desc-cell"><span>Approx MW</span>${desc.mw} Da</div>
    <div class="desc-cell"><span>Heavy / Rings</span>${desc.heavyAtoms} / ${desc.rings}</div>
    <div class="desc-cell"><span>HBD / HBA</span>${desc.hbd} / ${desc.hba}</div>
    <div class="desc-cell"><span>Aromatic</span>${desc.aromaticAtoms} atoms</div>
    <div class="desc-cell"><span>Lipinski Ro5</span>${desc.lipinskiOk ? "Pass (0)" : `${desc.lipinskiViolations} viol.`}</div>
  `;
}

function setDoseValue(val, unit) {
  $("dose-number").value = val;
  $("dose-unit").value = unit;
  const logVal = Math.max(-3, Math.min(3, Math.log10(Math.max(0.001, val))));
  $("dose-slider").value = logVal.toFixed(2);
}

// ============================================================================
// Multi-Modal Perturbation Stack
// ============================================================================
function initKgDatalist() {
  const dl = $("kg-gene-datalist");
  dl.innerHTML = "";
  Object.keys(state.kgGenes)
    .sort()
    .forEach((gene) => {
      const opt = document.createElement("option");
      opt.value = gene;
      dl.appendChild(opt);
    });
}

function renderPerturbationStack() {
  const container = $("pert-stack");
  $("stack-count").textContent = state.perturbations.length;
  container.innerHTML = "";

  if (state.perturbations.length === 0) {
    container.innerHTML = `<div class="muted-note">No active perturbations. Add a small molecule, CRISPR knockdown, cytokine, or clinical treatment.</div>`;
    return;
  }

  state.perturbations.forEach((p, idx) => {
    const chip = document.createElement("div");
    chip.className = "pert-chip";
    let label = "";
    if (p.type === "small_molecule") {
      label = `<strong>${esc(p.drugName)}</strong> @ ${esc(p.concentration)}`;
    } else if (p.type === "crispr") {
      label = `<strong>${esc(p.gene)}</strong> knockdown`;
    } else if (p.type === "cytokine") {
      label = `<strong>${esc(p.gene)}</strong> cytokine`;
    } else {
      label = `<strong>${esc(p.text)}</strong>`;
    }
    chip.innerHTML = `
      <div>
        <div class="pert-chip-type">${p.type.replace("_", " ")}</div>
        <div>${label}</div>
      </div>
      <button class="btn btn-secondary btn-sm" data-rm="${idx}">×</button>
    `;
    chip.querySelector("button").addEventListener("click", () => {
      state.perturbations.splice(idx, 1);
      renderPerturbationStack();
      updatePromptPreview();
    });
    container.appendChild(chip);
  });
}

// ============================================================================
// Datasets & Controls
// ============================================================================
function initDatasets() {
  const sel = $("dataset-select");
  sel.innerHTML = "";
  DATASETS.forEach((d) => {
    const opt = document.createElement("option");
    opt.value = d.id;
    opt.textContent = `${d.name} (${d.id}) — ${d.modality}`;
    sel.appendChild(opt);
  });
  sel.value = state.dataset;
  updateDatasetInfo();
}

function updateDatasetInfo() {
  const d = DATASETS.find((x) => x.id === state.dataset) || DATASETS[0];
  $("dataset-badge").textContent = d.id;
  $("decoder-dataset-label").textContent = d.id;
  $("dataset-desc").textContent = `${d.cellLine} · ${d.desc}`;
}

function initControls() {
  const sel = $("control-select");
  sel.innerHTML = "";
  state.controls.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.name} (${c.genes.length} genes)${c.placeholder ? " · illustrative, not a measured control" : ""}`;
    sel.appendChild(opt);
  });
  sel.value = state.selectedControlId;
  renderControlGenes();
}

function renderControlGenes() {
  const ctrl = activeControl();
  if (!ctrl) return;
  const filter = $("gene-filter-input").value.trim().toUpperCase();
  const isSource = state.activeControlTab === "source";
  const list = isSource
    ? ctrl.genes
    : ctrl.meanGlobalGenes?.length
      ? ctrl.meanGlobalGenes
      : ctrl.genes;

  $("source-count").textContent = ctrl.genes.length;
  $("mg-count").textContent = (ctrl.meanGlobalGenes?.length || ctrl.genes.length);

  const wrap = $("gene-expr-table-wrap");
  wrap.innerHTML = "";

  const shown = list
    .filter((g) => !filter || g.gene.toUpperCase().includes(filter))
    .slice(0, 60);

  if (shown.length === 0) {
    wrap.innerHTML = `<div class="muted-note" style="padding:8px">No matching genes. Click "+ Set Gene" to add ${esc(filter || "one")}.</div>`;
    return;
  }

  shown.forEach((g) => {
    const row = document.createElement("div");
    row.className = "gene-expr-row";
    row.innerHTML = `
      <span>${esc(g.gene)}</span>
      <input type="number" step="0.1" value="${Number(g.expr).toFixed(2)}" />
    `;
    row.querySelector("input").addEventListener("change", (ev) => {
      g.expr = Number(ev.target.value) || 0;
      list.sort((a, b) => b.expr - a.expr);
      updatePromptPreview();
    });
    wrap.appendChild(row);
  });
}

// ============================================================================
// Prompt Preview & Execution
// ============================================================================
function buildExperimentRequest() {
  const ctrl = activeControl();
  const sourceGenes = ctrl ? ctrl.genes.filter((g) => g.expr > 0).slice(0, 1000) : [];
  const meanGlobalGenes =
    ctrl?.meanGlobalGenes?.length > 0 ? ctrl.meanGlobalGenes.slice(0, 1000) : sourceGenes;

  return {
    perturbations: state.perturbations,
    sourceGenes,
    meanGlobalGenes,
    rawPrompt: $("raw-prompt-override").checked ? $("prompt-preview").value : undefined,
  };
}

function updatePromptPreview() {
  if ($("raw-prompt-override").checked) return;
  const req = buildExperimentRequest();
  const res = bridge.buildPrompt(req);
  $("prompt-preview").value = res.prompt;
  $("prompt-tokens").textContent = res.tokenCount;
}

function getGenConfig() {
  return {
    temperature: parseFloat($("lever-temp").value),
    topP: parseFloat($("lever-topp").value),
    topK: parseInt($("lever-topk").value, 10),
    maxNewTokens: parseInt($("lever-maxtok").value, 10) || DEFAULT_SIGNATURE_LIMIT,
    seed: parseInt($("lever-seed").value, 10) || 42,
  };
}

function getControlExprMap(ctrl = activeControl()) {
  const map = {};
  if (ctrl) {
    ctrl.genes.forEach((g) => {
      map[g.gene] = g.expr;
    });
  }
  return map;
}

function basicSelection() {
  const mol = CURATED_MOLECULES.find(x => x.id === $("basic-substance").value);
  const index = Number(document.querySelector('[name="basic-amount"]:checked')?.value ?? 1);
  return {mol, index, amount: BASIC_AMOUNTS[mol.id][index]};
}

function showBasicQuestion() {
  const {mol,index,amount} = basicSelection();
  $("basic-question").textContent = "What might change in these cells if we add " +
    AMOUNT_LABEL[index] + " of " + mol.name.split(" (")[0] + "?";
  $("basic-amount-hint").textContent = "In the simulation: " + amount + " µM. This is an amount in a lab dish.";
}

function basicControl() {
  return state.controls.find(x => x.id === "upstream_tahoe_0" && x.dataset === "tahoe" && !x.placeholder &&
    x.cellType === "A549" && x.meanGlobalGenes?.length);
}

function showBasicResult(run) {
  const box = $("basic-result");
  if (!run) {box.textContent = "Your prediction will appear here after you run the experiment."; return;}
  const r = run.result;
  const decoded = run.decoded || [];
  const comparable = decoded.filter(x => Number.isFinite(x.predictedLfc) && x.predictedLfc !== 0);
  const up = [...new Set(comparable.filter(x => x.predictedLfc > 0).map(x => x.gene))];
  const down = [...new Set(comparable.filter(x => x.predictedLfc < 0).map(x => x.gene))];
  box.textContent = r.signatureStatus === "incomplete" ? "The experiment stopped early. Try again for a comparable prediction." :
    !comparable.length ? "The model returned a gene signature. Switch to Advanced to see its details." :
    (r.signatureStatus === "ranked_slice" ? "This shows the changes the model ranked highest. " : "") +
    "Compared with the cells’ starting state, the model predicted more activity for genes such as " +
    (up.slice(0,3).join(", ") || "none in this result") + ", and less activity for genes such as " +
    (down.slice(0,3).join(", ") || "none in this result") + ". Gene activity is not the same as cells growing or dying.";
}

async function runSingleExperiment(customLabel = null, customRequest = null, guidedControl = null) {
  if (state.loadingModel || state.isRunning) return;
  if (!bridge.modelLoaded) {
    $("run-status-line").textContent =
      "Model not loaded yet. Choose a checkpoint in Model & GPU Setup.";
    $("run-status-line").style.color = "var(--warn)";
    return;
  }

  state.isRunning = true;
  $("btn-run").disabled = true;
  $("btn-abort").disabled = false;
  $("basic-run").disabled = true;
  $("basic-stop").disabled = false;
  if (guidedControl) $("basic-status").textContent = "The model is reading your experiment. This can take a few minutes.";
  $("run-status-line").style.color = "var(--accent)";
  $("run-status-line").textContent = "Prefilling prompt on WebGPU...";

  $("deg-feed").innerHTML = "";
  $("raw-stream-box").textContent = "";
  $("tel-tokens").textContent = "0";
  $("tel-up").textContent = "0";
  $("tel-down").textContent = "0";

  const req = customRequest || buildExperimentRequest();
  const cfg = guidedControl ? {temperature:0,topP:1,topK:1,maxNewTokens:DEFAULT_SIGNATURE_LIMIT,seed:42} : getGenConfig();
  let upCount = 0;
  let downCount = 0;
  const streamedGenes = new Set();

  try {
    const rawResult = await bridge.generate(req, cfg, {
      onPrefillProgress: (done, total) => {
        $("run-status-line").textContent = `Prefill: ${done}/${total} tokens...`;
      },
      onToken: (ev) => {
        $("raw-stream-box").textContent += ev.text;
        $("tel-tokens").textContent = ev.step;
        if (ev.prefillTokPerSec) {
          $("tel-prefill").textContent = `${ev.prefillTokPerSec.toFixed(1)} t/s`;
        }
        if (ev.decodeTokPerSec) {
          $("tel-decode").textContent = `${ev.decodeTokPerSec.toFixed(1)} t/s`;
        }
        $("run-status-line").textContent = `Decoding token ${ev.step}...`;
      },
      onDeg: (deg) => {
        if (streamedGenes.has(deg.gene)) return;
        streamedGenes.add(deg.gene);
        const pill = document.createElement("span");
        pill.className = `deg-pill ${deg.sign === "+" ? "up" : "down"}`;
        pill.textContent = `${deg.sign}${deg.gene}`;
        $("deg-feed").appendChild(pill);
        if (deg.sign === "+") upCount++;
        else downCount++;
        $("tel-up").textContent = upCount;
        $("tel-down").textContent = downCount;
      },
    });

    const result = prepareSignature(rawResult,cfg.maxNewTokens);
    const control = guidedControl || activeControl();
    const dataset = guidedControl ? "tahoe" : state.dataset;
    const controlExpr = getControlExprMap(control);
    const decoded = result.signatureStatus !== "incomplete" && !control?.placeholder && control?.dataset === dataset && control?.meanGlobalGenes?.length
      ? bridge.decodeExpression(dataset, result.upGenes || [], result.downGenes || [], controlExpr)
      : [];

    const runRecord = {
      id: `run_${Date.now()}`,
      label: customLabel || summarizePerturbations(req.perturbations),
      dataset,
      timestamp: new Date().toLocaleTimeString(),
      result,
      decoded,
      community: shareCard({request:req,result,control,precision:guidedControl ? "q4" : state.precision,trustedCheckpoint:state.trustedCheckpoint}),
    };

    state.history.unshift(runRecord);
    state.activeRunId = runRecord.id;
    if (!state.compareRunAId) state.compareRunAId = runRecord.id;
    else if (!state.compareRunBId) state.compareRunBId = runRecord.id;

    displayRun(runRecord);
    renderHistory();
    if (guidedControl) $("basic-status").textContent = result.signatureStatus === "incomplete" ? "This prediction did not finish." : "Prediction ready. See what the model ranked highest below.";
    $("run-status-line").style.color = "var(--up)";
    $("run-status-line").textContent = result.signatureStatus === "ranked_slice" ? `Top-ranked signature · ${result.generationLimit} output tokens` : result.signatureStatus === "model_stop" ? "Prediction ready (model stopped)" : "Incomplete prediction";
  } catch (err) {
    $("run-status-line").style.color = "var(--down)";
    $("run-status-line").textContent = `Error: ${err.message}`;
    if (guidedControl) $("basic-status").textContent = "The experiment couldn’t finish on this device. Try again or open Advanced for the error details.";
  } finally {
    state.isRunning = false;
    $("btn-run").disabled = false;
    $("btn-abort").disabled = true;
    $("basic-run").disabled = false;
    $("basic-stop").disabled = true;

    if (!guidedControl && state.queue.length > 0) {
      const next = state.queue.shift();
      await runSingleExperiment(next.label, next.request);
    }
  }
}

function summarizePerturbations(perts) {
  if (!perts || perts.length === 0) return "Unperturbed";
  return perts
    .map((p) =>
      p.type === "small_molecule"
        ? `${esc(p.drugName)} ${esc(p.concentration)}`
        : p.type === "crispr"
          ? `${esc(p.gene)} KD`
          : p.type === "cytokine"
            ? `${esc(p.gene)}`
            : p.text
    )
    .join(" + ");
}

function displayRun(run) {
  if (!run) return;
  const r = run.result;
  showBasicResult(run);
  $("tel-prefill").textContent = r.prefillTokPerSec ? `${r.prefillTokPerSec.toFixed(1)} t/s` : "—";
  $("tel-decode").textContent = r.decodeTokPerSec ? `${r.decodeTokPerSec.toFixed(1)} t/s` : "—";
  $("tel-tokens").textContent = r.tokenCount ?? 0;
  $("tel-up").textContent = r.upGenes?.length ?? 0;
  $("tel-down").textContent = r.downGenes?.length ?? 0;

  $("btn-export-json").disabled = false;
  $("btn-export-csv").disabled = false;
  const share = $("btn-share-community");
  if (share) {
    share.disabled = !run.community || !state.communityConnected;
    share.title = state.communityConnected ? (run.community ? "Review and share this result" : "Available for completed public-reference runs") : "Community storage is not connected on this host";
    const status = $("share-community-status");
    if (status) status.textContent = "";
  }

  renderDegTable(run.decoded);
  renderActiveChart();
}

function renderDegTable(decoded) {
  const tbody = $("deg-table-body");
  const filter = $("deg-table-filter").value.trim().toUpperCase();
  const rows = (decoded || []).filter((d) => !filter || d.gene.toUpperCase().includes(filter));

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No continuous estimates. A matched control and mean-shift reference are required.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((d) => {
      const lfc = Number(d.predictedLfc ?? 0);
      const cls = d.sign === "+" ? "lfc-up" : "lfc-down";
      return `<tr>
        <td>#${esc(d.rank)}</td>
        <td class="${cls}">${esc(d.sign)}${esc(d.gene)}</td>
        <td>${Number(d.baselineExpr).toFixed(3)}</td>
        <td>${Number(d.predictedExpr).toFixed(3)}</td>
        <td class="${cls}">${lfc >= 0 ? "+" : ""}${lfc.toFixed(3)}</td>
      </tr>`;
    })
    .join("");
}

function renderActiveChart() {
  const box = $("chart-box");
  const activeRun = state.history.find((h) => h.id === state.activeRunId);
  if (state.activeChart === "volcano") {
    renderVolcanoScatter(box, activeRun?.decoded || [], $("chart-tooltip"));
  } else if (state.activeChart === "bars") {
    renderDivergingBarChart(box, activeRun?.decoded || [], 10);
  } else {
    const runA = state.history.find((h) => h.id === state.compareRunAId);
    const runB = state.history.find((h) => h.id === state.compareRunBId);
    renderRunComparison(box, runA, runB);
  }
}

function renderHistory() {
  const list = $("history-list");
  $("history-count").textContent = state.history.length + state.queue.length;
  list.innerHTML = "";

  state.queue.forEach((q) => {
    const item = document.createElement("div");
    item.className = "history-item";
    item.innerHTML = `<span>[Queued] ${esc(q.label)}</span><span class="badge">Pending</span>`;
    list.appendChild(item);
  });

  state.history.forEach((run) => {
    const item = document.createElement("div");
    item.className = `history-item${run.id === state.activeRunId ? " active" : ""}`;
    item.innerHTML = `
      <div style="cursor:pointer;flex:1" data-select="${run.id}">
        <strong>${esc(run.label)}</strong>
        <div class="muted-note">${run.dataset} · ${run.timestamp} · +${run.result.upGenes.length}/-${run.result.downGenes.length}</div>
      </div>
      <div class="history-checks">
        <label><input type="radio" name="cmpA" ${state.compareRunAId === run.id ? "checked" : ""} /> A</label>
        <label><input type="radio" name="cmpB" ${state.compareRunBId === run.id ? "checked" : ""} /> B</label>
      </div>
    `;
    item.querySelector("[data-select]").addEventListener("click", () => {
      state.activeRunId = run.id;
      displayRun(run);
      renderHistory();
    });
    const radios = item.querySelectorAll("input[type=radio]");
    radios[0].addEventListener("change", () => {
      state.compareRunAId = run.id;
      renderActiveChart();
    });
    radios[1].addEventListener("change", () => {
      state.compareRunBId = run.id;
      renderActiveChart();
    });
    list.appendChild(item);
  });
}

// ============================================================================
// Event Wiring
// ============================================================================
function wireEvents() {
  showBasicQuestion();
  $("basic-substance").addEventListener("change",showBasicQuestion);
  for (const el of document.querySelectorAll('[name="basic-amount"]')) el.addEventListener("change",showBasicQuestion);
  $("basic-stop").addEventListener("click", () => $("btn-abort").click());
  $("basic-run").addEventListener("click", () => {
    if (!canLoad()) return;
    if (!state.browserGpuReady) {$("basic-status").textContent = "This browser can’t run the model on this device. Try a WebGPU-capable desktop browser."; return;}
    const control = basicControl();
    if (!bridge.modelLoaded || !state.trustedCheckpoint || !control) {
      state.basicLoading = true;
      applyPrecision("q4");
      $("manifest-url").value = HOSTED_MODEL;
      $("basic-status").textContent = "Downloading the model to this device (about 4.2 GB).";
      $("btn-load-url").click();
      return;
    }
    const {mol,amount} = basicSelection();
    $("basic-result").textContent = "Waiting for the prediction…";
    const request={perturbations:[{type:"small_molecule",drugName:mol.name,smiles:mol.smiles,concentration:amount+" uM"}],
      sourceGenes:control.genes.filter(g=>g.expr>0).slice(0,1000),meanGlobalGenes:control.meanGlobalGenes.slice(0,1000)};
    runSingleExperiment(esc(mol.name)+" · "+amount+" µM · A549",request,control);
  });
  $("btn-toggle-loader").addEventListener("click", () => {
    const p = $("loader-panel");
    p.hidden = !p.hidden;
  });

  const onProgress = (prog) => {
    $("load-progress-wrap").hidden = false;
    const pct = prog.bytesTotal ? Math.round((prog.bytesLoaded / prog.bytesTotal) * 100) : 0;
    $("load-progress-fill").style.width = `${pct}%`;
    $("load-progress-pct").textContent = `${pct}%`;
    if (state.basicLoading) $("basic-status").textContent = pct >= 100 ? "Getting the model ready…" : "Downloading to this device: " + pct + "%.";
    $("load-progress-label").textContent =
      prog.phase === "shard"
        ? `Shard ${prog.shardIndex}/${prog.totalShards}: ${prog.shardFile}`
        : `Phase: ${prog.phase}`;
    if (prog.vram) updateVramMeter(prog.vram);
  };

  $("btn-load-url").addEventListener("click", async () => {
    if (!canLoad()) return;
    const url = $("manifest-url").value.trim();
    if (!url) {
      $("auto-detect-note").textContent = "Enter a manifest URL or choose a local model folder.";
      return;
    }
    setLoading(true);
    try {
      $("pill-model").textContent = "Model: loading...";
      $("pill-model").className = "status-pill warn";
      state.trustedCheckpoint = false;
      await bridge.loadFromUrl(url, { pleMode: state.pleMode, onProgress });
      state.trustedCheckpoint = url === HOSTED_MODEL && state.precision === "q4";
      try {
        const assetBase = new URL(".", new URL(url, location.href));
        const res = await fetch(new URL("controls_sample.json", assetBase));
        if (res.ok) {
          const controls = normalizeControlsJson(await res.json());
          for (const ctrl of controls) {
            if (!/^upstream_(tahoe|k562)_0$/.test(ctrl.id)) continue;
            const r = await fetch(new URL(`decoders/${ctrl.dataset}/mean_delta_global.json`, assetBase));
            if (!r.ok) continue;
            const deltas = new Map(Object.entries(await r.json()).map(([g,v])=>[g.toUpperCase(), Number(v)]));
            ctrl.meanGlobalGenes = ctrl.genes
              .map(({gene,expr})=>({gene,expr:Math.max(0,expr+(deltas.get(gene.toUpperCase())||0))}))
              .filter(g=>g.expr>0).sort((a,b)=>b.expr-a.expr).slice(0,1000);
          }
          const tahoe = controls.find(c => c.id === "upstream_tahoe_0" && c.meanGlobalGenes.length);
          if (tahoe) {
            state.controls = [...controls, ...DEFAULT_CONTROL_PROFILES];
            state.selectedControlId = tahoe.id;
            state.dataset = tahoe.dataset;
            initDatasets();
            initControls();
            updatePromptPreview();
          }
        }
      } catch (err) {
        console.warn("Could not load reference profiles; illustrative controls remain available.", err);
      }
      $("pill-model").textContent = "Model: loaded";
      $("pill-model").className = "status-pill ok";
      updateVramMeter();
    } catch (err) {
      $("pill-model").textContent = "Model: error";
      $("pill-model").className = "status-pill err";
      $("auto-detect-note").textContent = err?.message || String(err);
    } finally {
      if(state.basicLoading){
        const ready=bridge.modelLoaded&&state.trustedCheckpoint&&basicControl();
        $("basic-status").textContent=ready ? "Model ready. Choose Run experiment to see the prediction." : "Couldn’t get the model and example cells ready. Try again or switch to Advanced for details.";
        state.basicLoading=false;
      }
      setLoading(false);
    }
  });

  $("folder-picker").addEventListener("change", async (ev) => {
    const files = Array.from(ev.target.files || []);
    if (files.length === 0 || !canLoad()) return;
    setLoading(true);
    try {
      $("pill-model").textContent = "Model: loading...";
      state.trustedCheckpoint = false;
      await bridge.loadFromFiles(files, { pleMode: state.pleMode, onProgress });
      $("pill-model").textContent = "Model: loaded (local)";
      $("pill-model").className = "status-pill ok";
      updateVramMeter();
    } catch (err) {
      $("pill-model").textContent = "Model: error";
      $("pill-model").className = "status-pill err";
      $("auto-detect-note").textContent = err?.message || String(err);
    } finally {
      ev.target.value = "";
      setLoading(false);
    }
  });

  $("btn-fs-picker").addEventListener("click", async () => {
    if (!canLoad()) return;
    if (!window.showDirectoryPicker) {
      $("auto-detect-note").textContent = "File System Access API not supported in this browser; use folder input.";
      return;
    }
    setLoading(true);
    try {
      const dirHandle = await window.showDirectoryPicker();
      $("pill-model").textContent = "Model: loading...";
      const files = [];
      async function walk(handle, prefix = "") {
        for await (const [name, entry] of handle.entries()) {
          if (entry.kind === "file") {
            const f = await entry.getFile();
            Object.defineProperty(f, "webkitRelativePath", { value: prefix + name });
            files.push(f);
          } else if (entry.kind === "directory") {
            await walk(entry, `${prefix}${name}/`);
          }
        }
      }
      await walk(dirHandle);
      state.trustedCheckpoint = false;
      await bridge.loadFromFiles(files, { pleMode: state.pleMode, onProgress });
      $("pill-model").textContent = "Model: loaded (FS)";
      $("pill-model").className = "status-pill ok";
      updateVramMeter();
    } catch (err) {
      if (err?.name !== "AbortError") {
        $("pill-model").textContent = "Model: error";
        $("pill-model").className = "status-pill err";
        $("auto-detect-note").textContent = err?.message || String(err);
      }
    } finally {
      setLoading(false);
    }
  });

  $("mol-search").addEventListener("input", renderMoleculeList);
  $("mol-class-filter").addEventListener("change", renderMoleculeList);
  $("smiles-input").addEventListener("input", updateSmilesPreview);

  $("dose-slider").addEventListener("input", (ev) => {
    const val = Math.pow(10, parseFloat(ev.target.value));
    $("dose-number").value = val < 0.1 ? val.toFixed(3) : val < 10 ? val.toFixed(2) : val.toFixed(1);
  });
  $("dose-number").addEventListener("input", (ev) => {
    const v = parseFloat(ev.target.value);
    if (v > 0) $("dose-slider").value = Math.max(-3, Math.min(3, Math.log10(v))).toFixed(2);
  });

  $("btn-add-sm").addEventListener("click", () => {
    const drugName = $("drug-name-input").value.trim() || "Custom Compound";
    const smiles = $("smiles-input").value.trim();
    const dose = `${$("dose-number").value} ${$("dose-unit").value}`;
    state.perturbations.push({ type: "small_molecule", drugName, smiles, concentration: dose });
    renderPerturbationStack();
    updatePromptPreview();
  });

  $("btn-dose-sweep").addEventListener("click", () => {
    const drugName = $("drug-name-input").value.trim() || "Compound";
    const smiles = $("smiles-input").value.trim();
    const unit = $("dose-unit").value;
    const doses = [0.01, 0.1, 1.0, 10.0];
    doses.forEach((d) => {
      const p = [{ type: "small_molecule", drugName, smiles, concentration: `${d} ${unit}` }];
      const ctrl = activeControl();
      const sourceGenes = ctrl ? ctrl.genes.filter((g) => g.expr > 0).slice(0, 1000) : [];
      state.queue.push({
        label: `${drugName} ${d} ${unit}`,
        request: { perturbations: p, sourceGenes, meanGlobalGenes: sourceGenes },
      });
    });
    renderHistory();
    if (!state.isRunning && state.queue.length > 0) {
      const first = state.queue.shift();
      runSingleExperiment(first.label, first.request);
    }
  });

  // Modal tabs (CRISPR / Cytokine / Clinical)
  $("modal-tabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("modal-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const m = btn.dataset.modal;
      $("pane-crispr").hidden = m !== "crispr";
      $("pane-cytokine").hidden = m !== "cytokine";
      $("pane-clinical").hidden = m !== "clinical";
    });
  });

  $("btn-add-crispr").addEventListener("click", () => {
    const gene = $("crispr-gene-input").value.trim().toUpperCase();
    if (!gene) return;
    state.perturbations.push({ type: "crispr", gene, kgSentence: state.kgGenes[gene] || gene });
    $("crispr-gene-input").value = "";
    renderPerturbationStack();
    updatePromptPreview();
  });

  $("btn-add-cytokine").addEventListener("click", () => {
    const gene = $("cytokine-gene-input").value.trim().toUpperCase();
    if (!gene) return;
    state.perturbations.push({ type: "cytokine", gene, kgSentence: state.kgGenes[gene] || "" });
    $("cytokine-gene-input").value = "";
    renderPerturbationStack();
    updatePromptPreview();
  });

  $("btn-add-clinical").addEventListener("click", () => {
    const text = $("clinical-text-input").value.trim();
    if (!text) return;
    state.perturbations.push({ type: "clinical", text });
    $("clinical-text-input").value = "";
    renderPerturbationStack();
    updatePromptPreview();
  });

  $("btn-clear-stack").addEventListener("click", () => {
    state.perturbations = [];
    renderPerturbationStack();
    updatePromptPreview();
  });

  $("dataset-select").addEventListener("change", (ev) => {
    state.dataset = ev.target.value;
    updateDatasetInfo();
  });

  $("control-select").addEventListener("change", (ev) => {
    state.selectedControlId = ev.target.value;
    renderControlGenes();
    updatePromptPreview();
  });

  $("control-upload").addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const ctrl = parseCustomControlFile(file.name, text);
      state.controls.unshift(ctrl);
      state.selectedControlId = ctrl.id;
      initControls();
      updatePromptPreview();
    } catch (err) {
      $("run-status-line").textContent = `Control upload error: ${err.message}`;
    }
  });

  $("control-tabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("control-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeControlTab = btn.dataset.ctab;
      renderControlGenes();
    });
  });

  $("gene-filter-input").addEventListener("input", renderControlGenes);
  $("btn-add-gene-expr").addEventListener("click", () => {
    const gene = $("gene-filter-input").value.trim().toUpperCase();
    const ctrl = activeControl();
    if (!gene || !ctrl) return;
    if (!ctrl.genes.some((g) => g.gene === gene)) {
      ctrl.genes.unshift({ gene, expr: 3.5 });
      renderControlGenes();
      updatePromptPreview();
    }
  });

  // Levers
  $("lever-temp").addEventListener("input", (e) => ($("val-temp").textContent = Number(e.target.value).toFixed(2)));
  $("lever-topp").addEventListener("input", (e) => ($("val-topp").textContent = Number(e.target.value).toFixed(2)));
  $("lever-topk").addEventListener("input", (e) => ($("val-topk").textContent = e.target.value));
  $("lever-maxtok").addEventListener("input", (e) => ($("val-maxtok").textContent = e.target.value));
  $("btn-rand-seed").addEventListener("click", () => {
    $("lever-seed").value = Math.floor(Math.random() * 1_000_000);
  });

  $("precision-select").addEventListener("change", (ev) => {
    applyPrecision(ev.target.value);
    updateVramMeter();
  });
  $("ple-toggle").addEventListener("change", (ev) => {
    state.pleMode = ev.target.value;
    if (bridge.modelLoaded) $("auto-detect-note").textContent = "Load the model again to apply memory placement.";
    updateVramMeter();
  });

  $("raw-prompt-override").addEventListener("change", (ev) => {
    $("prompt-preview").readOnly = !ev.target.checked;
    if (!ev.target.checked) updatePromptPreview();
  });

  $("btn-run").addEventListener("click", () => runSingleExperiment());
  $("btn-abort").addEventListener("click", () => bridge.abort());

  $("toggle-raw-stream").addEventListener("change", (ev) => {
    $("raw-stream-box").hidden = !ev.target.checked;
  });

  $("chart-tabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("chart-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeChart = btn.dataset.chart;
      renderActiveChart();
    });
  });

  $("deg-table-filter").addEventListener("input", () => {
    const activeRun = state.history.find((h) => h.id === state.activeRunId);
    if (activeRun) renderDegTable(activeRun.decoded);
  });

  $("btn-clear-history").addEventListener("click", () => {
    state.history = [];
    state.queue = [];
    state.activeRunId = null;
    showBasicResult(null);
    if ($("btn-share-community")) $("btn-share-community").disabled = true;
    if ($("share-community-status")) $("share-community-status").replaceChildren();
    renderHistory();
    renderActiveChart();
  });

  $("btn-share-community")?.addEventListener("click", async () => {
    const run = state.history.find(x => x.id === state.activeRunId);
    if (!run?.community || !state.communityConnected) return;
    const button = $("btn-share-community"), status = $("share-community-status");
    button.disabled = true;
    try {
      const posted = await shareRun(run.community, compounds[run.community.compound]);
      if (!posted) return;
      const link = document.createElement("a");
      link.href = "./community.html#run-" + posted.id;
      link.textContent = posted.duplicate ? "View existing card" : "View your published card";
      status.replaceChildren(link);
    } catch (error) {
      status.textContent = error.message;
      if (error.signInPath) {
        const link = document.createElement("a");
        link.href = error.signInPath; link.target = "_blank"; link.rel = "noopener";
        link.textContent = " Sign in in a new tab, then return to this run."; status.append(link);
      }
    }
    finally { button.disabled = !state.history.find(x => x.id === state.activeRunId)?.community; }
  });

  $("btn-export-json").addEventListener("click", () => {
    const run = state.history.find((h) => h.id === state.activeRunId);
    if (!run) return;
    downloadBlob(`${run.id}.json`, JSON.stringify(run, null, 2), "application/json");
  });

  $("btn-export-csv").addEventListener("click", () => {
    const run = state.history.find((h) => h.id === state.activeRunId);
    if (!run) return;
    const lines = ["rank,sign,gene,baseline_expr,predicted_expr,predicted_lfc"];
    run.decoded.forEach((d) => {
      lines.push(`${esc(d.rank)},${esc(d.sign)},${esc(d.gene)},${d.baselineExpr},${d.predictedExpr},${d.predictedLfc}`);
    });
    downloadBlob(`${run.id}.csv`, lines.join("\n"), "text/csv");
  });
}

function downloadBlob(filename, content, type) {
  const blob = new Blob([content], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

initApp();
