import { WasmBridge } from "../js/wasm_bridge.js";
import { checkCheckpoint, validatePlan } from "./contract.js";

const bridge = new WasmBridge();
const $ = name => document.getElementById(`agent-${name}`);
const hostedUrl = "https://huggingface.co/lhemerly/cellgemma-e4b-q4-webgpu/resolve/main/manifest.json";
let plan = null, loadedPrecision = null, result = null, loading = false, running = false;
let fixtures;
const err = e => e?.message || String(e);
const getJSON = async url => {
  const res = await fetch(url);
  if (!res.ok) throw Error(`Could not read ${url}: HTTP ${res.status}`);
  return res.json();
};
function renderButtons() {
  const busy = loading || running;
  $("plan").disabled = busy;
  $("example").disabled = busy;
  $("weights").disabled = busy || !plan;
  $("hosted").disabled = busy || plan?.precision !== "q4";
  $("run").disabled = busy || !plan || loadedPrecision !== plan.precision;
  $("cancel").disabled = !running;
  $("export").disabled = busy || !result;
}
function clearResult() {
  result = null;
  $("result").hidden = true;
  $("result").textContent = "";
}
function showPlan(value) {
  plan = validatePlan(value);
  clearResult();
  $("status").textContent = "Nothing has run yet. Review the plan, then click Run.";
  $("plan-status").textContent = "Runtime smoke test. No biological interpretation.";
  $("review").replaceChildren();
  for (const [label, value] of [
    ["Example", plan.example], ["Weights", plan.precision.toUpperCase()],
    ["Seed", plan.seed], ["Maximum new tokens", plan.maxNewTokens], ["Sampling", "Greedy"],
  ]) {
    const term = document.createElement("dt"), info = document.createElement("dd");
    term.textContent = label; info.textContent = value; $("review").append(term, info);
  }
  $("model-status").textContent = loadedPrecision === plan.precision
    ? `${loadedPrecision.toUpperCase()} is already loaded.` : "Choose weights that match the plan.";
  renderButtons();
}

async function openPlan(read) {
  try { showPlan(await read()); }
  catch (e) {
    plan = null;
    clearResult();
    $("review").replaceChildren();
    $("model-status").textContent = "Open a valid plan first.";
    $("plan-status").textContent = err(e);
    renderButtons();
  }
}
$("example").onclick = () => openPlan(() => getJSON("./agent/example.run.json"));
$("plan").onchange = async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) await openPlan(async () => {
    if (file.size > 8192) throw Error("Run plan exceeds 8 KiB.");
    return JSON.parse(await file.text());
  });
};

async function loadWeights(manifest, load) {
  if (loading || running || !plan) return;
  const selected = plan;
  loading = true;
  renderButtons();
  $("model-status").textContent = "Opening checkpoint…";
  try {
    checkCheckpoint(await manifest(), selected);
    if (!bridge.engine) {
      const diag = await bridge.init();
      if (!diag.wasmAvailable) throw Error(diag.wasmError || "WebGPU is unavailable.");
    }
    loadedPrecision = null;
    await load({
      pleMode: selected.precision === "bf16" ? "gpu" : "cpu",
      onProgress(p) {
        $("model-status").textContent = `Loaded shard ${p.shardIndex} of ${p.totalShards}`;
      },
    });
    loadedPrecision = selected.precision;
    $("model-status").textContent = `${selected.precision.toUpperCase()} loaded. Ready to run.`;
  } catch (e) { $("model-status").textContent = err(e); }
  finally { loading = false; renderButtons(); }
}

$("hosted").onclick = () => loadWeights(() => getJSON(hostedUrl), opts => bridge.loadFromUrl(hostedUrl, opts));
$("weights").onchange = async evt => {
  const files = [...evt.target.files];
  evt.target.value = "";
  if (!files.length) return;
  const manifests = files.filter(x => x.name === "manifest.json");
  if (manifests.length !== 1) {
    $("model-status").textContent = "Select one folder containing a single manifest.json.";
    return;
  }
  await loadWeights(async () => JSON.parse(await manifests[0].text()), opts => bridge.loadFromFiles(files, opts));
};

$("run").onclick = async () => {
  if (!plan || loadedPrecision !== plan.precision || running || loading) return;
  const selected = plan;
  running = true;
  clearResult();
  renderButtons();
  $("status").textContent = "Running on this device…";
  try {
    fixtures ||= await getJSON("./agent/fixtures.json");
    const r = await bridge.generate(fixtures[selected.example].prompt, {
      seed: selected.seed, maxNewTokens: selected.maxNewTokens, temperature: 0, topK: 40, topP: 0.95,
    }, {
      onPrefillProgress(n, total) { $("status").textContent = `Prefill: ${n}/${total} tokens`; },
      onToken(ev) { $("status").textContent = `Decoding: ${ev.step + 1} tokens`; },
    });
    result = {version:1,run:selected,backend:"webgpu",status:r.stoppedReason === "aborted" ? "cancelled" : "completed",
      metrics:{inputTokens:r.prefillTokens,outputTokens:r.tokenCount,
        prefillTokensPerSecond:r.prefillTokPerSec,decodeTokensPerSecond:r.decodeTokPerSec,
        engineGpuBytes:r.vram.totalAllocatedBytes},
      text:r.text};
    $("status").textContent = result.status === "completed" ? "Run completed." : "Run cancelled.";
    $("result").textContent = JSON.stringify(result,null,2);
    $("result").hidden = false;
  } catch (e) { $("status").textContent = err(e); }
  finally { running = false; renderButtons(); }
};
$("cancel").onclick = () => bridge.abort();
$("export").onclick = () => {
  if (!result) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(result,null,2)+"\n"],{type:"application/json"}));
  const a = document.createElement("a");
  a.href = url; a.download = "result.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
renderButtons();
