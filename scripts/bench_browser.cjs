// Run against the local static server. Set PLAYWRIGHT_MODULE to playwright or playwright-core.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const base = process.env.BENCH_URL || "http://127.0.0.1:18760";
const precisions = (process.env.BENCH_PRECISIONS || "q4,q8").split(",");
const verbose = process.env.BENCH_VERBOSE === "1";
async function main() {
  for (const precision of precisions) {
    const browser = await chromium.launch({
      executablePath: process.env.BROWSER_EXECUTABLE,
      args: (process.env.BROWSER_FLAGS || "").split(" ").filter(Boolean),
    });
    try {
      const page = await browser.newPage();
      page.on("pageerror", e => console.error("pageerror:", e.stack || e.message));
      if (verbose) page.on("console", m => console.error(m.text()));
      await page.goto(base);
      await page.waitForFunction(() => document.querySelector("#pill-wasm")?.textContent === "Wasm: ready");
      await page.selectOption("#precision-select", "bf16");
      assert.match(await page.inputValue("#manifest-url"), /bf16\/manifest\.json$/);
      assert.equal(await page.inputValue("#ple-toggle"), "gpu");
      assert.equal(await page.isDisabled("#ple-toggle"), true);
      await page.selectOption("#precision-select", precision);
      assert.equal(await page.inputValue("#ple-toggle"), "cpu");
      const path = await page.inputValue("#manifest-url");
      assert.ok(path.includes("-" + precision + "/manifest.json"));
      // Import the same bridge and feed identical short smoke prompts to both precision modes.
      const report = await page.evaluate(async ({ path, verbose }) => {
        const { WasmBridge } = await import("/js/wasm_bridge.js");
        const bridge = new WasmBridge();
        const diag = await bridge.init();
        if (!diag.wasmAvailable) throw Error(diag.wasmError);
        const browserAdapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        const t = performance.now();
        const loaded = await bridge.loadFromUrl(path, {
          pleMode: "cpu",
          onProgress(p) { if (verbose && p.shardIndex % 8 === 0) console.log("loaded shard", p.shardIndex); },
        });
        const loadSeconds = (performance.now() - t) / 1000;
        const results = [];
        for (let i = 0; i < 3; i++) {
          const r = await bridge.generate({
            sourceGenes: ["ACTB", "GAPDH"], meanGlobalGenes: ["ACTB", "GAPDH"], perturbations: [],
          }, { temperature: 0, maxNewTokens: 16, seed: 42 }, {});
          results.push({ prefillTokens:r.prefillTokens, prefillTokPerSec:r.prefillTokPerSec,
            decodeTokens:r.tokenCount, decodeTokPerSec:r.decodeTokPerSec, stoppedReason:r.stoppedReason });
        }
        return { vendor: browserAdapter.info.vendor, architecture: browserAdapter.info.architecture,
          loadSeconds, bytes:loaded.vram.totalAllocatedBytes, results };
      }, { path, verbose });
      assert.ok(report.results.every(x => x.prefillTokens === 86 && x.decodeTokens > 0));
      console.log(JSON.stringify({ precision, ...report }));
    } finally { await browser.close(); }
  }
}
main().catch(e => {console.error(e); process.exitCode=1;});
