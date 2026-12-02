/**
 * Bridge between CellGemma Perturbation Lab UI and `web/pkg/cellgemma_wasm.js`
 * as specified in `docs/WASM_API.md`.
 */

const CELLGEMMA_PREAMBLE =
  "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.";

export class WasmBridge {
  constructor() {
    this.wasm = null;
    this.engine = null;
    this.wasmAvailable = false;
    this.wasmError = null;
    this.modelLoaded = false;
    this.loadedDatasets = [];
    this.adapterDiag = null;
  }

  /**
   * Probe browser WebGPU adapter + attempt to load Wasm module from ./pkg/cellgemma_wasm.js
   */
  async init() {
    this.adapterDiag = await this._probeBrowserWebGpu();

    try {
      const mod = await import("../pkg/cellgemma_wasm.js");
      await mod.default();
      this.wasm = mod;
      this.engine = await mod.CellGemmaEngine.create({
        powerPreference: "high-performance",
      });
      this.wasmAvailable = true;
      this.wasmError = null;

      if (typeof this.engine.adapterInfo === "function") {
        const info = this.engine.adapterInfo();
        this.adapterDiag = { ...this.adapterDiag, ...info };
      }
    } catch (err) {
      this.wasmAvailable = false;
      this.wasmError = err?.message || String(err);
    }

    return {
      wasmAvailable: this.wasmAvailable,
      wasmError: this.wasmError,
      adapter: this.adapterDiag,
    };
  }

  async _probeBrowserWebGpu() {
    if (!("gpu" in navigator)) {
      return {
        supported: false,
        name: "WebGPU unavailable in this browser",
        vendor: "none",
        deviceType: "None",
        maxBufferSize: 0,
        maxStorageBufferBindingSize: 0,
        maxComputeWorkgroupStorageSize: 0,
        estimatedVramBytes: 8 * 1024 ** 3,
      };
    }
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) {
        return {
          supported: false,
          name: "No WebGPU GPU adapter found",
          vendor: "none",
          deviceType: "None",
          maxBufferSize: 0,
          maxStorageBufferBindingSize: 0,
          maxComputeWorkgroupStorageSize: 0,
          estimatedVramBytes: 8 * 1024 ** 3,
        };
      }
      const info = adapter.info || (await adapter.requestAdapterInfo?.()) || {};
      const limits = adapter.limits || {};
      return {
        supported: true,
        name: info.description || info.device || `${info.vendor || "GPU"} WebGPU Adapter`,
        vendor: info.vendor || "unknown",
        architecture: info.architecture || "",
        deviceType: info.deviceType || "DiscreteGpu",
        maxBufferSize: Number(limits.maxBufferSize || 0),
        maxStorageBufferBindingSize: Number(limits.maxStorageBufferBindingSize || 0),
        maxComputeWorkgroupStorageSize: Number(limits.maxComputeWorkgroupStorageSize || 0),
        estimatedVramBytes: 8573157376, // ~8.0 GiB default budget
      };
    } catch (err) {
      return {
        supported: false,
        name: `WebGPU probe error: ${err.message}`,
        vendor: "error",
        deviceType: "None",
        maxBufferSize: 0,
        maxStorageBufferBindingSize: 0,
        maxComputeWorkgroupStorageSize: 0,
        estimatedVramBytes: 8 * 1024 ** 3,
      };
    }
  }

  async prepareModelLoad() {
    // Drop the old model before allocating the new one, not after both coexist.
    if (!this.modelLoaded) return;
    this.engine?.free();
    this.engine = null;
    this.modelLoaded = false;
    this.loadedDatasets = [];
    const result = await this.init();
    if (!result.wasmAvailable) throw new Error(result.wasmError || "WebGPU reset failed");
  }
  async loadFromUrl(manifestUrl, options = {}) {
    await this.prepareModelLoad();
    if (!this.engine) {
      throw new Error(
        `Wasm engine not initialized (${this.wasmError || "web/pkg/cellgemma_wasm.js not built yet"}).`
      );
    }
    const summary = await this.engine.loadFromUrl(manifestUrl, options);
    this.modelLoaded = true;
    this.loadedDatasets = typeof this.engine.datasets === "function" ? this.engine.datasets() : [];
    return summary;
  }

  async loadFromFiles(files, options = {}) {
    await this.prepareModelLoad();
    if (!this.engine) {
      throw new Error(
        `Wasm engine not initialized (${this.wasmError || "web/pkg/cellgemma_wasm.js not built yet"}).`
      );
    }
    const summary = await this.engine.loadFromFiles(files, options);
    this.modelLoaded = true;
    this.loadedDatasets = typeof this.engine.datasets === "function" ? this.engine.datasets() : [];
    return summary;
  }

  async setPleMode(mode) {
    if (this.engine && this.modelLoaded && typeof this.engine.setPleMode === "function") {
      return await this.engine.setPleMode(mode);
    }
    return this.getVramStats(mode);
  }

  getVramStats(pleMode = "gpu") {
    if (this.engine && this.modelLoaded && typeof this.engine.vramStats === "function") {
      return this.engine.vramStats();
    }
    // Accurate architectural estimate for CellGemma-E4B Q4_0 on 8GB GPU
    const weightsBytes = 2_640 * 1024 * 1024; // ~2.58 GiB transformer + embed Q4_0
    const pleBytes = pleMode === "gpu" ? 1_710 * 1024 * 1024 : 0; // ~1.67 GiB GPU PLE vs 0 CPU-offload
    const kvCacheBytes = 289 * 1024 * 1024; // 24 unique KV layers @ 16K w/ sliding window 512
    const scratchBytes = 96 * 1024 * 1024; // FlashAttention workgroup + activations
    const budgetBytes = this.adapterDiag?.estimatedVramBytes || 8573157376;
    return {
      weightsBytes,
      pleBytes,
      kvCacheBytes,
      scratchBytes,
      totalAllocatedBytes: weightsBytes + pleBytes + kvCacheBytes + scratchBytes,
      budgetBytes,
      pleMode,
    };
  }

  buildPrompt(request) {
    if (this.engine && this.modelLoaded && typeof this.engine.buildPrompt === "function") {
      return this.engine.buildPrompt(request);
    }
    const bodyPrompt = this._formatPromptJs(request);
    const prompt = `<bos><|turn>user\n${bodyPrompt}<turn|>\n<|turn>model\n`;
    // Rough token estimate (~1.15 tokens per word/gene)
    const tokenCount = Math.ceil(prompt.split(/\s+/).length * 1.15);
    return { prompt, bodyPrompt, tokenCount };
  }

  _formatPromptJs(req) {
    if (req.rawPrompt) return req.rawPrompt;
    const pertBlocks = [];

    for (const p of req.perturbations || []) {
      if (p.type === "small_molecule") {
        pertBlocks.push(
          `Drug name: ${p.drugName}\nDrug SMILES: ${p.smiles}\nConcentration: ${p.concentration}`
        );
      } else if (p.type === "crispr") {
        pertBlocks.push(`Gene knockdown: ${(p.kgSentence || p.gene).trim()}`);
      } else if (p.type === "cytokine") {
        pertBlocks.push(`${p.gene} ${(p.kgSentence || "").trim()}`.trim());
      } else if (p.type === "clinical") {
        pertBlocks.push(p.text);
      }
    }

    const src = (req.sourceGenes || [])
      .slice(0, 1000)
      .map((g) => (typeof g === "string" ? g : g.gene).toUpperCase())
      .join(" ");
    const mg = (req.meanGlobalGenes || [])
      .slice(0, 1000)
      .map((g) => (typeof g === "string" ? g : g.gene).toUpperCase())
      .join(" ");

    return [
      CELLGEMMA_PREAMBLE,
      "",
      pertBlocks.join("\n\n"),
      "",
      `Source: ${src}`,
      "",
      `Mean Global prediction: ${mg}`,
      "Target: ",
    ].join("\n");
  }

  async generate(requestOrPrompt, config, callbacks) {
    if (!this.engine || !this.modelLoaded) {
      throw new Error(
        "Model weights are not loaded in WebGPU yet. Open Model & GPU Setup and load a checkpoint."
      );
    }
    return await this.engine.generate(requestOrPrompt, config, callbacks);
  }

  abort() {
    if (this.engine && typeof this.engine.abort === "function") {
      this.engine.abort();
    }
  }

  decodeExpression(dataset, upGenes, downGenes, controlExpr) {
    if (this.engine && this.modelLoaded && typeof this.engine.decodeExpression === "function") {
      return this.engine.decodeExpression(dataset, upGenes, downGenes, controlExpr);
    }
    return [];
  }
}
