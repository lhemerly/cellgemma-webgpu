# CellGemma WebAssembly & WebGPU JS API (`docs/WASM_API.md`)

This document specifies the JavaScript/TypeScript bindings exposed by `crates/cellgemma-wasm` into `web/pkg/` (ES module target `--target web`, zero-build-step compatible).

---

## 1. Initialization & WebGPU Adapter Diagnostics

```js
import init, {
  CellGemmaEngine,
  parseDegs,
  version,
} from "./pkg/cellgemma_wasm.js";

// 1. Initialize Wasm module (call once at startup)
await init();

// 2. Request WebGPU adapter + device and inspect limits
const engine = await CellGemmaEngine.create({
  powerPreference: "high-performance", // "high-performance" | "low-power"
});

const info = engine.adapterInfo();
/*
{
  name: string,               // e.g. "AMD Radeon RX 6600 XT (RADV NAVI23)"
  vendor: string,             // e.g. "amd"
  architecture: string,
  deviceType: string,         // "DiscreteGpu" | "IntegratedGpu" | "Cpu" | "Other"
  backend: string,            // "BrowserWebGpu"
  maxBufferSize: number,      // bytes
  maxStorageBufferBindingSize: number, // bytes
  maxComputeWorkgroupStorageSize: number, // bytes (needed for FlashAttention shared mem)
  estimatedVramBytes: number, // best-effort adapter budget (e.g. 8573157376)
}
*/
```

---

## 2. Streaming Model & Asset Loader

Supports both HTTP URL loading (e.g. `/models/cellgemma-e4b-q4/manifest.json`) and local folder selection (`FileList` / `File[]` from `<input type="file" webkitdirectory>` or File System Access API).

```ts
export type PleMode = "gpu" | "cpu";

export interface LoadOptions {
  pleMode?: PleMode; // default: "gpu" if VRAM >= 6 GiB, else "cpu"
  onProgress?: (progress: LoadProgress) => void;
}

export interface LoadProgress {
  phase: "manifest" | "assets" | "shard" | "ready";
  shardIndex: number;
  totalShards: number;
  shardFile: string;
  bytesLoaded: number;
  bytesTotal: number;
  vram: VramStats;
}

export interface VramStats {
  weightsBytes: number;
  pleBytes: number;         // ~1.71 GB in "gpu" mode, 0 in "cpu" mode
  kvCacheBytes: number;     // ~289 MB for 24 unique KV layers @ 16K w/ sliding window
  scratchBytes: number;     // activations + FlashAttention buffers
  totalAllocatedBytes: number;
  budgetBytes: number;
  pleMode: PleMode;
}
```

### Methods
- `await engine.loadFromUrl(manifestUrl: string, options?: LoadOptions): Promise<ModelSummary>`
  Fetches `manifest.json`, `tokenizer.json`, `decoders/<dataset>/*`, and streams each `shard-*.bin` directly into `wgpu::Buffer` (dropping the JS `ArrayBuffer` after upload to keep JS heap low).
- `await engine.loadFromFiles(files: FileList | File[], options?: LoadOptions): Promise<ModelSummary>`
  Reads `manifest.json` and referenced shards/assets from user-selected local files.
- `engine.setPleMode(mode: PleMode): Promise<VramStats>` (or switches at load time; if already loaded, moves PLE tables or drops GPU PLE buffers).
- `engine.vramStats(): VramStats`
- `engine.isLoaded(): boolean`
- `engine.datasets(): string[]` — returns loaded Stage 2 decoder dataset names (`["dong", "emeraldbay", ..., "vcc"]`).

---

## 3. Experiment Prompt Builder

Builds the exact non-conversational CellGemma prompt (`<bos><|turn|>user\n{prompt}<turn|>\n<|turn|>model\n`).

```ts
export type Perturbation =
  | {
      type: "small_molecule";
      drugName: string;
      smiles: string;
      concentration: string; // e.g. "0.5 uM"
    }
  | {
      type: "crispr";
      gene: string;
      kgSentence?: string;   // optional; looked up from kg_sentences.json if omitted
    }
  | {
      type: "cytokine";
      gene: string;
      kgSentence?: string;
    }
  | {
      type: "clinical";
      text: string;
    };

export interface GeneExpr {
  gene: string;
  expr: number;
}

export interface ExperimentRequest {
  perturbations: Perturbation[];
  sourceGenes: GeneExpr[] | string[];     // top 1000 nonzero log1p HGNC genes (sorted desc if GeneExpr[])
  meanGlobalGenes: GeneExpr[] | string[]; // top 1000 genes of max(0, control + mean_delta_global)
  rawPrompt?: string;                     // if provided, skips template assembly and tokenizes rawPrompt directly
}

export interface PromptResult {
  prompt: string;       // full formatted prompt including turn tokens
  bodyPrompt: string;   // user-visible prompt body without <bos><|turn|>... wrapper
  tokenCount: number;
}
```

- `engine.buildPrompt(request: ExperimentRequest): PromptResult`
- `engine.tokenize(text: string): Uint32Array`

---

## 4. Async Token-Streaming Generation

```ts
export interface GenConfig {
  temperature?: number;   // default: 0.7
  topP?: number;          // default: 0.95
  topK?: number;          // default: 40 (0 = disabled)
  maxNewTokens?: number;  // default: 2048 (up to 8192)
  seed?: number;          // default: random u64
}

export interface TokenEvent {
  tokenId: number;
  text: string;
  step: number;
  prefillTokens: number;
  prefillMs: number;
  prefillTokPerSec: number;
  decodeTokPerSec: number;
  vram: VramStats;
}

export interface DegEvent {
  sign: "+" | "-";
  gene: string;
  rank: number; // 1-based within up or down list
}

export interface GenerationCallbacks {
  onPrefillProgress?: (doneTokens: number, totalTokens: number) => void;
  onToken?: (ev: TokenEvent) => void;
  onDeg?: (ev: DegEvent) => void;
}

export interface GenerationResult {
  text: string;
  upGenes: string[];
  downGenes: string[];
  tokenCount: number;
  prefillTokens: number;
  prefillMs: number;
  decodeMs: number;
  prefillTokPerSec: number;
  decodeTokPerSec: number;
  stoppedReason: "eos" | "max_tokens" | "aborted";
  vram: VramStats;
}
```

### Methods
- `await engine.generate(requestOrPrompt: ExperimentRequest | string, config?: GenConfig, callbacks?: GenerationCallbacks): Promise<GenerationResult>`
  Yields back to the browser event loop between tokens (`requestAnimationFrame` / microtask) so the UI stays 60fps responsive while streaming DEGs and updating charts.
- `engine.abort(): void`
  Signals an in-flight `generate()` call to stop cleanly after the current step.

---

## 5. Stage 2 `ExpressionDecoder` & Utilities

```ts
export interface DecodedGene {
  gene: string;
  sign: "+" | "-";
  rank: number;         // 1-based rank in upGenes or downGenes
  baselineExpr: number; // control log1p expression
  predictedExpr: number;
  predictedLfc: number; // predictedExpr - baselineExpr (or log2 fold change per decoder)
}
```

- `engine.decodeExpression(dataset: string, upGenes: string[], downGenes: string[], controlExpr: Record<string, number>): DecodedGene[]`
  Runs the 12-dim MLP (`BatchNorm1d(13)` -> `3x(Linear+ReLU)` -> `Linear(32, 1)` + clamped exponential scaling) for any of the 13 datasets.
- `parseDegs(text: string): { upGenes: string[], downGenes: string[] }`
  Standalone helper to parse `+GENE` / `-GENE` tokens from model output.
