/* tslint:disable */
/* eslint-disable */

export class CellGemmaEngine {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    abort(): void;
    adapterInfo(): any;
    buildPrompt(request: any): any;
    static create(options?: any | null): Promise<CellGemmaEngine>;
    datasets(): any;
    decodeExpression(dataset: string, up_genes: any, down_genes: any, control_expr: any): any;
    generate(request_or_prompt: any, config?: any | null, callbacks?: any | null): Promise<any>;
    isLoaded(): boolean;
    loadFromFiles(files: any, options?: any | null): Promise<any>;
    loadFromUrl(manifest_url: string, options?: any | null): Promise<any>;
    tokenize(text: string): Uint32Array;
    vramStats(): any;
}

export function parseDegs(text: string): any;

export function version(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_cellgemmaengine_free: (a: number, b: number) => void;
    readonly cellgemmaengine_abort: (a: number) => void;
    readonly cellgemmaengine_adapterInfo: (a: number) => [number, number, number];
    readonly cellgemmaengine_buildPrompt: (a: number, b: any) => [number, number, number];
    readonly cellgemmaengine_create: (a: number) => any;
    readonly cellgemmaengine_datasets: (a: number) => [number, number, number];
    readonly cellgemmaengine_decodeExpression: (a: number, b: number, c: number, d: any, e: any, f: any) => [number, number, number];
    readonly cellgemmaengine_generate: (a: number, b: any, c: number, d: number) => any;
    readonly cellgemmaengine_isLoaded: (a: number) => number;
    readonly cellgemmaengine_loadFromFiles: (a: number, b: any, c: number) => any;
    readonly cellgemmaengine_loadFromUrl: (a: number, b: number, c: number, d: number) => any;
    readonly cellgemmaengine_tokenize: (a: number, b: number, c: number) => [number, number, number, number];
    readonly cellgemmaengine_vramStats: (a: number) => [number, number, number];
    readonly parseDegs: (a: number, b: number) => [number, number, number];
    readonly version: () => [number, number];
    readonly wasm_bindgen__convert__closures_____invoke__h0531fd743f4bc429: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen__convert__closures_____invoke__h8c223939539c9d7c: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen__convert__closures_____invoke__hbb3d1cbca03b01c0: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
