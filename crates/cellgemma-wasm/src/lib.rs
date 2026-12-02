use cellgemma_core::decoder::ExpressionDecoder;
use cellgemma_core::deg::{parse_degs, StreamingDegParser};
use cellgemma_core::manifest::Q4Manifest;
use cellgemma_core::prompt::{build_prompt, ExperimentRequest};
use cellgemma_core::sampler::{sample_token, SamplerConfig, SplitMix64};
use cellgemma_core::tokenizer::CellGemmaTokenizer;
use cellgemma_wgpu::model::{VramStats, MAX_PREFILL_CHUNK};
use cellgemma_wgpu::{Gemma4GpuModel, Gemma4WeightsBuilder, GpuContext, PleMode};
use js_sys::{Array, Function, Reflect, Uint8Array};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen(js_name = parseDegs)]
pub fn parse_degs_js(text: &str) -> Result<JsValue, JsValue> {
    let parsed = parse_degs(text);
    #[derive(Serialize)]
    struct Out {
        #[serde(rename = "upGenes")]
        up_genes: Vec<String>,
        #[serde(rename = "downGenes")]
        down_genes: Vec<String>,
    }
    serde_wasm_bindgen::to_value(&Out {
        up_genes: parsed.up_genes,
        down_genes: parsed.down_genes,
    })
    .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[derive(Deserialize, Default)]
struct CreateOptions {
    #[serde(rename = "powerPreference")]
    power_preference: Option<String>,
}

#[derive(Deserialize, Default)]
struct GenConfigJs {
    temperature: Option<f32>,
    #[serde(rename = "topP")]
    top_p: Option<f32>,
    #[serde(rename = "topK")]
    top_k: Option<usize>,
    #[serde(rename = "maxNewTokens")]
    max_new_tokens: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct LoadProgressJs {
    phase: String,
    #[serde(rename = "shardIndex")]
    shard_index: usize,
    #[serde(rename = "totalShards")]
    total_shards: usize,
    #[serde(rename = "shardFile")]
    shard_file: String,
    #[serde(rename = "bytesLoaded")]
    bytes_loaded: u64,
    #[serde(rename = "bytesTotal")]
    bytes_total: u64,
    vram: VramStats,
}

#[derive(Serialize)]
struct ModelSummaryJs {
    #[serde(rename = "modelId")]
    model_id: String,
    #[serde(rename = "vocabSize")]
    vocab_size: usize,
    datasets: Vec<String>,
    vram: VramStats,
}

#[derive(Serialize)]
struct PromptResultJs {
    prompt: String,
    #[serde(rename = "bodyPrompt")]
    body_prompt: String,
    #[serde(rename = "tokenCount")]
    token_count: usize,
}

#[derive(Serialize)]
struct TokenEventJs {
    #[serde(rename = "tokenId")]
    token_id: u32,
    text: String,
    step: usize,
    #[serde(rename = "prefillTokens")]
    prefill_tokens: usize,
    #[serde(rename = "prefillMs")]
    prefill_ms: f64,
    #[serde(rename = "prefillTokPerSec")]
    prefill_tok_per_sec: f64,
    #[serde(rename = "decodeTokPerSec")]
    decode_tok_per_sec: f64,
    vram: VramStats,
}

#[derive(Serialize)]
struct GenerationResultJs {
    text: String,
    #[serde(rename = "upGenes")]
    up_genes: Vec<String>,
    #[serde(rename = "downGenes")]
    down_genes: Vec<String>,
    #[serde(rename = "tokenCount")]
    token_count: usize,
    #[serde(rename = "prefillTokens")]
    prefill_tokens: usize,
    #[serde(rename = "prefillMs")]
    prefill_ms: f64,
    #[serde(rename = "decodeMs")]
    decode_ms: f64,
    #[serde(rename = "prefillTokPerSec")]
    prefill_tok_per_sec: f64,
    #[serde(rename = "decodeTokPerSec")]
    decode_tok_per_sec: f64,
    #[serde(rename = "stoppedReason")]
    stopped_reason: String,
    vram: VramStats,
}

struct EngineInner {
    ctx: Arc<GpuContext>,
    model: Option<Gemma4GpuModel>,
    tokenizer: Option<CellGemmaTokenizer>,
    kg_sentences: Option<HashMap<String, String>>,
    decoders: HashMap<String, ExpressionDecoder>,
    datasets: Vec<String>,
    abort_flag: Arc<AtomicBool>,
}

#[wasm_bindgen]
pub struct CellGemmaEngine {
    inner: Rc<RefCell<EngineInner>>,
}

#[wasm_bindgen]
impl CellGemmaEngine {
    pub async fn create(options: Option<JsValue>) -> Result<CellGemmaEngine, JsValue> {
        std::panic::set_hook(Box::new(|info| {
            web_sys::console::error_1(&JsValue::from_str(&info.to_string()));
        }));
        let opts: CreateOptions = match options {
            Some(v) if !v.is_undefined() && !v.is_null() => {
                serde_wasm_bindgen::from_value(v).unwrap_or_default()
            }
            _ => CreateOptions::default(),
        };
        let high_perf = opts.power_preference.as_deref() != Some("low-power");
        let ctx = GpuContext::new(high_perf)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(CellGemmaEngine {
            inner: Rc::new(RefCell::new(EngineInner {
                ctx: Arc::new(ctx),
                model: None,
                tokenizer: None,
                kg_sentences: None,
                decoders: HashMap::new(),
                datasets: Vec::new(),
                abort_flag: Arc::new(AtomicBool::new(false)),
            })),
        })
    }

    #[wasm_bindgen(js_name = adapterInfo)]
    pub fn adapter_info(&self) -> Result<JsValue, JsValue> {
        let inner = self.inner.borrow();
        serde_wasm_bindgen::to_value(&inner.ctx.summary)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = isLoaded)]
    pub fn is_loaded(&self) -> bool {
        self.inner.borrow().model.is_some()
    }

    pub fn datasets(&self) -> Result<JsValue, JsValue> {
        let inner = self.inner.borrow();
        serde_wasm_bindgen::to_value(&inner.datasets)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = vramStats)]
    pub fn vram_stats(&self) -> Result<JsValue, JsValue> {
        let inner = self.inner.borrow();
        let stats = if let Some(ref m) = inner.model {
            m.vram_stats()
        } else {
            VramStats {
                weights_bytes: 0,
                ple_bytes: 0,
                kv_cache_bytes: 0,
                scratch_bytes: 0,
                total_allocated_bytes: 0,
                budget_bytes: inner.ctx.summary.estimated_vram_bytes,
                ple_mode: PleMode::Gpu,
            }
        };
        serde_wasm_bindgen::to_value(&stats).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = loadFromUrl)]
    pub async fn load_from_url(
        &self,
        manifest_url: String,
        options: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let (ple_mode, on_progress) = parse_load_options(options, &self.inner.borrow().ctx);
        let base_url = manifest_url
            .rsplit_once('/')
            .map(|(b, _)| b.to_string())
            .unwrap_or_default();

        let manifest_bytes = fetch_bytes(&manifest_url).await?;
        let manifest: Q4Manifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| JsValue::from_str(&format!("manifest.json parse error: {e}")))?;

        let ctx = self.inner.borrow().ctx.clone();
        let mut builder = Gemma4WeightsBuilder::new(ctx.clone(), manifest.clone(), ple_mode);

        let tok_url = join_url(&base_url, &manifest.assets.tokenizer);
        let tok_bytes = fetch_bytes(&tok_url).await?;
        let tokenizer = CellGemmaTokenizer::from_json_bytes(&tok_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;

        let kg_url = join_url(&base_url, &manifest.assets.kg_sentences);
        let kg_sentences = if let Ok(bytes) = fetch_bytes(&kg_url).await {
            serde_json::from_slice::<HashMap<String, String>>(&bytes)
                .ok()
                .map(|m| m.into_iter().map(|(k, v)| (k.to_uppercase(), v)).collect())
        } else {
            None
        };

        let mut decoders = HashMap::new();
        for ds in &manifest.assets.datasets {
            let dec_base = join_url(&base_url, &format!("{}/{ds}", manifest.assets.decoders_dir));
            if let (Ok(cfg), Ok(st), Ok(md)) = (
                fetch_bytes(&join_url(&dec_base, "config.json")).await,
                fetch_bytes(&join_url(&dec_base, "model.safetensors")).await,
                fetch_bytes(&join_url(&dec_base, "mean_delta_global.json")).await,
            ) {
                if let Ok(dec) = ExpressionDecoder::from_bytes(ds, &cfg, &st, &md) {
                    decoders.insert(ds.clone(), dec);
                }
            }
        }

        let total_shards = manifest.shards.len();
        let mut bytes_loaded = 0u64;
        let bytes_total = manifest.total_bytes;
        for (idx, shard) in manifest.shards.iter().enumerate() {
            let shard_url = join_url(&base_url, &shard.file);
            let shard_bytes = fetch_bytes(&shard_url).await?;
            ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let applied = builder.ingest_shard(&shard.file, &shard_bytes);
            let oom = ctx.device.pop_error_scope().await;
            let validation = ctx.device.pop_error_scope().await;
            if let Some(error) = oom.or(validation) {
                return Err(JsValue::from_str(&format!("GPU could not load {}: {error}", shard.file)));
            }
            applied.map_err(|e| JsValue::from_str(&e.to_string()))?;
            bytes_loaded += shard.bytes;
            emit_progress(
                &on_progress,
                LoadProgressJs {
                    phase: "shard".to_string(),
                    shard_index: idx + 1,
                    total_shards,
                    shard_file: shard.file.clone(),
                    bytes_loaded,
                    bytes_total,
                    vram: builder.vram_so_far(),
                },
            );
        }

        let model = builder
            .build(16384)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let vram = model.vram_stats();
        let vocab_size = tokenizer.vocab_size();
        let datasets = manifest.assets.datasets.clone();

        {
            let mut inner = self.inner.borrow_mut();
            inner.model = Some(model);
            inner.tokenizer = Some(tokenizer);
            inner.kg_sentences = kg_sentences;
            inner.decoders = decoders;
            inner.datasets = datasets.clone();
        }

        serde_wasm_bindgen::to_value(&ModelSummaryJs {
            model_id: manifest.model_id,
            vocab_size,
            datasets,
            vram,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = loadFromFiles)]
    pub async fn load_from_files(
        &self,
        files: JsValue,
        options: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let (ple_mode, on_progress) = parse_load_options(options, &self.inner.borrow().ctx);
        let file_map = collect_file_map(&files)?;

        let manifest_file = file_map
            .get("manifest.json")
            .ok_or_else(|| JsValue::from_str("Missing manifest.json in selected files"))?;
        let manifest_bytes = read_file_bytes(manifest_file).await?;
        let manifest: Q4Manifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| JsValue::from_str(&format!("manifest.json parse error: {e}")))?;

        let tok_file = find_file(&file_map, &manifest.assets.tokenizer)
            .ok_or_else(|| JsValue::from_str("Missing tokenizer.json in selected files"))?;
        let tok_bytes = read_file_bytes(tok_file).await?;
        let tokenizer = CellGemmaTokenizer::from_json_bytes(&tok_bytes)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;

        let kg_sentences = if let Some(f) = find_file(&file_map, &manifest.assets.kg_sentences) {
            read_file_bytes(f).await.ok().and_then(|bytes| {
                serde_json::from_slice::<HashMap<String, String>>(&bytes)
                    .ok()
                    .map(|m| m.into_iter().map(|(k, v)| (k.to_uppercase(), v)).collect())
            })
        } else {
            None
        };

        let mut decoders = HashMap::new();
        for ds in &manifest.assets.datasets {
            let pfx = format!("{}/{ds}", manifest.assets.decoders_dir);
            if let (Some(cf), Some(sf), Some(mf)) = (
                find_file(&file_map, &format!("{pfx}/config.json")),
                find_file(&file_map, &format!("{pfx}/model.safetensors")),
                find_file(&file_map, &format!("{pfx}/mean_delta_global.json")),
            ) {
                if let (Ok(cb), Ok(sb), Ok(mb)) = (
                    read_file_bytes(cf).await,
                    read_file_bytes(sf).await,
                    read_file_bytes(mf).await,
                ) {
                    if let Ok(dec) = ExpressionDecoder::from_bytes(ds, &cb, &sb, &mb) {
                        decoders.insert(ds.clone(), dec);
                    }
                }
            }
        }

        let ctx = self.inner.borrow().ctx.clone();
        let mut builder = Gemma4WeightsBuilder::new(ctx.clone(), manifest.clone(), ple_mode);
        let total_shards = manifest.shards.len();
        let mut bytes_loaded = 0u64;
        let bytes_total = manifest.total_bytes;

        for (idx, shard) in manifest.shards.iter().enumerate() {
            let f = find_file(&file_map, &shard.file)
                .ok_or_else(|| JsValue::from_str(&format!("Missing shard {}", shard.file)))?;
            let shard_bytes = read_file_bytes(f).await?;
            ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let applied = builder.ingest_shard(&shard.file, &shard_bytes);
            let oom = ctx.device.pop_error_scope().await;
            let validation = ctx.device.pop_error_scope().await;
            if let Some(error) = oom.or(validation) {
                return Err(JsValue::from_str(&format!("GPU could not load {}: {error}", shard.file)));
            }
            applied.map_err(|e| JsValue::from_str(&e.to_string()))?;
            bytes_loaded += shard.bytes;
            emit_progress(
                &on_progress,
                LoadProgressJs {
                    phase: "shard".to_string(),
                    shard_index: idx + 1,
                    total_shards,
                    shard_file: shard.file.clone(),
                    bytes_loaded,
                    bytes_total,
                    vram: builder.vram_so_far(),
                },
            );
        }

        let model = builder
            .build(16384)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let vram = model.vram_stats();
        let vocab_size = tokenizer.vocab_size();
        let datasets = manifest.assets.datasets.clone();

        {
            let mut inner = self.inner.borrow_mut();
            inner.model = Some(model);
            inner.tokenizer = Some(tokenizer);
            inner.kg_sentences = kg_sentences;
            inner.decoders = decoders;
            inner.datasets = datasets.clone();
        }

        serde_wasm_bindgen::to_value(&ModelSummaryJs {
            model_id: manifest.model_id,
            vocab_size,
            datasets,
            vram,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = buildPrompt)]
    pub fn build_prompt_js(&self, request: JsValue) -> Result<JsValue, JsValue> {
        let req: ExperimentRequest = serde_wasm_bindgen::from_value(request)
            .map_err(|e| JsValue::from_str(&format!("Invalid ExperimentRequest: {e}")))?;
        let inner = self.inner.borrow();
        let (prompt, body_prompt) = build_prompt(&req, inner.kg_sentences.as_ref());
        let token_count = inner
            .tokenizer
            .as_ref()
            .map(|t| t.encode(&prompt).len())
            .unwrap_or(0);
        serde_wasm_bindgen::to_value(&PromptResultJs {
            prompt,
            body_prompt,
            token_count,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, JsValue> {
        let inner = self.inner.borrow();
        let tok = inner
            .tokenizer
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Model/tokenizer not loaded"))?;
        Ok(tok.encode(text))
    }

    pub fn abort(&self) {
        self.inner.borrow().abort_flag.store(true, Ordering::SeqCst);
    }

    pub async fn generate(
        &self,
        request_or_prompt: JsValue,
        config: Option<JsValue>,
        callbacks: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let gen_cfg: GenConfigJs = match config {
            Some(v) if !v.is_undefined() && !v.is_null() => {
                serde_wasm_bindgen::from_value(v).unwrap_or_default()
            }
            _ => GenConfigJs::default(),
        };

        let on_prefill = get_cb(&callbacks, "onPrefillProgress");
        let on_token = get_cb(&callbacks, "onToken");
        let on_deg = get_cb(&callbacks, "onDeg");

        let prompt_str = if let Some(s) = request_or_prompt.as_string() {
            s
        } else {
            let req: ExperimentRequest = serde_wasm_bindgen::from_value(request_or_prompt)
                .map_err(|e| JsValue::from_str(&format!("Invalid request: {e}")))?;
            let inner = self.inner.borrow();
            build_prompt(&req, inner.kg_sentences.as_ref()).0
        };

        let (prompt_ids, abort_flag) = {
            let inner = self.inner.borrow();
            inner.abort_flag.store(false, Ordering::SeqCst);
            let tok = inner
                .tokenizer
                .as_ref()
                .ok_or_else(|| JsValue::from_str("Model not loaded"))?;
            if inner.model.is_none() {
                return Err(JsValue::from_str("Model not loaded"));
            }
            (tok.encode(&prompt_str), inner.abort_flag.clone())
        };

        let prefill_tokens = prompt_ids.len();
        let t0 = now_ms();

        {
            let inner = self.inner.borrow();
            inner.model.as_ref().unwrap().reset_kv_cache();
        }

        let mut pos = 0usize;
        let mut last_logits = Vec::new();
        while pos < prefill_tokens {
            if abort_flag.load(Ordering::SeqCst) {
                break;
            }
            let end = (pos + MAX_PREFILL_CHUNK).min(prefill_tokens);
            let is_last = end == prefill_tokens;
            let fut = {
                let mut inner = self.inner.borrow_mut();
                let mut m = inner.model.take().unwrap();
                drop(inner);
                let res = m.forward_chunk(&prompt_ids[pos..end], pos, is_last).await;
                self.inner.borrow_mut().model = Some(m);
                res
            };
            if let Some(logits) = fut.map_err(|e| JsValue::from_str(&e.to_string()))? {
                last_logits = logits;
            }
            pos = end;
            if let Some(ref cb) = on_prefill {
                let _ = cb.call2(
                    &JsValue::NULL,
                    &JsValue::from_f64(pos as f64),
                    &JsValue::from_f64(prefill_tokens as f64),
                );
            }
            yield_to_browser().await;
        }

        let prefill_ms = (now_ms() - t0).max(0.001);
        let prefill_tok_per_sec = (prefill_tokens as f64) / (prefill_ms / 1000.0);

        let sampler_cfg = SamplerConfig {
            temperature: gen_cfg.temperature.unwrap_or(0.7),
            top_p: gen_cfg.top_p.unwrap_or(0.95),
            top_k: gen_cfg.top_k.unwrap_or(40),
            seed: gen_cfg.seed.unwrap_or_else(|| (now_ms() * 1000.0) as u64),
        };
        let max_new = gen_cfg.max_new_tokens.unwrap_or(2048);
        let mut rng = SplitMix64::new(sampler_cfg.seed);

        let mut deg_parser = StreamingDegParser::new();
        let mut generated_ids = Vec::new();
        let mut stopped_reason = "max_tokens".to_string();
        let t_dec_start = now_ms();

        if !abort_flag.load(Ordering::SeqCst) && !last_logits.is_empty() {
            let mut next_tok = sample_token(&last_logits, &sampler_cfg, &mut rng);
            for step in 0..max_new {
                if abort_flag.load(Ordering::SeqCst) {
                    stopped_reason = "aborted".to_string();
                    break;
                }
                let (is_stop, piece, vram) = {
                    let inner = self.inner.borrow();
                    let tok = inner.tokenizer.as_ref().unwrap();
                    let vram = inner.model.as_ref().unwrap().vram_stats();
                    (
                        tok.is_stop_token(next_tok),
                        tok.decode_token(next_tok, true),
                        vram,
                    )
                };
                if is_stop {
                    stopped_reason = "eos".to_string();
                    break;
                }

                generated_ids.push(next_tok);
                let new_degs = deg_parser.push(&piece);
                if let Some(ref cb) = on_deg {
                    for d in new_degs {
                        if let Ok(jv) = serde_wasm_bindgen::to_value(&d) {
                            let _ = cb.call1(&JsValue::NULL, &jv);
                        }
                    }
                }

                let elapsed_s = ((now_ms() - t_dec_start) / 1000.0).max(1e-6);
                if let Some(ref cb) = on_token {
                    let ev = TokenEventJs {
                        token_id: next_tok,
                        text: piece,
                        step,
                        prefill_tokens,
                        prefill_ms,
                        prefill_tok_per_sec,
                        decode_tok_per_sec: (step + 1) as f64 / elapsed_s,
                        vram,
                    };
                    if let Ok(jv) = serde_wasm_bindgen::to_value(&ev) {
                        let _ = cb.call1(&JsValue::NULL, &jv);
                    }
                }

                yield_to_browser().await;

                let mut m = self.inner.borrow_mut().model.take().unwrap();
                let res = m.forward_chunk(&[next_tok], pos, true).await;
                self.inner.borrow_mut().model = Some(m);
                let logits = res
                    .map_err(|e| JsValue::from_str(&e.to_string()))?
                    .unwrap_or_default();
                pos += 1;
                next_tok = sample_token(&logits, &sampler_cfg, &mut rng);
            }
        } else if abort_flag.load(Ordering::SeqCst) {
            stopped_reason = "aborted".to_string();
        }

        let rem_degs = deg_parser.finish();
        if let Some(ref cb) = on_deg {
            for d in rem_degs {
                if let Ok(jv) = serde_wasm_bindgen::to_value(&d) {
                    let _ = cb.call1(&JsValue::NULL, &jv);
                }
            }
        }

        let decode_ms = (now_ms() - t_dec_start).max(0.001);
        let inner = self.inner.borrow();
        let text = inner
            .tokenizer
            .as_ref()
            .unwrap()
            .decode(&generated_ids, true);
        let vram = inner.model.as_ref().unwrap().vram_stats();

        serde_wasm_bindgen::to_value(&GenerationResultJs {
            text,
            up_genes: deg_parser.up_genes,
            down_genes: deg_parser.down_genes,
            token_count: generated_ids.len(),
            prefill_tokens,
            prefill_ms,
            decode_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec: (generated_ids.len() as f64) / (decode_ms / 1000.0),
            stopped_reason,
            vram,
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    #[wasm_bindgen(js_name = decodeExpression)]
    pub fn decode_expression(
        &self,
        dataset: &str,
        up_genes: JsValue,
        down_genes: JsValue,
        control_expr: JsValue,
    ) -> Result<JsValue, JsValue> {
        let up: Vec<String> = serde_wasm_bindgen::from_value(up_genes)
            .map_err(|e| JsValue::from_str(&format!("Invalid upGenes: {e}")))?;
        let down: Vec<String> = serde_wasm_bindgen::from_value(down_genes)
            .map_err(|e| JsValue::from_str(&format!("Invalid downGenes: {e}")))?;
        let ctrl_raw: HashMap<String, f32> = serde_wasm_bindgen::from_value(control_expr)
            .map_err(|e| JsValue::from_str(&format!("Invalid controlExpr: {e}")))?;
        let ctrl: HashMap<String, f32> = ctrl_raw
            .into_iter()
            .map(|(k, v)| (k.to_uppercase(), v))
            .collect();

        let inner = self.inner.borrow();
        let dec = inner
            .decoders
            .get(dataset)
            .ok_or_else(|| JsValue::from_str(&format!("Decoder not loaded for {dataset}")))?;
        let decoded = dec.decode_genes(&up, &down, &ctrl);
        serde_wasm_bindgen::to_value(&decoded).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

fn parse_load_options(options: Option<JsValue>, ctx: &GpuContext) -> (PleMode, Option<Function>) {
    let default_mode = if ctx.summary.estimated_vram_bytes >= 6 * 1024 * 1024 * 1024 {
        PleMode::Gpu
    } else {
        PleMode::Cpu
    };
    let Some(opts) = options else {
        return (default_mode, None);
    };
    if opts.is_undefined() || opts.is_null() {
        return (default_mode, None);
    }
    let ple_mode = Reflect::get(&opts, &JsValue::from_str("pleMode"))
        .ok()
        .and_then(|v| v.as_string())
        .map(|s| if s == "cpu" { PleMode::Cpu } else { PleMode::Gpu })
        .unwrap_or(default_mode);
    let on_progress = get_cb(&Some(opts), "onProgress");
    (ple_mode, on_progress)
}

fn get_cb(obj: &Option<JsValue>, key: &str) -> Option<Function> {
    let o = obj.as_ref()?;
    if o.is_undefined() || o.is_null() {
        return None;
    }
    Reflect::get(o, &JsValue::from_str(key))
        .ok()
        .and_then(|v| v.dyn_into::<Function>().ok())
}

fn emit_progress(cb: &Option<Function>, p: LoadProgressJs) {
    if let Some(f) = cb {
        if let Ok(jv) = serde_wasm_bindgen::to_value(&p) {
            let _ = f.call1(&JsValue::NULL, &jv);
        }
    }
}

fn join_url(base: &str, rel: &str) -> String {
    if base.is_empty() {
        rel.to_string()
    } else {
        format!("{}/{}", base.trim_end_matches('/'), rel.trim_start_matches('/'))
    }
}

async fn fetch_bytes(url: &str) -> Result<Vec<u8>, JsValue> {
    let win = web_sys::window().ok_or_else(|| JsValue::from_str("No window"))?;
    let resp_val = JsFuture::from(win.fetch_with_str(url)).await?;
    let resp: web_sys::Response = resp_val.dyn_into()?;
    if !resp.ok() {
        return Err(JsValue::from_str(&format!(
            "HTTP {} fetching {url}",
            resp.status()
        )));
    }
    let ab = JsFuture::from(resp.array_buffer()?).await?;
    Ok(Uint8Array::new(&ab).to_vec())
}

fn collect_file_map(files: &JsValue) -> Result<HashMap<String, web_sys::File>, JsValue> {
    let mut map = HashMap::new();
    if let Some(fl) = files.dyn_ref::<web_sys::FileList>() {
        for i in 0..fl.length() {
            if let Some(f) = fl.get(i) {
                insert_file(&mut map, f);
            }
        }
    } else if let Some(arr) = files.dyn_ref::<Array>() {
        for i in 0..arr.length() {
            if let Ok(f) = arr.get(i).dyn_into::<web_sys::File>() {
                insert_file(&mut map, f);
            }
        }
    } else {
        return Err(JsValue::from_str("Expected FileList or File[]"));
    }
    Ok(map)
}

fn insert_file(map: &mut HashMap<String, web_sys::File>, f: web_sys::File) {
    if let Ok(rel) = Reflect::get(&f, &JsValue::from_str("webkitRelativePath")) {
        if let Some(s) = rel.as_string() {
            if !s.is_empty() {
                let norm = s.split_once('/').map(|(_, r)| r.to_string()).unwrap_or(s);
                map.insert(norm, f.clone());
            }
        }
    }
    map.entry(f.name()).or_insert(f);
}

fn find_file<'a>(
    map: &'a HashMap<String, web_sys::File>,
    rel_path: &str,
) -> Option<&'a web_sys::File> {
    map.get(rel_path).or_else(|| {
        let suffix = format!("/{rel_path}");
        map.iter()
            .find(|(k, _)| k.ends_with(&suffix) || *k == rel_path)
            .map(|(_, v)| v)
    })
}

async fn read_file_bytes(file: &web_sys::File) -> Result<Vec<u8>, JsValue> {
    let blob: &web_sys::Blob = file.as_ref();
    let ab = JsFuture::from(blob.array_buffer()).await?;
    Ok(Uint8Array::new(&ab).to_vec())
}

fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
}

async fn yield_to_browser() {
    if let Some(win) = web_sys::window() {
        let p = js_sys::Promise::new(&mut |resolve, _| {
            let _ = win.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 0);
        });
        let _ = JsFuture::from(p).await;
    }
}
