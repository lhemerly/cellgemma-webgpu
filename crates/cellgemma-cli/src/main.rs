use cellgemma_cli::AgentRun;
use cellgemma_core::decoder::ExpressionDecoder;
use cellgemma_core::deg::parse_degs;
use cellgemma_core::manifest::Q4Manifest;
use cellgemma_core::prompt::{
    build_prompt, ExperimentRequest, GeneExpr, GeneListInput, Perturbation,
};
use cellgemma_core::sampler::{sample_token, SamplerConfig, SplitMix64};
use cellgemma_core::tokenizer::CellGemmaTokenizer;
use cellgemma_wgpu::model::MAX_PREFILL_CHUNK;
use cellgemma_wgpu::{Gemma4WeightsBuilder, GpuContext, PleMode};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
struct ControlDataset {
    genes: Vec<String>,
    cells: Vec<ControlCell>,
}

#[derive(Deserialize)]
struct ControlCell {
    expression: Vec<f32>,
}

struct CliArgs {
    model_dir: PathBuf,
    dataset: String,
    cell_idx: usize,
    drug: String,
    smiles: String,
    conc: String,
    max_tokens: usize,
    temperature: f32,
    seed: u64,
    ple_mode: PleMode,
    max_kv: usize,
    prompt_limit: Option<usize>,
    agent_run: Option<AgentRun>,
}

fn parse_args() -> CliArgs {
    let mut args = CliArgs {
        model_dir: PathBuf::from("models/cellgemma-e4b-q4"),
        dataset: "tahoe".to_string(),
        cell_idx: 0,
        drug: "Panobinostat".to_string(),
        smiles: "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1".to_string(),
        conc: "0.5 uM".to_string(),
        max_tokens: 128,
        temperature: 0.7,
        seed: 42,
        ple_mode: PleMode::Gpu,
        max_kv: 16384,
        prompt_limit: None,
        agent_run: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let val = it.next().unwrap_or_default();
        match flag.as_str() {
            "--model-dir" => args.model_dir = PathBuf::from(val),
            "--dataset" => args.dataset = val,
            "--cell-idx" => args.cell_idx = val.parse().unwrap_or(0),
            "--drug" => args.drug = val,
            "--smiles" => args.smiles = val,
            "--conc" => args.conc = val,
            "--max-tokens" => args.max_tokens = val.parse().unwrap_or(128),
            "--temperature" => args.temperature = val.parse().unwrap_or(0.7),
            "--seed" => args.seed = val.parse().unwrap_or(42),
            "--ple-mode" => {
                args.ple_mode = if val == "cpu" {
                    PleMode::Cpu
                } else {
                    PleMode::Gpu
                };
            }
            "--max-kv" => args.max_kv = val.parse().unwrap_or(16384),
            "--prompt-limit" => args.prompt_limit = val.parse().ok(),
            "--agent-run-json" => {
                let run =
                    AgentRun::from_json(serde_json::from_str(&val).expect("valid agent JSON"))
                        .expect("supported agent run");
                args.agent_run = Some(run);
            }
            _ => {}
        }
    }
    if let Some(plan) = &args.agent_run {
        args.ple_mode = if plan.placement() == "gpu" {
            PleMode::Gpu
        } else {
            PleMode::Cpu
        };
        args.seed = u64::from(plan.seed);
        args.max_tokens = usize::from(plan.max_new_tokens);
        args.temperature = 0.0;
        args.prompt_limit = None;
    }
    args
}

fn fmt_mb(bytes: u64) -> String {
    format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn main() {
    let args = parse_args();
    pollster::block_on(run(args)).expect("cellgemma-cli failed");
}

async fn run(args: CliArgs) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Arc::new(GpuContext::new(true).await?);
    println!(
        "GPU: {} ({}, {})",
        ctx.summary.name, ctx.summary.backend, ctx.summary.device_type
    );

    let manifest_bytes = std::fs::read(args.model_dir.join("manifest.json"))?;
    let manifest: Q4Manifest = serde_json::from_slice(&manifest_bytes)?;
    if let Some(plan) = &args.agent_run {
        if manifest.format != format!("cellgemma-{}-v1", plan.precision) {
            return Err("checkpoint does not match plan precision".into());
        }
    }
    println!(
        "Loaded manifest: {} ({} shards, {} tensors)",
        manifest.model_id,
        manifest.shards.len(),
        manifest.tensors.len()
    );

    let tok_bytes = std::fs::read(args.model_dir.join(&manifest.assets.tokenizer))?;
    let tokenizer = CellGemmaTokenizer::from_json_bytes(&tok_bytes)?;
    println!("Loaded tokenizer: vocab_size={}", tokenizer.vocab_size());

    let mut builder = Gemma4WeightsBuilder::new(ctx.clone(), manifest.clone(), args.ple_mode);
    let t_load = Instant::now();
    for (idx, shard) in manifest.shards.iter().enumerate() {
        let path = args.model_dir.join(&shard.file);
        let bytes = std::fs::read(&path)?;
        builder.ingest_shard(&shard.file, &bytes)?;
        if (idx + 1) % 8 == 0 || idx + 1 == manifest.shards.len() {
            println!(
                "  Ingested {}/{} shards ({})",
                idx + 1,
                manifest.shards.len(),
                shard.file
            );
        }
    }
    let mut model = builder.build(args.max_kv)?;
    let vram = model.vram_stats();
    println!(
        "Model built in {:.2}s | VRAM: weights={}, ple={:?} ({}), kv={}, scratch={}, TOTAL={} ({:.2} GiB / {:.2} GiB budget)",
        t_load.elapsed().as_secs_f64(),
        fmt_mb(vram.weights_bytes),
        vram.ple_mode,
        fmt_mb(vram.ple_bytes),
        fmt_mb(vram.kv_cache_bytes),
        fmt_mb(vram.scratch_bytes),
        fmt_mb(vram.total_allocated_bytes),
        vram.total_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        vram.budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let (full_prompt, decoder_context) = if let Some(plan) = &args.agent_run {
        (plan.prompt(), None)
    } else {
        // Load Stage 2 decoder + controls_sample.json
        let dec_dir = args
            .model_dir
            .join(&manifest.assets.decoders_dir)
            .join(&args.dataset);
        let decoder = ExpressionDecoder::from_bytes(
            &args.dataset,
            &std::fs::read(dec_dir.join("config.json"))?,
            &std::fs::read(dec_dir.join("model.safetensors"))?,
            &std::fs::read(dec_dir.join("mean_delta_global.json"))?,
        )?;

        let controls_bytes = std::fs::read(args.model_dir.join(&manifest.assets.controls_sample))?;
        let controls_all: HashMap<String, ControlDataset> =
            serde_json::from_slice(&controls_bytes)?;
        let ds = controls_all
            .get(&args.dataset)
            .ok_or_else(|| format!("Dataset {} not in controls_sample.json", args.dataset))?;
        let cell = &ds.cells[args.cell_idx];

        let mut ctrl_map = HashMap::new();
        let mut source_exprs = Vec::with_capacity(ds.genes.len());
        let mut mean_global_exprs = Vec::with_capacity(ds.genes.len());
        for (g, &val) in ds.genes.iter().zip(cell.expression.iter()) {
            let upper = g.to_uppercase();
            ctrl_map.insert(upper.clone(), val);
            source_exprs.push(GeneExpr {
                gene: upper.clone(),
                expr: val,
            });
            let md = decoder
                .mean_delta_global
                .get(&upper)
                .copied()
                .unwrap_or(0.0);
            mean_global_exprs.push(GeneExpr {
                gene: upper,
                expr: (val + md).max(0.0),
            });
        }

        let req = ExperimentRequest {
            perturbations: vec![Perturbation::SmallMolecule {
                drug_name: args.drug.clone(),
                smiles: args.smiles.clone(),
                concentration: args.conc.clone(),
            }],
            source_genes: GeneListInput::Exprs(source_exprs),
            mean_global_genes: GeneListInput::Exprs(mean_global_exprs),
            raw_prompt: None,
        };
        let (full_prompt, _body) = build_prompt(&req, None);
        (full_prompt, Some((decoder, ctrl_map)))
    };
    let mut prompt_ids = tokenizer.encode(&full_prompt);
    if let Some(lim) = args.prompt_limit {
        prompt_ids.truncate(lim.max(1));
    }
    println!("Prompt tokenized: {} tokens", prompt_ids.len());

    // Prefill
    model.reset_kv_cache();
    let t_prefill = Instant::now();
    let mut pos = 0usize;
    let mut last_logits = Vec::new();
    while pos < prompt_ids.len() {
        let end = (pos + MAX_PREFILL_CHUNK).min(prompt_ids.len());
        let is_last = end == prompt_ids.len();
        let t_c = Instant::now();
        if let Some(logits) = model
            .forward_chunk(&prompt_ids[pos..end], pos, is_last)
            .await?
        {
            last_logits = logits;
        }
        if pos == 0 || end == prompt_ids.len() || (end / MAX_PREFILL_CHUNK) % 16 == 0 {
            eprintln!(
                "  prefill {end}/{} ({:.1} ms/chunk)",
                prompt_ids.len(),
                t_c.elapsed().as_secs_f64() * 1000.0
            );
        }
        pos = end;
    }
    let prefill_s = t_prefill.elapsed().as_secs_f64();
    println!(
        "Prefill: {} tokens in {:.2}s ({:.2} tok/s)",
        prompt_ids.len(),
        prefill_s,
        prompt_ids.len() as f64 / prefill_s.max(1e-6)
    );

    // Decode
    let sampler_cfg = SamplerConfig {
        temperature: args.temperature,
        top_p: 0.95,
        top_k: 40,
        seed: args.seed,
    };
    let mut rng = SplitMix64::new(sampler_cfg.seed);
    let mut generated_ids = Vec::new();
    let mut next_tok = sample_token(&last_logits, &sampler_cfg, &mut rng);

    let t_decode = Instant::now();
    print!("Generated DEGs: ");
    for _ in 0..args.max_tokens {
        if tokenizer.is_stop_token(next_tok) {
            break;
        }
        generated_ids.push(next_tok);
        let piece = tokenizer.decode_token(next_tok, true);
        print!("{piece}");
        let logits = model
            .forward_chunk(&[next_tok], pos, true)
            .await?
            .expect("decode logits");
        pos += 1;
        next_tok = sample_token(&logits, &sampler_cfg, &mut rng);
    }
    println!();
    let decode_s = t_decode.elapsed().as_secs_f64();
    println!(
        "Decode: {} tokens in {:.2}s ({:.2} tok/s)",
        generated_ids.len(),
        decode_s,
        generated_ids.len() as f64 / decode_s.max(1e-6)
    );

    let gen_text = tokenizer.decode(&generated_ids, true);
    if let Some(plan) = &args.agent_run {
        let result = serde_json::json!({
            "version":1, "run":plan, "backend":"native", "status":"completed", "text":gen_text,
            "metrics":{"inputTokens":prompt_ids.len(), "outputTokens":generated_ids.len(),
                "prefillTokensPerSecond":prompt_ids.len() as f64/prefill_s.max(1e-6),
                "decodeTokensPerSecond":generated_ids.len() as f64/decode_s.max(1e-6),
                "engineGpuBytes":model.vram_stats().total_allocated_bytes}
        });
        println!("CELLGEMMA_AGENT_RESULT {result}");
        return Ok(());
    }
    let (decoder, ctrl_map) = decoder_context.expect("ordinary run has a decoder");
    let parsed = parse_degs(&gen_text);
    println!(
        "Parsed DEGs: {} up, {} down",
        parsed.up_genes.len(),
        parsed.down_genes.len()
    );
    let decoded = decoder.decode_genes(&parsed.up_genes, &parsed.down_genes, &ctrl_map);
    println!("Stage 2 ExpressionDecoder ({}) top 10:", args.dataset);
    for d in decoded.iter().take(10) {
        println!(
            "  {}{:<10} rank={:<3} baseline={:.3} pred={:.3} LFC={:+.3}",
            d.sign, d.gene, d.rank, d.baseline_expr, d.predicted_expr, d.predicted_lfc
        );
    }

    Ok(())
}
