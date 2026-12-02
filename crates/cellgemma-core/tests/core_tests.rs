use cellgemma_core::decoder::ExpressionDecoder;
use cellgemma_core::deg::{parse_degs, StreamingDegParser};
use cellgemma_core::prompt::{build_prompt, ExperimentRequest, GeneExpr, GeneListInput, Perturbation};
use cellgemma_core::sampler::{sample_token, SamplerConfig, SplitMix64};
use cellgemma_core::tokenizer::CellGemmaTokenizer;
use std::collections::HashMap;
use std::path::Path;

#[test]
fn test_deg_parser_and_streaming() {
    let parsed = parse_degs("+TP53 +MDM2 -MYC -CCND1 +TP53");
    assert_eq!(parsed.up_genes, vec!["TP53", "MDM2"]);
    assert_eq!(parsed.down_genes, vec!["MYC", "CCND1"]);

    let mut sp = StreamingDegParser::new();
    let e1 = sp.push("+TP5");
    assert!(e1.is_empty());
    let e2 = sp.push("3 -MYC ");
    assert_eq!(e2.len(), 2);
    assert_eq!(e2[0].gene, "TP53");
    assert_eq!(e2[0].sign, "+");
    assert_eq!(e2[0].rank, 1);
    assert_eq!(e2[1].gene, "MYC");
    assert_eq!(e2[1].sign, "-");
    assert_eq!(e2[1].rank, 1);
}

#[test]
fn test_sampler_greedy_and_seeded() {
    let logits = vec![0.1, 2.5, 0.3, -1.0];
    let mut rng = SplitMix64::new(42);
    let greedy = SamplerConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: 42,
    };
    assert_eq!(sample_token(&logits, &greedy, &mut rng), 1);

    let stoch = SamplerConfig::default();
    let mut rng1 = SplitMix64::new(123);
    let mut rng2 = SplitMix64::new(123);
    assert_eq!(
        sample_token(&logits, &stoch, &mut rng1),
        sample_token(&logits, &stoch, &mut rng2)
    );
}

#[test]
fn test_prompt_builder_formats() {
    let mut kg = HashMap::new();
    kg.insert("TP53".to_string(), "Tumor protein p53".to_string());

    let req = ExperimentRequest {
        perturbations: vec![
            Perturbation::SmallMolecule {
                drug_name: "Panobinostat".into(),
                smiles: "CC".into(),
                concentration: "0.5 uM".into(),
            },
            Perturbation::Crispr {
                gene: "tp53".into(),
                kg_sentence: None,
            },
        ],
        source_genes: GeneListInput::Exprs(vec![
            GeneExpr {
                gene: "gapdh".into(),
                expr: 4.5,
            },
            GeneExpr {
                gene: "actb".into(),
                expr: 6.0,
            },
        ]),
        mean_global_genes: GeneListInput::Names(vec!["ACTB".into(), "GAPDH".into()]),
        raw_prompt: None,
    };

    let (full, body) = build_prompt(&req, Some(&kg));
    assert!(full.starts_with("<bos><|turn>user\n"));
    assert!(full.ends_with("<turn|>\n<|turn>model\n"));
    assert!(body.contains("Drug name: Panobinostat"));
    assert!(body.contains("Gene knockdown: Tumor protein p53"));
    assert!(body.contains("Source: ACTB GAPDH"));
    assert!(body.contains("Target: "));
}

#[test]
fn test_real_tokenizer_and_decoder_if_present() {
    let tok_path = Path::new("../../models/cellgemma-e4b-raw/tokenizer.json");
    if tok_path.exists() {
        let bytes = std::fs::read(tok_path).unwrap();
        let tok = CellGemmaTokenizer::from_json_bytes(&bytes).unwrap();
        assert_eq!(tok.bos_id, 2);
        assert_eq!(tok.eos_id, 1);
        assert_eq!(tok.eot_id, Some(106));
        let ids = tok.encode("<bos><|turn>user\nTP53 GAPDH<turn|>\n<|turn>model\n");
        assert_eq!(ids[0], 2);
        assert_eq!(ids[1], 105);
        assert!(ids.contains(&278352)); // TP53
        assert!(ids.contains(&267394)); // GAPDH
        let decoded = tok.decode(&ids, true);
        assert!(decoded.contains("TP53"));
        assert!(decoded.contains("GAPDH"));
    }

    let dec_dir = Path::new("../../models/cellgemma-e4b-raw/decoders/tahoe");
    if dec_dir.exists() {
        let dec = ExpressionDecoder::from_bytes(
            "tahoe",
            &std::fs::read(dec_dir.join("config.json")).unwrap(),
            &std::fs::read(dec_dir.join("model.safetensors")).unwrap(),
            &std::fs::read(dec_dir.join("mean_delta_global.json")).unwrap(),
        )
        .unwrap();
        let mut ctrl = HashMap::new();
        ctrl.insert("TP53".to_string(), 2.5f32);
        ctrl.insert("MYC".to_string(), 1.8f32);
        let out = dec.decode_genes(&["TP53".into()], &["MYC".into()], &ctrl);
        assert_eq!(out.len(), 2);
        assert!(out[0].predicted_expr >= 0.0);
        assert!(out[1].predicted_expr >= 0.0);
    }
}
