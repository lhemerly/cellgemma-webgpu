use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const PREAMBLE: &str = "Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Perturbation {
    SmallMolecule {
        #[serde(rename = "drugName", alias = "drug_name")]
        drug_name: String,
        smiles: String,
        concentration: String,
    },
    Crispr {
        gene: String,
        #[serde(rename = "kgSentence", alias = "kg_sentence", default)]
        kg_sentence: Option<String>,
    },
    Cytokine {
        gene: String,
        #[serde(rename = "kgSentence", alias = "kg_sentence", default)]
        kg_sentence: Option<String>,
    },
    Clinical {
        text: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneExpr {
    pub gene: String,
    pub expr: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GeneListInput {
    Names(Vec<String>),
    Exprs(Vec<GeneExpr>),
}

impl GeneListInput {
    pub fn top_k_space_joined(&self, k: usize) -> String {
        match self {
            GeneListInput::Names(names) => names.iter().take(k).cloned().collect::<Vec<_>>().join(" "),
            GeneListInput::Exprs(exprs) => {
                let mut positive: Vec<(&str, f32)> = exprs
                    .iter()
                    .filter(|g| g.expr > 0.0)
                    .map(|g| (g.gene.as_str(), g.expr))
                    .collect();
                positive.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                positive
                    .into_iter()
                    .take(k)
                    .map(|(g, _)| g.to_uppercase())
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentRequest {
    pub perturbations: Vec<Perturbation>,
    #[serde(rename = "sourceGenes", alias = "source_genes")]
    pub source_genes: GeneListInput,
    #[serde(rename = "meanGlobalGenes", alias = "mean_global_genes")]
    pub mean_global_genes: GeneListInput,
    #[serde(rename = "rawPrompt", alias = "raw_prompt", default)]
    pub raw_prompt: Option<String>,
}

pub fn format_perturbation_block(
    perturbations: &[Perturbation],
    kg_sentences: Option<&HashMap<String, String>>,
) -> String {
    let mut blocks = Vec::with_capacity(perturbations.len());
    for p in perturbations {
        match p {
            Perturbation::SmallMolecule {
                drug_name,
                smiles,
                concentration,
            } => {
                blocks.push(format!(
                    "Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration}"
                ));
            }
            Perturbation::Crispr { gene, kg_sentence } => {
                let upper = gene.to_uppercase();
                let desc = kg_sentence
                    .as_deref()
                    .or_else(|| kg_sentences.and_then(|m| m.get(&upper).map(String::as_str)))
                    .unwrap_or(&upper);
                blocks.push(format!("Gene knockdown: {desc}"));
            }
            Perturbation::Cytokine { gene, kg_sentence } => {
                let upper = gene.to_uppercase();
                let desc = kg_sentence
                    .as_deref()
                    .or_else(|| kg_sentences.and_then(|m| m.get(&upper).map(String::as_str)))
                    .unwrap_or("");
                if desc.is_empty() {
                    blocks.push(upper);
                } else {
                    blocks.push(format!("{upper} {desc}"));
                }
            }
            Perturbation::Clinical { text } => {
                blocks.push(text.clone());
            }
        }
    }
    blocks.join("\n")
}

pub fn wrap_gemma4_turn(body_prompt: &str) -> String {
    format!("<bos><|turn>user\n{body_prompt}<turn|>\n<|turn>model\n")
}

pub fn build_prompt(
    req: &ExperimentRequest,
    kg_sentences: Option<&HashMap<String, String>>,
) -> (String, String) {
    if let Some(raw) = &req.raw_prompt {
        let full = if raw.starts_with("<bos>") {
            raw.clone()
        } else {
            wrap_gemma4_turn(raw)
        };
        return (full, raw.clone());
    }

    let pert_block = format_perturbation_block(&req.perturbations, kg_sentences);
    let source = req.source_genes.top_k_space_joined(1000);
    let mean_global = req.mean_global_genes.top_k_space_joined(1000);
    let body = format!(
        "{PREAMBLE}\n\n{pert_block}\n\nSource: {source}\n\nMean Global prediction: {mean_global}\nTarget: "
    );
    let full = wrap_gemma4_turn(&body);
    (full, body)
}
