use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DegEvent {
    pub sign: String,
    pub gene: String,
    pub rank: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ParsedDegs {
    pub up_genes: Vec<String>,
    pub down_genes: Vec<String>,
}

pub fn parse_degs(text: &str) -> ParsedDegs {
    let mut out = ParsedDegs::default();
    for raw in text.split_whitespace() {
        let tok = raw.trim_matches(|c: char| c == ',' || c == ';');
        if let Some(gene) = tok.strip_prefix('+') {
            if !gene.is_empty() && !out.up_genes.iter().any(|g| g == gene) {
                out.up_genes.push(gene.to_string());
            }
        } else if let Some(gene) = tok.strip_prefix('-') {
            if !gene.is_empty() && !out.down_genes.iter().any(|g| g == gene) {
                out.down_genes.push(gene.to_string());
            }
        }
    }
    out
}

#[derive(Default)]
pub struct StreamingDegParser {
    buffer: String,
    pub up_genes: Vec<String>,
    pub down_genes: Vec<String>,
}

impl StreamingDegParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, chunk: &str) -> Vec<DegEvent> {
        self.buffer.push_str(chunk);
        let mut events = Vec::new();
        while let Some(ws_pos) = self.buffer.find(char::is_whitespace) {
            let token = self.buffer[..ws_pos].to_string();
            let rest_start = self.buffer[ws_pos..]
                .find(|c: char| !c.is_whitespace())
                .map(|i| ws_pos + i)
                .unwrap_or(self.buffer.len());
            self.buffer.drain(..rest_start);
            if let Some(ev) = self.process_token(&token) {
                events.push(ev);
            }
        }
        events
    }

    pub fn finish(&mut self) -> Vec<DegEvent> {
        let rem = std::mem::take(&mut self.buffer);
        let mut events = Vec::new();
        for tok in rem.split_whitespace() {
            if let Some(ev) = self.process_token(tok) {
                events.push(ev);
            }
        }
        events
    }

    fn process_token(&mut self, raw: &str) -> Option<DegEvent> {
        let tok = raw.trim_matches(|c: char| c == ',' || c == ';');
        if let Some(gene) = tok.strip_prefix('+') {
            if !gene.is_empty() && !self.up_genes.iter().any(|g| g == gene) {
                self.up_genes.push(gene.to_string());
                return Some(DegEvent {
                    sign: "+".to_string(),
                    gene: gene.to_string(),
                    rank: self.up_genes.len(),
                });
            }
        } else if let Some(gene) = tok.strip_prefix('-') {
            if !gene.is_empty() && !self.down_genes.iter().any(|g| g == gene) {
                self.down_genes.push(gene.to_string());
                return Some(DegEvent {
                    sign: "-".to_string(),
                    gene: gene.to_string(),
                    rank: self.down_genes.len(),
                });
            }
        }
        None
    }
}
