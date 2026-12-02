use crate::{CellGemmaError, Result};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

#[derive(Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: RawBpeModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct RawBpeModel {
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    byte_fallback: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<RawMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Pair([String; 2]),
    SpaceSeparated(String),
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<u8, usize>,
    token_id: Option<u32>,
}

struct ByteTrie {
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }

    fn insert(&mut self, s: &str, id: u32) {
        let mut cur = 0usize;
        for &b in s.as_bytes() {
            let next = if let Some(&idx) = self.nodes[cur].children.get(&b) {
                idx
            } else {
                let idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[cur].children.insert(b, idx);
                idx
            };
            cur = next;
        }
        self.nodes[cur].token_id = Some(id);
    }

    /// Returns `(byte_len, token_id)` for the longest match starting at `bytes[0..]`.
    fn longest_match(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let mut cur = 0usize;
        let mut best: Option<(usize, u32)> = None;
        for (i, &b) in bytes.iter().enumerate() {
            let Some(&next) = self.nodes[cur].children.get(&b) else {
                break;
            };
            cur = next;
            if let Some(id) = self.nodes[cur].token_id {
                best = Some((i + 1, id));
            }
        }
        best
    }
}

pub struct CellGemmaTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_trie: ByteTrie,
    special_ids: HashSet<u32>,
    unk_id: u32,
    byte_fallback: bool,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub eot_id: Option<u32>,
}

impl CellGemmaTokenizer {
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let raw: RawTokenizerJson = serde_json::from_str(json_str)?;
        let mut max_id = raw.model.vocab.values().copied().max().unwrap_or(0);
        for at in &raw.added_tokens {
            if at.id > max_id {
                max_id = at.id;
            }
        }

        let mut id_to_token = vec![String::new(); max_id as usize + 1];
        for (tok, &id) in &raw.model.vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let mut added_trie = ByteTrie::new();
        let mut special_ids = HashSet::new();
        for at in &raw.added_tokens {
            if !at.content.is_empty() {
                added_trie.insert(&at.content, at.id);
            }
            if (at.id as usize) < id_to_token.len() {
                id_to_token[at.id as usize] = at.content.clone();
            }
            if at.special {
                special_ids.insert(at.id);
            }
        }

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, m) in raw.model.merges.into_iter().enumerate() {
            match m {
                RawMerge::Pair([a, b]) => {
                    merges.insert((a, b), rank);
                }
                RawMerge::SpaceSeparated(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let unk_id = raw
            .model
            .unk_token
            .as_deref()
            .and_then(|u| raw.model.vocab.get(u).copied())
            .unwrap_or(3);

        let bos_id = raw
            .added_tokens
            .iter()
            .find(|t| t.content == "<bos>")
            .map(|t| t.id)
            .or_else(|| raw.model.vocab.get("<bos>").copied())
            .unwrap_or(2);
        let eos_id = raw
            .added_tokens
            .iter()
            .find(|t| t.content == "<eos>")
            .map(|t| t.id)
            .or_else(|| raw.model.vocab.get("<eos>").copied())
            .unwrap_or(1);
        let pad_id = raw
            .added_tokens
            .iter()
            .find(|t| t.content == "<pad>")
            .map(|t| t.id)
            .or_else(|| raw.model.vocab.get("<pad>").copied())
            .unwrap_or(0);
        let eot_id = raw
            .added_tokens
            .iter()
            .find(|t| t.content == "<turn|>")
            .map(|t| t.id);

        Ok(Self {
            vocab: raw.model.vocab,
            id_to_token,
            merges,
            added_trie,
            special_ids,
            unk_id,
            byte_fallback: raw.model.byte_fallback,
            bos_id,
            eos_id,
            pad_id,
            eot_id,
        })
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let s = std::str::from_utf8(bytes)
            .map_err(|e| CellGemmaError::Tokenizer(format!("Invalid UTF-8: {e}")))?;
        Self::from_json_str(s)
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(&id) = self.vocab.get(token) {
            return Some(id);
        }
        if let Some((len, id)) = self.added_trie.longest_match(token.as_bytes()) {
            if len == token.len() {
                return Some(id);
            }
        }
        None
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut plain_start = 0usize;

        while i < bytes.len() {
            // Only match on UTF-8 char boundaries
            if let Some((match_len, tok_id)) = self.added_trie.longest_match(&bytes[i..]) {
                if i > plain_start {
                    let chunk = &text[plain_start..i];
                    self.encode_bpe_chunk(chunk, &mut ids);
                }
                ids.push(tok_id);
                i += match_len;
                plain_start = i;
            } else {
                let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                i += ch_len;
            }
        }

        if plain_start < text.len() {
            self.encode_bpe_chunk(&text[plain_start..], &mut ids);
        }
        ids
    }

    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Gemma4 normalizer: Replace(" ", "▁")
        let normalized = chunk.replace(' ', "▁");
        if normalized.is_empty() {
            return;
        }

        let mut word: Vec<String> = Vec::with_capacity(normalized.len());
        for ch in normalized.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.vocab.contains_key(s) {
                word.push(s.to_string());
            } else if self.byte_fallback {
                for &b in s.as_bytes() {
                    word.push(format!("<0x{b:02X}>"));
                }
            } else {
                word.push(s.to_string());
            }
        }

        if word.len() > 1 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..word.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", word[idx], word[idx + 1]);
                word[idx] = merged;
                word.remove(idx + 1);
                if word.len() < 2 {
                    break;
                }
            }
        }

        for piece in word {
            let id = self.vocab.get(&piece).copied().unwrap_or(self.unk_id);
            out.push(id);
        }
    }

    pub fn decode_token(&self, id: u32, skip_special_tokens: bool) -> String {
        if skip_special_tokens && self.special_ids.contains(&id) {
            return String::new();
        }
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return String::new();
        };
        if let Some(b) = parse_byte_token(tok) {
            return String::from_utf8_lossy(&[b]).into_owned();
        }
        tok.replace('▁', " ")
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.special_ids.contains(&id) {
                continue;
            }
            let Some(tok) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if let Some(b) = parse_byte_token(tok) {
                pending_bytes.push(b);
            } else {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                out.push_str(&tok.replace('▁', " "));
            }
        }
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        out
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_id || self.eot_id == Some(id)
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}
