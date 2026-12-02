use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 40,
            seed: 42,
        }
    }
}

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

pub fn sample_token(logits: &[f32], cfg: &SamplerConfig, rng: &mut SplitMix64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if cfg.temperature <= 1e-6 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_temp = 1.0 / cfg.temperature;
    let mut candidates: Vec<(usize, f32)> = if cfg.top_k > 0 && cfg.top_k < logits.len() {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.select_nth_unstable_by(cfg.top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        indexed.truncate(cfg.top_k);
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed
    } else {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed
    };

    let max_logit = candidates[0].1;
    let mut sum = 0.0f32;
    for (_, v) in candidates.iter_mut() {
        *v = ((*v - max_logit) * inv_temp).exp();
        sum += *v;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return candidates[0].0 as u32;
    }
    for (_, v) in candidates.iter_mut() {
        *v /= sum;
    }

    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cutoff = candidates.len();
        for (i, &(_, p)) in candidates.iter().enumerate() {
            cum += p;
            if cum >= cfg.top_p {
                cutoff = i + 1;
                break;
            }
        }
        candidates.truncate(cutoff.max(1));
        let new_sum: f32 = candidates.iter().map(|(_, p)| *p).sum();
        if new_sum > 0.0 {
            for (_, p) in candidates.iter_mut() {
                *p /= new_sum;
            }
        }
    }

    let r = rng.next_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in &candidates {
        acc += p;
        if r <= acc {
            return idx as u32;
        }
    }
    candidates.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
}
