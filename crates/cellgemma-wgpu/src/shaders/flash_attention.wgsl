struct FlashAttnParams {
    q_len: u32,
    pos_offset: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    kv_capacity: u32,
    sliding_window: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: FlashAttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read> v_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> smem_reduce: array<f32, 64>;
var<workgroup> smem_scores: array<f32, 16>;

// FlashAttention-style tiled online softmax (scaling = 1.0 for Gemma4 QK-norm).
// Dispatch: (q_len, num_q_heads, 1), workgroup_size: (64, 1, 1).
@compute @workgroup_size(64, 1, 1)
fn flash_attention(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let q_idx = wg_id.x;
    let q_head = wg_id.y;
    if (q_idx >= params.q_len || q_head >= params.num_q_heads) {
        return;
    }

    let tid = lid.x;
    let kv_head = q_head / (params.num_q_heads / params.num_kv_heads);
    let abs_q_pos = params.pos_offset + q_idx;

    let k_start = select(
        0u,
        select(0u, abs_q_pos + 1u - params.sliding_window, abs_q_pos + 1u > params.sliding_window),
        params.sliding_window > 0u
    );
    let k_end = abs_q_pos + 1u; // causal mask

    let half_dim = params.head_dim / 2u;
    let pairs_per_thread = half_dim / 64u; // 2 when head_dim=256, 4 when head_dim=512
    let q_base = (q_idx * params.num_q_heads + q_head) * params.head_dim;

    var q_reg: array<vec2<f32>, 4>;
    var acc: array<vec2<f32>, 4>;
    for (var p = 0u; p < pairs_per_thread; p++) {
        let d = (tid + p * 64u) * 2u;
        q_reg[p] = vec2<f32>(q[q_base + d], q[q_base + d + 1u]);
        acc[p] = vec2<f32>(0.0, 0.0);
    }

    var m_prev: f32 = -1e30;
    var l_prev: f32 = 0.0;

    let tile_size = 16u;
    var tile_base = k_start;
    while (tile_base < k_end) {
        let tile_count = min(tile_size, k_end - tile_base);

        // Compute Q . K^T for each key in the tile
        for (var j = 0u; j < tile_count; j++) {
            let k_pos = tile_base + j;
            let slot = k_pos % params.kv_capacity;
            let kv_base = (slot * params.num_kv_heads + kv_head) * half_dim;

            var partial: f32 = 0.0;
            for (var p = 0u; p < pairs_per_thread; p++) {
                let pair_idx = tid + p * 64u;
                let k_vec = unpack2x16float(k_cache[kv_base + pair_idx]);
                partial += dot(q_reg[p], k_vec);
            }
            smem_reduce[tid] = partial;
            workgroupBarrier();

            for (var stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    smem_reduce[tid] += smem_reduce[tid + stride];
                }
                workgroupBarrier();
            }

            if (tid == 0u) {
                smem_scores[j] = smem_reduce[0];
            }
            workgroupBarrier();
        }

        // Online softmax update over tile
        var m_tile: f32 = -1e30;
        for (var j = 0u; j < tile_count; j++) {
            m_tile = max(m_tile, smem_scores[j]);
        }
        let m_new = max(m_prev, m_tile);
        let alpha = exp(m_prev - m_new);

        var l_tile: f32 = 0.0;
        var probs: array<f32, 16>;
        for (var j = 0u; j < tile_count; j++) {
            let p_val = exp(smem_scores[j] - m_new);
            probs[j] = p_val;
            l_tile += p_val;
        }
        let l_new = l_prev * alpha + l_tile;

        for (var p = 0u; p < pairs_per_thread; p++) {
            acc[p] *= alpha;
        }

        for (var j = 0u; j < tile_count; j++) {
            let k_pos = tile_base + j;
            let slot = k_pos % params.kv_capacity;
            let kv_base = (slot * params.num_kv_heads + kv_head) * half_dim;
            let pj = probs[j];
            for (var p = 0u; p < pairs_per_thread; p++) {
                let pair_idx = tid + p * 64u;
                let v_vec = unpack2x16float(v_cache[kv_base + pair_idx]);
                acc[p] += pj * v_vec;
            }
        }

        m_prev = m_new;
        l_prev = l_new;
        tile_base += tile_size;
    }

    let inv_l = select(0.0, 1.0 / l_prev, l_prev > 0.0);
    for (var p = 0u; p < pairs_per_thread; p++) {
        let d = (tid + p * 64u) * 2u;
        let res = acc[p] * inv_l;
        out[q_base + d] = res.x;
        out[q_base + d + 1u] = res.y;
    }
}
