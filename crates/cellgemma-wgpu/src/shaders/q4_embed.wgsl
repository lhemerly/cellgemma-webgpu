struct EmbedParams {
    seq_len: u32,
    dim: u32,
    row_offset: u32,
    num_rows: u32,
    scale: f32,
    out_stride: u32,
    out_offset: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: EmbedParams;
@group(0) @binding(1) var<storage, read> token_ids: array<u32>;
@group(0) @binding(2) var<storage, read> table: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn read_f16_at_even(byte_off: u32) -> f32 {
    let idx = byte_off >> 2u;
    let word = table[idx];
    let half_bits = select(word & 0xFFFFu, word >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(half_bits).x;
}

fn read_u32_at_even(byte_off: u32) -> u32 {
    let idx = byte_off >> 2u;
    let lo = table[idx];
    if ((byte_off & 2u) == 0u) {
        return lo;
    }
    let hi = table[idx + 1u];
    return (lo >> 16u) | (hi << 16u);
}

@compute @workgroup_size(64, 1, 1)
fn embed_q4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk = gid.x;
    let t = gid.y;
    let num_blocks = params.dim / 32u;
    if (t >= params.seq_len || blk >= num_blocks) {
        return;
    }

    let tok = token_ids[t];
    if (tok < params.row_offset || tok >= params.row_offset + params.num_rows) {
        return;
    }

    let local_row = tok - params.row_offset;
    let blk_off = (local_row * num_blocks + blk) * 18u;
    let d = read_f16_at_even(blk_off) * params.scale;
    let out_base = t * params.out_stride + params.out_offset + blk * 32u;

    for (var u = 0u; u < 4u; u++) {
        let q_word = read_u32_at_even(blk_off + 2u + u * 4u);
        let ou = out_base + u * 8u;
        for (var j = 0u; j < 8u; j++) {
            let q = i32((q_word >> (j * 4u)) & 0xFu) - 8;
            out[ou + j] = f32(q) * d;
        }
    }
}
