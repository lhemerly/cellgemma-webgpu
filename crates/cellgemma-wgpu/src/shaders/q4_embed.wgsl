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

fn unpack_i8(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(i32(word << 24u) >> 24),
        f32(i32(word << 16u) >> 24),
        f32(i32(word << 8u) >> 24),
        f32(i32(word) >> 24),
    );
}

fn unpack_bf16_pair(word: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(word << 16u), bitcast<f32>(word & 0xffff0000u));
}

fn unpack_block_group(off: u32, u: u32) -> array<vec4<f32>, 2> {
    if (WEIGHT_MODE == 1u) {
        let pos = off + 2u + u * 8u;
        return array<vec4<f32>, 2>(unpack_i8(read_u32_at_even(pos)), unpack_i8(read_u32_at_even(pos + 4u)));
    }
    if (WEIGHT_MODE == 2u) {
        let pos = off + u * 16u;
        return array<vec4<f32>, 2>(
            vec4<f32>(unpack_bf16_pair(read_u32_at_even(pos)), unpack_bf16_pair(read_u32_at_even(pos + 4u))),
            vec4<f32>(unpack_bf16_pair(read_u32_at_even(pos + 8u)), unpack_bf16_pair(read_u32_at_even(pos + 12u))),
        );
    }
    let word = read_u32_at_even(off + 2u + u * 4u);
    return array<vec4<f32>, 2>(
        vec4<f32>(f32(i32(word & 0xfu) - 8), f32(i32((word >> 4u) & 0xfu) - 8),
                  f32(i32((word >> 8u) & 0xfu) - 8), f32(i32((word >> 12u) & 0xfu) - 8)),
        vec4<f32>(f32(i32((word >> 16u) & 0xfu) - 8), f32(i32((word >> 20u) & 0xfu) - 8),
                  f32(i32((word >> 24u) & 0xfu) - 8), f32(i32((word >> 28u) & 0xfu) - 8)),
    );
}

fn block_scale(off: u32) -> f32 {
    if (WEIGHT_MODE == 2u) { return 1.0; }
    return read_f16_at_even(off);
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
    let blk_off = (local_row * num_blocks + blk) * WEIGHT_BLOCK_BYTES;
    let d = block_scale(blk_off) * params.scale;
    let out_base = t * params.out_stride + params.out_offset + blk * 32u;

    for (var u = 0u; u < 4u; u++) {
        let q = unpack_block_group(blk_off, u);
        let ou = out_base + u * 8u;
        for (var j = 0u; j < 4u; j++) {
            out[ou + j] = q[0][j] * d;
            out[ou + 4u + j] = q[1][j] * d;
        }
    }
}
