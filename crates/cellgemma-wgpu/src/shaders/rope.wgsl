struct RopeParams {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn apply_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_rot = params.rotary_dim / 2u;
    let pair_idx = gid.x;
    let total_heads = params.seq_len * params.num_heads;
    let head_flat = gid.y;
    if (pair_idx >= half_rot || head_flat >= total_heads) {
        return;
    }

    let seq_idx = head_flat / params.num_heads;
    let pos = f32(params.pos_offset + seq_idx);
    let exponent = f32(2u * pair_idx) / f32(params.head_dim);
    let inv_freq = 1.0 / pow(params.rope_theta, exponent);
    let angle = pos * inv_freq;
    let c = cos(angle);
    let s = sin(angle);

    let half_dim = params.head_dim / 2u;
    let base = head_flat * params.head_dim;
    let x0 = data[base + pair_idx];
    let x1 = data[base + half_dim + pair_idx];

    data[base + pair_idx] = x0 * c - x1 * s;
    data[base + half_dim + pair_idx] = x1 * c + x0 * s;
}
