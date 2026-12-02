struct KvUpdateParams {
    seq_len: u32,
    num_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    kv_capacity: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: KvUpdateParams;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn kv_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair_idx = gid.x;
    let half_dim = params.head_dim / 2u;
    let total_heads = params.seq_len * params.num_kv_heads;
    let head_flat = gid.y;
    if (pair_idx >= half_dim || head_flat >= total_heads) {
        return;
    }

    let seq_idx = head_flat / params.num_kv_heads;
    let kv_head = head_flat % params.num_kv_heads;
    let slot = (params.pos_offset + seq_idx) % params.kv_capacity;

    let in_base = head_flat * params.head_dim + pair_idx * 2u;
    let k_packed = pack2x16float(vec2<f32>(k_in[in_base], k_in[in_base + 1u]));
    let v_packed = pack2x16float(vec2<f32>(v_in[in_base], v_in[in_base + 1u]));

    let cache_idx = (slot * params.num_kv_heads + kv_head) * half_dim + pair_idx;
    k_cache[cache_idx] = k_packed;
    v_cache[cache_idx] = v_packed;
}
