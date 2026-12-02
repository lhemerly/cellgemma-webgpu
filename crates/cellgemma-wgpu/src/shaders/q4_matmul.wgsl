struct MatmulParams {
    M: u32,
    N: u32,
    K: u32,
    out_row_offset: u32,
}

@group(0) @binding(0) var<uniform> params: MatmulParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

fn read_f16_at_even(byte_off: u32) -> f32 {
    let idx = byte_off >> 2u;
    let word = w[idx];
    let half_bits = select(word & 0xFFFFu, word >> 16u, (byte_off & 2u) != 0u);
    return unpack2x16float(half_bits).x;
}

fn read_u32_at_even(byte_off: u32) -> u32 {
    let idx = byte_off >> 2u;
    let lo = w[idx];
    if ((byte_off & 2u) == 0u) {
        return lo;
    }
    let hi = w[idx + 1u];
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

var<workgroup> smem: array<f32, 64>;
var<workgroup> smem4: array<vec4<f32>, 64>;
var<workgroup> smem4_hi: array<vec4<f32>, 64>;

// Decode GEMV: M == 1 (one workgroup of 64 threads per output row n)
@compute @workgroup_size(64, 1, 1)
fn gemv_q4(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x + wg_id.y * 65535u;
    if (row >= params.N) {
        return;
    }

    let num_blocks = params.K / 32u;
    let row_byte_base = row * num_blocks * WEIGHT_BLOCK_BYTES;
    var acc: f32 = 0.0;

    var blk = lid.x;
    while (blk < num_blocks) {
        let blk_off = row_byte_base + blk * WEIGHT_BLOCK_BYTES;
        let d = block_scale(blk_off);
        let k_base = blk * 32u;

        var blk_sum: f32 = 0.0;
        for (var u = 0u; u < 4u; u++) {
            let ku = k_base + u * 8u;
            let x0 = vec4<f32>(x[ku], x[ku + 1u], x[ku + 2u], x[ku + 3u]);
            let x1 = vec4<f32>(x[ku + 4u], x[ku + 5u], x[ku + 6u], x[ku + 7u]);

            let q = unpack_block_group(blk_off, u);
            let q0 = q[0];
            let q1 = q[1];
            blk_sum += dot(x0, q0) + dot(x1, q1);
        }
        acc += d * blk_sum;
        blk += 64u;
    }

    smem[lid.x] = acc;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            smem[lid.x] += smem[lid.x + stride];
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        y[params.out_row_offset + row] = smem[0];
    }
}

// Prefill GEMM: M_TILE = 8 (one workgroup of 64 threads per (output row n, m_tile); zero register spilling)
@compute @workgroup_size(64, 1, 1)
fn gemm_q4(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x + wg_id.y * 65535u;
    let m_base = wg_id.z * 8u;
    if (row >= params.N || m_base >= params.M) {
        return;
    }

    let m0 = m_base;
    let m1 = min(m_base + 1u, params.M - 1u);
    let m2 = min(m_base + 2u, params.M - 1u);
    let m3 = min(m_base + 3u, params.M - 1u);
    let m4 = min(m_base + 4u, params.M - 1u);
    let m5 = min(m_base + 5u, params.M - 1u);
    let m6 = min(m_base + 6u, params.M - 1u);
    let m7 = min(m_base + 7u, params.M - 1u);

    let num_blocks = params.K / 32u;
    let row_byte_base = row * num_blocks * WEIGHT_BLOCK_BYTES;
    var acc0: vec4<f32> = vec4<f32>(0.0);
    var acc1: vec4<f32> = vec4<f32>(0.0);

    var blk = lid.x;
    while (blk < num_blocks) {
        let blk_off = row_byte_base + blk * WEIGHT_BLOCK_BYTES;
        let d = block_scale(blk_off);
        let k_base = blk * 32u;

        var b0: vec4<f32> = vec4<f32>(0.0);
        var b1: vec4<f32> = vec4<f32>(0.0);
        for (var u = 0u; u < 4u; u++) {
            let q = unpack_block_group(blk_off, u);
            let q0 = q[0];
            let q1 = q[1];
            let ku = k_base + u * 8u;

            let k0 = m0 * params.K + ku;
            b0.x += dot(vec4<f32>(x[k0], x[k0 + 1u], x[k0 + 2u], x[k0 + 3u]), q0)
                  + dot(vec4<f32>(x[k0 + 4u], x[k0 + 5u], x[k0 + 6u], x[k0 + 7u]), q1);
            let k1 = m1 * params.K + ku;
            b0.y += dot(vec4<f32>(x[k1], x[k1 + 1u], x[k1 + 2u], x[k1 + 3u]), q0)
                  + dot(vec4<f32>(x[k1 + 4u], x[k1 + 5u], x[k1 + 6u], x[k1 + 7u]), q1);
            let k2 = m2 * params.K + ku;
            b0.z += dot(vec4<f32>(x[k2], x[k2 + 1u], x[k2 + 2u], x[k2 + 3u]), q0)
                  + dot(vec4<f32>(x[k2 + 4u], x[k2 + 5u], x[k2 + 6u], x[k2 + 7u]), q1);
            let k3 = m3 * params.K + ku;
            b0.w += dot(vec4<f32>(x[k3], x[k3 + 1u], x[k3 + 2u], x[k3 + 3u]), q0)
                  + dot(vec4<f32>(x[k3 + 4u], x[k3 + 5u], x[k3 + 6u], x[k3 + 7u]), q1);

            let k4 = m4 * params.K + ku;
            b1.x += dot(vec4<f32>(x[k4], x[k4 + 1u], x[k4 + 2u], x[k4 + 3u]), q0)
                  + dot(vec4<f32>(x[k4 + 4u], x[k4 + 5u], x[k4 + 6u], x[k4 + 7u]), q1);
            let k5 = m5 * params.K + ku;
            b1.y += dot(vec4<f32>(x[k5], x[k5 + 1u], x[k5 + 2u], x[k5 + 3u]), q0)
                  + dot(vec4<f32>(x[k5 + 4u], x[k5 + 5u], x[k5 + 6u], x[k5 + 7u]), q1);
            let k6 = m6 * params.K + ku;
            b1.z += dot(vec4<f32>(x[k6], x[k6 + 1u], x[k6 + 2u], x[k6 + 3u]), q0)
                  + dot(vec4<f32>(x[k6 + 4u], x[k6 + 5u], x[k6 + 6u], x[k6 + 7u]), q1);
            let k7 = m7 * params.K + ku;
            b1.w += dot(vec4<f32>(x[k7], x[k7 + 1u], x[k7 + 2u], x[k7 + 3u]), q0)
                  + dot(vec4<f32>(x[k7 + 4u], x[k7 + 5u], x[k7 + 6u], x[k7 + 7u]), q1);
        }
        acc0 += b0 * d;
        acc1 += b1 * d;
        blk += 64u;
    }

    smem4[lid.x] = acc0;
    smem4_hi[lid.x] = acc1;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            smem4[lid.x] += smem4[lid.x + stride];
            smem4_hi[lid.x] += smem4_hi[lid.x + stride];
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        let r0 = smem4[0];
        let r1 = smem4_hi[0];
        let out_col = params.out_row_offset + row;
        y[m_base * params.N + out_col] = r0.x;
        if (m_base + 1u < params.M) { y[(m_base + 1u) * params.N + out_col] = r0.y; }
        if (m_base + 2u < params.M) { y[(m_base + 2u) * params.N + out_col] = r0.z; }
        if (m_base + 3u < params.M) { y[(m_base + 3u) * params.N + out_col] = r0.w; }
        if (m_base + 4u < params.M) { y[(m_base + 4u) * params.N + out_col] = r1.x; }
        if (m_base + 5u < params.M) { y[(m_base + 5u) * params.N + out_col] = r1.y; }
        if (m_base + 6u < params.M) { y[(m_base + 6u) * params.N + out_col] = r1.z; }
        if (m_base + 7u < params.M) { y[(m_base + 7u) * params.N + out_col] = r1.w; }
    }
}
