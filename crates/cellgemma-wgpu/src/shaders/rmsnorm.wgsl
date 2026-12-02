struct RmsNormParams {
    num_rows: u32,
    dim: u32,
    eps: f32,
    with_scale: u32,
}

@group(0) @binding(0) var<uniform> params: RmsNormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x + wg_id.y * 65535u;
    if (row >= params.num_rows) {
        return;
    }

    let base = row * params.dim;
    var sum_sq: f32 = 0.0;
    var i = lid.x;
    while (i < params.dim) {
        let v = x[base + i];
        sum_sq += v * v;
        i += 64u;
    }

    smem[lid.x] = sum_sq;
    workgroupBarrier();

    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            smem[lid.x] += smem[lid.x + stride];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(params.dim) + params.eps);

    i = lid.x;
    if (params.with_scale != 0u) {
        while (i < params.dim) {
            out[base + i] = x[base + i] * inv_rms * weight[i];
            i += 64u;
        }
    } else {
        while (i < params.dim) {
            out[base + i] = x[base + i] * inv_rms;
            i += 64u;
        }
    }
}
