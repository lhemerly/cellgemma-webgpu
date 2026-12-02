struct ElemParams {
    len: u32,
    scalar: f32,
    stride: u32,
    offset: u32,
}

@group(0) @binding(0) var<uniform> params: ElemParams;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

fn gelu_pytorch_tanh(x: f32) -> f32 {
    let k = 0.7978845608028654; // sqrt(2 / pi)
    let inner = clamp(k * (x + 0.044715 * x * x * x), -15.0, 15.0);
    return 0.5 * x * (1.0 + tanh(inner));
}

// a[i] = gelu_pytorch_tanh(a[i]) * b[i]
@compute @workgroup_size(64, 1, 1)
fn geglu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    a[i] = gelu_pytorch_tanh(a[i]) * b[i];
}

// a[i] = a[i] + b[i] * params.scalar
@compute @workgroup_size(64, 1, 1)
fn add_scaled_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    a[i] = a[i] + b[i] * params.scalar;
}

// a[i] = (a[i] + b[i]) * params.scalar
@compute @workgroup_size(64, 1, 1)
fn add_then_scale_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    a[i] = (a[i] + b[i]) * params.scalar;
}

// a[i] *= params.scalar
@compute @workgroup_size(64, 1, 1)
fn scale_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    a[i] = a[i] * params.scalar;
}

// a[i] = params.scalar * tanh(a[i] / params.scalar)
@compute @workgroup_size(64, 1, 1)
fn softcap_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    let cap = params.scalar;
    let scaled = clamp(a[i] / cap, -15.0, 15.0);
    a[i] = cap * tanh(scaled);
}

// a[i] = b[(i / 256u) * params.stride + params.offset + (i % 256u)]
@compute @workgroup_size(64, 1, 1)
fn gather_ple_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 64u;
    if (i >= params.len) {
        return;
    }
    let m = i / 256u;
    let d = i % 256u;
    a[i] = b[m * params.stride + params.offset + d];
}
