use cellgemma_wgpu::pipelines::Pipelines;
use cellgemma_wgpu::GpuContext;

#[test]
fn test_wgpu_shaders_compile_on_adapter() {
    let ctx = pollster::block_on(GpuContext::new(true)).expect("GPU adapter");
    println!("Adapter: {} ({})", ctx.summary.name, ctx.summary.backend);
    let _pipelines = Pipelines::new(&ctx.device);
}

use cellgemma_core::manifest::Dtype;
use cellgemma_wgpu::pipelines::{EmbedParams, MatmulParams};
use half::{bf16, f16};
use wgpu::util::DeviceExt;

#[test]
fn weight_formats_match_cpu_for_gemv_gemm_and_embedding() {
    let ctx = pollster::block_on(GpuContext::new(true)).expect("GPU adapter");
    let values: Vec<f32> = (0..192).map(|i| ((i % 15) as f32 - 7.0) * 0.25).collect();
    let inputs: Vec<f32> = (0..128).map(|i| ((i % 11) as f32 - 5.0) * 0.125).collect();
    for dtype in [Dtype::Q4_0, Dtype::Q8_0, Dtype::BF16] {
        let p = Pipelines::for_weights(&ctx.device, dtype);
        let mut bytes = Vec::new();
        for block in values.chunks_exact(32) {
            if dtype == Dtype::BF16 {
                for &x in block {
                    bytes.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
                }
                continue;
            }
            bytes.extend_from_slice(&f16::from_f32(0.25).to_le_bytes());
            if dtype == Dtype::Q4_0 {
                bytes.extend(block.chunks_exact(2).map(|v| {
                    ((v[0] * 4.0) as i8 + 8) as u8 | ((((v[1] * 4.0) as i8 + 8) as u8) << 4)
                }));
            } else {
                bytes.extend(block.iter().map(|x| (x * 4.0) as i8 as u8));
            }
        }
        for m in [1u32, 2] {
            let u = MatmulParams {
                m,
                n: 3,
                k: 64,
                out_row_offset: 0,
            };
            let got = dispatch(
                &ctx,
                if m == 1 { &p.gemv_q4 } else { &p.gemm_q4 },
                &p.bgl_matmul,
                bytemuck::bytes_of(&u),
                bytemuck::cast_slice(&inputs),
                &bytes,
                3 * m as usize,
                (3, 1, 1),
            );
            let expected: Vec<f32> = inputs
                .chunks_exact(64)
                .take(m as usize)
                .flat_map(|x| {
                    values
                        .chunks_exact(64)
                        .map(move |w| x.iter().zip(w).map(|(x, w)| x * w).sum())
                })
                .collect();
            assert_eq!(got, expected, "{dtype:?}, m={m}");
        }
        let u = EmbedParams {
            seq_len: 1,
            dim: 64,
            row_offset: 20,
            num_rows: 3,
            scale: 2.0,
            out_stride: 64,
            out_offset: 0,
            _pad2: 0,
        };
        let got = dispatch(
            &ctx,
            &p.embed_q4,
            &p.bgl_embed,
            bytemuck::bytes_of(&u),
            bytemuck::bytes_of(&21u32),
            &bytes,
            64,
            (1, 1, 1),
        );
        let expected: Vec<f32> = values[64..128].iter().map(|x| 2.0 * x).collect();
        assert_eq!(got, expected, "{dtype:?} embedding");
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    layout: &wgpu::BindGroupLayout,
    uniform: &[u8],
    input: &[u8],
    weights: &[u8],
    floats: usize,
    grid: (u32, u32, u32),
) -> Vec<f32> {
    use wgpu::BufferUsages as U;
    let dev = &ctx.device;
    let make = |bytes, usage| {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage,
        })
    };
    let uniform = make(uniform, U::UNIFORM);
    let input = make(input, U::STORAGE);
    let weights = make(weights, U::STORAGE);
    let out = make(&vec![0u8; floats * 4], U::STORAGE | U::COPY_SRC);
    let size = (floats * 4) as u64;
    let rb = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: U::COPY_DST | U::MAP_READ,
        mapped_at_creation: false,
    });
    let entries: Vec<_> = [&uniform, &input, &weights, &out]
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    });
    let mut cmd = dev.create_command_encoder(&Default::default());
    {
        let mut pass = cmd.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[0]);
        pass.dispatch_workgroups(grid.0, grid.1, grid.2);
    }
    cmd.copy_buffer_to_buffer(&out, 0, &rb, 0, size);
    ctx.queue.submit([cmd.finish()]);
    let slice = rb.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = dev.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let vals = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    rb.unmap();
    vals
}
