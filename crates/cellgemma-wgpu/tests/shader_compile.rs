use cellgemma_wgpu::pipelines::Pipelines;
use cellgemma_wgpu::GpuContext;

#[test]
fn test_wgpu_shaders_compile_on_adapter() {
    let ctx = pollster::block_on(GpuContext::new(true)).expect("GPU adapter");
    println!("Adapter: {} ({})", ctx.summary.name, ctx.summary.backend);
    let _pipelines = Pipelines::new(&ctx.device);
}
