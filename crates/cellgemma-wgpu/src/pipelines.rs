use cellgemma_core::manifest::Dtype;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MatmulParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub out_row_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EmbedParams {
    pub seq_len: u32,
    pub dim: u32,
    pub row_offset: u32,
    pub num_rows: u32,
    pub scale: f32,
    pub out_stride: u32,
    pub out_offset: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RmsNormParams {
    pub num_rows: u32,
    pub dim: u32,
    pub eps: f32,
    pub with_scale: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RopeParams {
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub pos_offset: u32,
    pub rope_theta: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct KvUpdateParams {
    pub seq_len: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub pos_offset: u32,
    pub kv_capacity: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FlashAttnParams {
    pub q_len: u32,
    pub pos_offset: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_capacity: u32,
    pub sliding_window: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ElemParams {
    pub len: u32,
    pub scalar: f32,
    pub stride: u32,
    pub offset: u32,
}

pub struct UniformArena {
    pub buffer: wgpu::Buffer,
    staging: Vec<u8>,
    capacity: usize,
}

impl UniformArena {
    pub fn new(device: &wgpu::Device, max_slots: usize) -> Self {
        let capacity = max_slots * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform-arena"),
            size: capacity as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            staging: Vec::with_capacity(capacity),
            capacity,
        }
    }

    pub fn clear(&mut self) {
        self.staging.clear();
    }

    pub fn push<T: Pod>(&mut self, val: &T) -> u32 {
        let offset = self.staging.len();
        assert!(offset + 256 <= self.capacity, "UniformArena overflow");
        let bytes = bytemuck::bytes_of(val);
        self.staging.extend_from_slice(bytes);
        self.staging.resize(offset + 256, 0);
        offset as u32
    }

    pub fn upload(&self, queue: &wgpu::Queue) {
        if !self.staging.is_empty() {
            queue.write_buffer(&self.buffer, 0, &self.staging);
        }
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, min_size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: std::num::NonZeroU64::new(min_size),
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub struct Pipelines {
    pub bgl_matmul: wgpu::BindGroupLayout,
    pub gemv_q4: wgpu::ComputePipeline,
    pub gemm_q4: wgpu::ComputePipeline,

    pub bgl_embed: wgpu::BindGroupLayout,
    pub embed_q4: wgpu::ComputePipeline,

    pub bgl_rmsnorm: wgpu::BindGroupLayout,
    pub rmsnorm: wgpu::ComputePipeline,

    pub bgl_rope: wgpu::BindGroupLayout,
    pub apply_rope: wgpu::ComputePipeline,

    pub bgl_kv_update: wgpu::BindGroupLayout,
    pub kv_update: wgpu::ComputePipeline,

    pub bgl_flash_attn: wgpu::BindGroupLayout,
    pub flash_attention: wgpu::ComputePipeline,

    pub bgl_elem: wgpu::BindGroupLayout,
    pub geglu_inplace: wgpu::ComputePipeline,
    pub add_scaled_inplace: wgpu::ComputePipeline,
    pub add_then_scale_inplace: wgpu::ComputePipeline,
    pub scale_inplace: wgpu::ComputePipeline,
    pub softcap_inplace: wgpu::ComputePipeline,
    pub gather_ple_layer: wgpu::ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::for_weights(device, Dtype::Q4_0)
    }

    pub fn for_weights(device: &wgpu::Device, dtype: Dtype) -> Self {
        let (mode, block_bytes) = match dtype {
            Dtype::Q4_0 => (0, 18),
            Dtype::Q8_0 => (1, 34),
            Dtype::BF16 => (2, 64),
            _ => unreachable!("not a matrix format"),
        };
        let specialize = |body: &str| format!(
            "const WEIGHT_MODE: u32 = {mode}u;\nconst WEIGHT_BLOCK_BYTES: u32 = {block_bytes}u;\n{body}"
        );
        let sh_matmul = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_matmul"),
            source: wgpu::ShaderSource::Wgsl(specialize(include_str!("shaders/q4_matmul.wgsl")).into()),
        });
        let sh_embed = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_embed"),
            source: wgpu::ShaderSource::Wgsl(specialize(include_str!("shaders/q4_embed.wgsl")).into()),
        });
        let sh_rmsnorm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rmsnorm"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rmsnorm.wgsl").into()),
        });
        let sh_rope = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rope"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/rope.wgsl").into()),
        });
        let sh_kv_update = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kv_update"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/kv_update.wgsl").into()),
        });
        let sh_flash_attn = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flash_attention"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/flash_attention.wgsl").into()),
        });
        let sh_elem = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("elementwise"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/elementwise.wgsl").into()),
        });

        let bgl_matmul = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_matmul"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<MatmulParams>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let gemv_q4 = make_pipeline(device, "gemv_q4", &sh_matmul, "gemv_q4", &bgl_matmul);
        let gemm_q4 = make_pipeline(device, "gemm_q4", &sh_matmul, "gemm_q4", &bgl_matmul);

        let bgl_embed = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_embed"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<EmbedParams>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let embed_q4 = make_pipeline(device, "embed_q4", &sh_embed, "embed_q4", &bgl_embed);

        let bgl_rmsnorm = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rmsnorm"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<RmsNormParams>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });
        let rmsnorm = make_pipeline(device, "rmsnorm", &sh_rmsnorm, "rmsnorm", &bgl_rmsnorm);

        let bgl_rope = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rope"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<RopeParams>() as u64),
                storage_entry(1, false),
            ],
        });
        let apply_rope = make_pipeline(device, "apply_rope", &sh_rope, "apply_rope", &bgl_rope);

        let bgl_kv_update = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_kv_update"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<KvUpdateParams>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let kv_update = make_pipeline(device, "kv_update", &sh_kv_update, "kv_update", &bgl_kv_update);

        let bgl_flash_attn = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_flash_attn"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<FlashAttnParams>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });
        let flash_attention = make_pipeline(
            device,
            "flash_attention",
            &sh_flash_attn,
            "flash_attention",
            &bgl_flash_attn,
        );

        let bgl_elem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_elem"),
            entries: &[
                uniform_entry(0, std::mem::size_of::<ElemParams>() as u64),
                storage_entry(1, false),
                storage_entry(2, true),
            ],
        });
        let geglu_inplace = make_pipeline(device, "geglu_inplace", &sh_elem, "geglu_inplace", &bgl_elem);
        let add_scaled_inplace = make_pipeline(
            device,
            "add_scaled_inplace",
            &sh_elem,
            "add_scaled_inplace",
            &bgl_elem,
        );
        let add_then_scale_inplace = make_pipeline(
            device,
            "add_then_scale_inplace",
            &sh_elem,
            "add_then_scale_inplace",
            &bgl_elem,
        );
        let scale_inplace = make_pipeline(device, "scale_inplace", &sh_elem, "scale_inplace", &bgl_elem);
        let softcap_inplace = make_pipeline(
            device,
            "softcap_inplace",
            &sh_elem,
            "softcap_inplace",
            &bgl_elem,
        );
        let gather_ple_layer = make_pipeline(
            device,
            "gather_ple_layer",
            &sh_elem,
            "gather_ple_layer",
            &bgl_elem,
        );

        Self {
            bgl_matmul,
            gemv_q4,
            gemm_q4,
            bgl_embed,
            embed_q4,
            bgl_rmsnorm,
            rmsnorm,
            bgl_rope,
            apply_rope,
            bgl_kv_update,
            kv_update,
            bgl_flash_attn,
            flash_attention,
            bgl_elem,
            geglu_inplace,
            add_scaled_inplace,
            add_then_scale_inplace,
            scale_inplace,
            softcap_inplace,
            gather_ple_layer,
        }
    }
}
