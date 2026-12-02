use crate::{Result, WgpuError};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterInfoSummary {
    pub name: String,
    pub vendor: String,
    pub architecture: String,
    #[serde(rename = "deviceType")]
    pub device_type: String,
    pub backend: String,
    #[serde(rename = "maxBufferSize")]
    pub max_buffer_size: u64,
    #[serde(rename = "maxStorageBufferBindingSize")]
    pub max_storage_buffer_binding_size: u32,
    #[serde(rename = "maxComputeWorkgroupStorageSize")]
    pub max_compute_workgroup_storage_size: u32,
    #[serde(rename = "estimatedVramBytes")]
    pub estimated_vram_bytes: u64,
}

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub summary: AdapterInfoSummary,
}

impl GpuContext {
    pub async fn new(high_performance: bool) -> Result<Self> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let power_preference = if high_performance {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        };

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(WgpuError::NoAdapter)?;

        let adapter_limits = adapter.limits();
        let info = adapter.get_info();

        let mut required_limits = wgpu::Limits::downlevel_defaults();
        required_limits.max_buffer_size = adapter_limits.max_buffer_size.min(1024 * 1024 * 1024);
        required_limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(134_217_728);
        required_limits.max_compute_workgroup_storage_size = adapter_limits
            .max_compute_workgroup_storage_size
            .min(32768);
        required_limits.max_compute_invocations_per_workgroup = adapter_limits
            .max_compute_invocations_per_workgroup
            .min(256);
        required_limits.max_compute_workgroups_per_dimension = adapter_limits
            .max_compute_workgroups_per_dimension
            .min(65535);
        required_limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(8);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("cellgemma-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        let estimated_vram_bytes = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 8 * 1024 * 1024 * 1024, // 8 GiB default discrete budget
            wgpu::DeviceType::IntegratedGpu => 4 * 1024 * 1024 * 1024,
            _ => 2 * 1024 * 1024 * 1024,
        };

        let summary = AdapterInfoSummary {
            name: info.name,
            vendor: format!("0x{:04x}", info.vendor),
            architecture: info.driver_info,
            device_type: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            estimated_vram_bytes,
        };

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            summary,
        })
    }
}
