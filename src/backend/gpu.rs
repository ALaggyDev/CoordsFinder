//! Shared wgpu device initialization and buffer readback.

use std::sync::mpsc;

use crate::rules::texture::gpu::TextureKernel;

/// GPU scanner created by [`Search::create_gpu`](crate::search::Search::create_gpu).
pub struct GpuScanner {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) kernel: TextureKernel,
    pub(crate) max_workgroups_per_dimension: u32,
    adapter_info: wgpu::AdapterInfo,
}

impl GpuScanner {
    pub(crate) fn open(
        required_features: wgpu::Features,
        make_kernel: impl FnOnce(&wgpu::Device) -> TextureKernel,
    ) -> Result<Self, String> {
        pollster::block_on(async move {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(|error| format!("could not find a wgpu adapter: {error}"))?;
            let adapter_info = adapter.get_info();
            let missing_features = required_features - adapter.features();
            if !missing_features.is_empty() {
                return Err(format!(
                    "wgpu adapter '{}' is missing required features {missing_features:?}",
                    adapter_info.name
                ));
            }
            let limits = adapter.limits();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("CoordsFinder device"),
                    required_features,
                    required_limits: wgpu::Limits::default().using_resolution(limits.clone()),
                    ..Default::default()
                })
                .await
                .map_err(|error| format!("could not create wgpu device: {error}"))?;

            let kernel = make_kernel(&device);
            Ok(Self {
                device,
                queue,
                kernel,
                max_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
                adapter_info,
            })
        })
    }

    /// Returns the human-readable name reported by the selected adapter.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_info.name
    }

    /// Returns the graphics API used by the selected adapter.
    pub fn adapter_backend(&self) -> wgpu::Backend {
        self.adapter_info.backend
    }
}

pub(crate) fn read_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u8>, String> {
    let (sender, receiver) = mpsc::sync_channel(1);
    wgpu::util::DownloadBuffer::read_buffer(device, queue, &buffer.slice(..size), move |result| {
        let result = result
            .map(|download| download.to_vec())
            .map_err(|error| format!("could not read GPU results: {error}"));
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| format!("GPU wait failed: {error}"))?;
    receiver
        .recv()
        .map_err(|_| "GPU result callback did not complete".to_owned())?
}
