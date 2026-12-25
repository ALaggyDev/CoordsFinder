//! Shared wgpu device initialization and buffer readback.

use std::sync::mpsc;

pub use crate::rules::texture::gpu::GpuScanner;

pub(crate) struct GpuDevice {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) max_workgroups_per_dimension: u32,
    pub(crate) adapter_info: wgpu::AdapterInfo,
}

impl GpuDevice {
    pub(crate) fn open(required_features: wgpu::Features) -> Result<Self, String> {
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

            Ok(Self {
                device,
                queue,
                max_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
                adapter_info,
            })
        })
    }

    pub(crate) fn read_buffer(&self, buffer: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, String> {
        let (sender, receiver) = mpsc::sync_channel(1);
        wgpu::util::DownloadBuffer::read_buffer(
            &self.device,
            &self.queue,
            &buffer.slice(..size),
            move |result| {
                let result = result
                    .map(|download| download.to_vec())
                    .map_err(|error| format!("could not read GPU results: {error}"));
                let _ = sender.send(result);
            },
        );
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("GPU wait failed: {error}"))?;
        receiver
            .recv()
            .map_err(|_| "GPU result callback did not complete".to_owned())?
    }
}
