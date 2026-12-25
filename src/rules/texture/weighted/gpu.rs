//! Texture-specific wgpu pipeline, mask uploads, and result dispatch.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::constraints::{CompiledRotation, MAX_FILTER_COUNT};
use super::{Search as WeightedSearch, TextureAlgorithm};
use crate::backend::gpu::GpuDevice;
use crate::config::{IntRange, SearchSettings};
use crate::search::plan::{PlanSummary, ScanPlan, WorkItem, candidate_count, plan_search};
use crate::types::Match;

const RESULT_CAPACITY: u32 = 262_144;
const WORKGROUP_XZ: u32 = 16;
const CANDIDATES_PER_THREAD_Y: u32 = 32;

#[derive(Clone, Copy, Eq, PartialEq)]
struct ShaderSpecialization {
    algorithm: TextureAlgorithm,
    error_tolerance: i32,
    y_start: i32,
    y_end: i32,
}

impl ShaderSpecialization {
    fn new(textures: &WeightedSearch, range: IntRange) -> Self {
        Self {
            algorithm: textures.algorithm,
            error_tolerance: textures.max_errors,
            y_start: range.start,
            y_end: range.end,
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuFilter {
    // One 16-byte uniform record: xyz offsets, then the 16-way acceptance mask.
    values: [i32; 4],
}

impl From<CompiledRotation> for GpuFilter {
    fn from(value: CompiledRotation) -> Self {
        Self {
            values: [value.x, value.y, value.z, i32::from(value.accepted_indices)],
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuResult {
    x: i32,
    y: i32,
    z: i32,
    mismatches: i32,
    direction: i32,
}

impl From<GpuResult> for Match {
    fn from(value: GpuResult) -> Self {
        Self {
            x: value.x,
            y: value.y,
            z: value.z,
            mismatches: value.mismatches,
            direction: value.direction,
        }
    }
}

struct TextureKernel {
    pipeline: Box<wgpu::ComputePipeline>,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    filters: wgpu::Buffer,
    results: wgpu::Buffer,
    counters: wgpu::Buffer,
    specialization: ShaderSpecialization,
}

impl TextureKernel {
    fn new(device: &wgpu::Device, specialization: ShaderSpecialization) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CoordsFinder search shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("search.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CoordsFinder search bind group layout"),
            entries: &[
                uniform_layout_entry(0),
                uniform_layout_entry(1),
                storage_layout_entry(2, false),
                storage_layout_entry(3, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CoordsFinder search pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        // A process scans one config, so compile only the exact kernel it needs.
        let y_span = i64::from(specialization.y_end) - i64::from(specialization.y_start);
        let constants = [
            ("TEXTURE_ALGORITHM", specialization.algorithm as u32 as f64),
            ("ERROR_TOLERANCE", specialization.error_tolerance as f64),
            ("Y_START", specialization.y_start as f64),
            ("Y_SPAN", y_span as f64),
        ];
        let pipeline = Box::new(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("CoordsFinder config-specialized search pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("search"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            }),
        );

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("search parameters"),
            size: 7 * 4,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let filters = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture filters"),
            size: (MAX_FILTER_COUNT * size_of::<GpuFilter>()) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let result_bytes = u64::from(RESULT_CAPACITY) * size_of::<GpuResult>() as u64;
        let results = storage_buffer(device, "search results", result_bytes, true);
        let counters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("search counters"),
            contents: bytemuck::bytes_of(&[0_u32; 2]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CoordsFinder search bindings"),
            layout: &bind_group_layout,
            entries: &[
                binding(0, &params),
                binding(1, &filters),
                binding(2, &results),
                binding(3, &counters),
            ],
        });
        Self {
            pipeline,
            bind_group,
            params,
            filters,
            results,
            counters,
            specialization,
        }
    }
}

/// A validated GPU search plan. The adapter is opened separately.
pub struct GpuPlan<'a> {
    tiles: ScanPlan<'a>,
    textures: &'a WeightedSearch,
}

impl<'a> GpuPlan<'a> {
    pub(crate) fn new(
        settings: &'a SearchSettings,
        textures: &'a WeightedSearch,
    ) -> Result<Self, String> {
        if textures.filters.directions.iter().any(|direction| {
            direction.forced_errors <= textures.max_errors
                && !(1..=MAX_FILTER_COUNT).contains(&direction.constraints.len())
        }) {
            return Err(format!(
                "GPU texture scans need 1 to {} usable texture blocks per viable heading",
                MAX_FILTER_COUNT
            ));
        }
        let tiles = plan_search(settings, settings.gpu_tile_size)?;
        Ok(Self { tiles, textures })
    }

    pub(crate) fn into_tiles(self) -> ScanPlan<'a> {
        self.tiles
    }

    pub fn summary(&self) -> PlanSummary {
        self.tiles.summary()
    }

    /// Opens a compatible adapter and builds the rule's search pipeline.
    pub fn open(&self) -> Result<GpuScanner, String> {
        GpuScanner::new_textures(self.textures, self.tiles.y_range())
    }

    /// Streams matches and progress from the prepared GPU plan.
    pub fn scan(
        &self,
        scanner: &GpuScanner,
        sink: impl FnMut(&[Match]),
        progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        scanner.scan_textures(&self.tiles, self.textures, sink, progress, cancelled)
    }
}

/// A GPU scanner with a pipeline specialized for one search configuration.
pub struct GpuScanner {
    gpu: GpuDevice,
    kernel: TextureKernel,
}

impl GpuScanner {
    fn new_textures(textures: &WeightedSearch, y_range: IntRange) -> Result<Self, String> {
        let gpu = GpuDevice::open(wgpu::Features::SHADER_INT64)?;
        let kernel = TextureKernel::new(&gpu.device, ShaderSpecialization::new(textures, y_range));
        Ok(Self { gpu, kernel })
    }

    /// Returns the human-readable name reported by the selected adapter.
    pub fn adapter_name(&self) -> &str {
        &self.gpu.adapter_info.name
    }

    /// Returns the graphics API used by the selected adapter.
    pub fn adapter_backend(&self) -> wgpu::Backend {
        self.gpu.adapter_info.backend
    }

    fn scan_textures(
        &self,
        plan: &ScanPlan<'_>,
        textures: &WeightedSearch,
        mut sink: impl FnMut(&[Match]),
        mut progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        if self.kernel.specialization != ShaderSpecialization::new(textures, plan.y_range()) {
            return Err("GPU scanner was used with a different shader configuration".to_owned());
        }
        let prepared = &textures.filters;
        let filters: Vec<Vec<GpuFilter>> = prepared
            .directions
            .iter()
            .map(|direction| {
                direction
                    .constraints
                    .iter()
                    .copied()
                    .map(GpuFilter::from)
                    .collect()
            })
            .collect();

        let mut candidates = 0_u64;
        let mut pending = Vec::new();
        'tiles: for (index, item) in plan.iter().enumerate() {
            if cancelled() {
                break;
            }
            let direction_filter = &prepared.directions[item.direction_index];
            if direction_filter.forced_errors > textures.max_errors {
                candidates = candidates.saturating_add(candidate_count(&item).0);
                progress(candidates, index + 1);
                continue;
            }
            self.gpu.queue.write_buffer(
                &self.kernel.filters,
                0,
                bytemuck::cast_slice(&filters[item.direction_index]),
            );
            pending.push(item);
            while let Some(part) = pending.pop() {
                if cancelled() {
                    break 'tiles;
                }
                match self.dispatch(
                    &part,
                    direction_filter.forced_errors,
                    direction_filter.constraints.len(),
                )? {
                    Some(matches) if !matches.is_empty() => sink(&matches),
                    Some(_) => {}
                    None => {
                        // The shader discarded excess matches. Retry the entire
                        // region in disjoint pieces before emitting any results.
                        let [first, second] = split_tile(part).ok_or_else(|| {
                            format!("a GPU column exceeded {RESULT_CAPACITY} matches; narrow the Y range or use --backend cpu")
                        })?;
                        pending.extend([second, first]);
                    }
                }
            }
            candidates = candidates.saturating_add(candidate_count(&item).0);
            progress(candidates, index + 1);
        }
        Ok(())
    }

    fn dispatch(
        &self,
        item: &WorkItem,
        forced_errors: i32,
        filter_count: usize,
    ) -> Result<Option<Vec<Match>>, String> {
        let x_span = (i64::from(item.end.x) - i64::from(item.start.x)) as u32;
        let y_span = (i64::from(item.end.y) - i64::from(item.start.y)) as u32;
        let z_span = (i64::from(item.end.z) - i64::from(item.start.z)) as u32;
        let workgroups = [
            x_span.div_ceil(WORKGROUP_XZ),
            y_span.div_ceil(CANDIDATES_PER_THREAD_Y),
            z_span.div_ceil(WORKGROUP_XZ),
        ];
        if workgroups
            .iter()
            .any(|&count| count > self.gpu.max_workgroups_per_dimension)
        {
            return Err(
                "GPU tile size or Y range exceeds this adapter's dispatch limits".to_owned(),
            );
        }
        let params = [
            item.start.x as u32,
            item.start.z as u32,
            x_span,
            z_span,
            item.direction as u32,
            forced_errors as u32,
            filter_count as u32,
        ];
        self.gpu
            .queue
            .write_buffer(&self.kernel.params, 0, bytemuck::bytes_of(&params));
        self.gpu
            .queue
            .write_buffer(&self.kernel.counters, 0, bytemuck::bytes_of(&[0_u32; 2]));

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("CoordsFinder search commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("CoordsFinder search pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &self.kernel.bind_group, &[]);
            pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
        }
        self.gpu.queue.submit([encoder.finish()]);

        let counter_bytes = self.gpu.read_buffer(&self.kernel.counters, 8)?;
        let counters: &[u32] = bytemuck::cast_slice(&counter_bytes);
        if counters[1] != 0 {
            return Ok(None);
        }
        if counters[0] == 0 {
            return Ok(Some(Vec::new()));
        }
        let result_bytes = u64::from(counters[0]) * size_of::<GpuResult>() as u64;
        let bytes = self.gpu.read_buffer(&self.kernel.results, result_bytes)?;
        Ok(Some(
            bytemuck::cast_slice::<u8, GpuResult>(&bytes)
                .iter()
                .copied()
                .map(Match::from)
                .collect(),
        ))
    }
}

fn split_tile(item: WorkItem) -> Option<[WorkItem; 2]> {
    let x_span = i64::from(item.end.x) - i64::from(item.start.x);
    let z_span = i64::from(item.end.z) - i64::from(item.start.z);
    let (mut first, mut second) = (item, item);
    if x_span >= z_span && x_span > 1 {
        let middle = (i64::from(item.start.x) + x_span / 2) as i32;
        first.end.x = middle;
        second.start.x = middle;
    } else if z_span > 1 {
        let middle = (i64::from(item.start.z) + z_span / 2) as i32;
        first.end.z = middle;
        second.start.z = middle;
    } else {
        return None;
    }
    Some([first, second])
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    writable: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if writable {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn uniform_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::backend::cpu::CpuScanner;
    use crate::config::{IntRange, ScanOrder, TileSize, legacy::LegacyConfig};
    use crate::rules::texture::get_texture;
    use crate::rules::texture::{faces::Face, legacy::RotationInfo};
    use crate::search::Search;

    #[test]
    fn search_shader_is_valid_wgsl() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("search.wgsl")).unwrap();
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SHADER_INT64,
        );
        validator.validate(&module).unwrap();
    }

    #[test]
    fn gpu_matches_all_reference_algorithms_when_available() {
        for algorithm in [
            TextureAlgorithm::Vanilla1,
            TextureAlgorithm::Vanilla2,
            TextureAlgorithm::Vanilla3,
            TextureAlgorithm::Sodium1,
            TextureAlgorithm::Sodium2,
            TextureAlgorithm::Bedrock,
        ] {
            let mut config = LegacyConfig {
                algorithm,
                scan_order: ScanOrder::Linear,
                directions: vec![0],
                x_range: IntRange { start: 0, end: 1 },
                y_range: IntRange { start: 0, end: 1 },
                z_range: IntRange { start: 0, end: 1 },
                gpu_tile_size: TileSize { x: 1, z: 1 },
                filter: vec![RotationInfo::new(0, 0, 0, 0, false)],
                ..LegacyConfig::default()
            };
            let Ok(scanner) = Search::from_legacy(config.clone()).unwrap().create_gpu() else {
                eprintln!("skipping GPU test: no compatible adapter");
                return;
            };
            for coordinate in [
                (0, 0, 0),
                (4096, 0, 4096),
                (-1, 0, -3),
                (i32::MIN, 0, i32::MAX - 1),
            ] {
                config.x_range = IntRange {
                    start: coordinate.0,
                    end: coordinate.0 + 1,
                };
                config.z_range = IntRange {
                    start: coordinate.2,
                    end: coordinate.2 + 1,
                };
                config.filter[0] = RotationInfo::new(
                    0,
                    0,
                    0,
                    get_texture(algorithm, coordinate.0, coordinate.1, coordinate.2, 4),
                    false,
                );
                let search = Search::from_legacy(config.clone()).unwrap();
                let mut matches = Vec::new();
                search
                    .scan_gpu(
                        &scanner,
                        |batch| matches.extend_from_slice(batch),
                        |_, _| {},
                        || false,
                    )
                    .unwrap();
                assert_eq!(
                    matches,
                    vec![Match {
                        x: coordinate.0,
                        y: coordinate.1,
                        z: coordinate.2,
                        mismatches: 0,
                        direction: 0
                    }],
                    "{algorithm}"
                );
            }
        }

        // A tolerance equal to the one-filter length makes every coordinate a
        // match, exposing any skipped or duplicated candidates in Y batching.
        let config = LegacyConfig {
            algorithm: TextureAlgorithm::Vanilla3,
            scan_order: ScanOrder::Linear,
            directions: vec![0],
            x_range: IntRange { start: -4, end: 5 },
            y_range: IntRange {
                start: -17,
                end: 18,
            },
            z_range: IntRange { start: -3, end: 4 },
            error_tolerance: 1,
            gpu_tile_size: TileSize { x: 9, z: 7 },
            filter: vec![RotationInfo::new(0, 0, 0, 0, false)],
            ..LegacyConfig::default()
        };
        let search = Search::from_legacy(config).unwrap();
        let Ok(scanner) = search.create_gpu() else {
            eprintln!("skipping GPU test: no compatible adapter");
            return;
        };
        let mut matches = Vec::new();
        search
            .scan_gpu(
                &scanner,
                |batch| matches.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        let coordinates: HashSet<_> = matches
            .iter()
            .map(|found| (found.x, found.y, found.z))
            .collect();
        assert_eq!(matches.len(), 9 * 35 * 7);
        assert_eq!(coordinates.len(), matches.len());
        for x in -4..5 {
            for y in -17..18 {
                for z in -3..4 {
                    assert!(coordinates.contains(&(x, y, z)));
                }
            }
        }

        let coordinate = (-32..32)
            .find(|&x| get_texture(TextureAlgorithm::Vanilla3, x, 0, 0, 16) == 5)
            .unwrap();
        let config = LegacyConfig {
            algorithm: TextureAlgorithm::Vanilla3,
            scan_order: ScanOrder::Linear,
            directions: vec![0],
            x_range: IntRange {
                start: coordinate,
                end: coordinate + 1,
            },
            y_range: IntRange { start: 0, end: 1 },
            z_range: IntRange { start: 0, end: 1 },
            gpu_tile_size: TileSize { x: 1, z: 1 },
            filter: vec![
                RotationInfo::netherrack(0, 0, 0, 1, Face::Up),
                RotationInfo::netherrack(0, 0, 0, 3, Face::North),
                RotationInfo::netherrack(0, 0, 0, 2, Face::East),
            ],
            ..LegacyConfig::default()
        };
        let search = Search::from_legacy(config).unwrap();
        let scanner = search.create_gpu().unwrap();
        let mut matches = Vec::new();
        search
            .scan_gpu(
                &scanner,
                |batch| matches.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].x, coordinate);
    }

    #[test]
    fn bedrock_gpu_matches_cpu_across_directions_and_tolerances() {
        for tolerance in [0, 1] {
            let config = LegacyConfig {
                algorithm: TextureAlgorithm::Bedrock,
                directions: vec![0, 90, 180, 270],
                x_range: IntRange { start: -8, end: 9 },
                y_range: IntRange {
                    start: -17,
                    end: 18,
                },
                z_range: IntRange { start: -7, end: 8 },
                error_tolerance: tolerance,
                filter: vec![
                    RotationInfo::new(0, 0, 0, 0, false),
                    RotationInfo::new(1, -2, 3, 3, false),
                    RotationInfo::new(-3, 1, -2, 2, false),
                ],
                ..LegacyConfig::default()
            };
            let search = Search::from_legacy(config).unwrap();
            let Ok(gpu) = search.create_gpu() else {
                eprintln!("skipping GPU test: no compatible adapter");
                return;
            };
            let mut expected = Vec::new();
            search
                .scan_cpu(
                    &CpuScanner::new(1).unwrap(),
                    |batch| expected.extend_from_slice(batch),
                    |_, _| {},
                    || false,
                )
                .unwrap();
            let mut actual = Vec::new();
            search
                .scan_gpu(
                    &gpu,
                    |batch| actual.extend_from_slice(batch),
                    |_, _| {},
                    || false,
                )
                .unwrap();
            let key = |m: &Match| (m.x, m.y, m.z, m.direction, m.mismatches);
            actual.sort_unstable_by_key(key);
            expected.sort_unstable_by_key(key);
            assert!(!expected.is_empty());
            assert_eq!(actual, expected, "tolerance {tolerance}");
        }
    }
}
