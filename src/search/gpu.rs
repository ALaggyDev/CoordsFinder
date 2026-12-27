//! Generic wgpu search backend driven by lowered compiled checks.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::backend::gpu::GpuDevice;
use crate::config::{IntRange, SearchSettings};
use crate::rules::{gradient, texture, texture::TextureAlgorithm};
use crate::search::checks::{Check, CheckSet};
use crate::search::plan::{PlanSummary, ScanPlan, WorkItem, candidate_count, plan_search};
use crate::types::Match;

const RESULT_CAPACITY: u32 = 262_144;
const WORKGROUP_XZ: u32 = 16;
const CANDIDATES_PER_THREAD_Y: u32 = 32;

const KIND_TEXTURE: u32 = 0;
const KIND_OFFSET: u32 = 1;
const KIND_GRADIENT: u32 = 2;
const KIND_OPTIFINE: u32 = 3;
const GROUP_END: u32 = 1 << 28;
const MASK_INDEX_MASK: u32 = (1 << 28) - 1;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuFilter {
    values: [i32; 4],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuBoundary {
    values: [i32; 16],
}

impl Default for GpuBoundary {
    fn default() -> Self {
        Self { values: [0; 16] }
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

#[derive(Clone, Copy, Eq, PartialEq)]
enum ProgramMode {
    Weighted,
    Mixed,
}

struct GpuProgram {
    mode: ProgramMode,
    filters: Vec<Vec<GpuFilter>>,
    optifine_masks: Vec<u32>,
    boundary: GpuBoundary,
    max_filters: usize,
    max_errors: i32,
    texture_algorithm: u32,
}

impl GpuProgram {
    fn new(compiled: &CheckSet) -> Result<Self, String> {
        let mut texture_algorithm = None;
        let weighted_only = !compiled.headings().is_empty()
            && compiled.headings().iter().all(|heading| {
                heading.blocks.iter().all(|block| {
                    block.checks.len() == 1
                        && matches!(
                            block.checks[0],
                            Check::Texture(texture::Check::Weighted { .. })
                        )
                })
            });
        let mut filters = Vec::with_capacity(compiled.headings().len());
        let mut optifine_masks = Vec::new();
        let mut max_filters = 1;
        for heading in compiled.headings() {
            let mut direction = Vec::new();
            for block in &heading.blocks {
                for (index, check) in block.checks.iter().enumerate() {
                    let group_end = index + 1 == block.checks.len();
                    let entry = lower_check(
                        *check,
                        &block.position,
                        group_end,
                        compiled.gradient(),
                        &mut texture_algorithm,
                        &mut optifine_masks,
                    )?;
                    direction.push(entry);
                }
            }
            max_filters = max_filters.max(direction.len().max(1));
            filters.push(direction);
        }
        let mut boundary = GpuBoundary::default();
        if let Some(evaluator) = compiled.gradient() {
            let layer = evaluator.layer();
            let transition = evaluator.transition();
            boundary.values[0] = layer.start;
            boundary.values[1] = layer.end;
            boundary.values[2] = transition.start;
            boundary.values[3] = transition.end;
            for (index, cutoff) in evaluator.cutoffs().iter().enumerate().take(7) {
                boundary.values[4 + index] = *cutoff as i32;
            }
            let [low, high] = evaluator.rng_state();
            boundary.values[11] = (low as u32) as i32;
            boundary.values[12] = (low >> 32) as u32 as i32;
            boundary.values[13] = (high as u32) as i32;
            boundary.values[14] = (high >> 32) as u32 as i32;
        }
        Ok(Self {
            mode: if weighted_only {
                ProgramMode::Weighted
            } else {
                ProgramMode::Mixed
            },
            filters,
            optifine_masks,
            boundary,
            max_filters,
            max_errors: compiled.max_errors(),
            texture_algorithm: texture_algorithm.unwrap_or(0),
        })
    }
}

fn record_algorithm(slot: &mut Option<u32>, algorithm: TextureAlgorithm) -> Result<(), String> {
    let algorithm = algorithm as u32;
    match slot {
        Some(existing) if *existing != algorithm => {
            Err("GPU searches do not support mixed texture algorithms".to_owned())
        }
        Some(_) => Ok(()),
        None => {
            *slot = Some(algorithm);
            Ok(())
        }
    }
}

fn lower_check(
    check: Check,
    position: &crate::types::Int3,
    group_end: bool,
    gradient: Option<&gradient::Evaluator>,
    texture_algorithm: &mut Option<u32>,
    optifine_masks: &mut Vec<u32>,
) -> Result<GpuFilter, String> {
    let end_flag = if group_end { GROUP_END } else { 0 };
    let values = match check {
        Check::Texture(texture::Check::Weighted {
            algorithm,
            accepted,
        }) => {
            record_algorithm(texture_algorithm, algorithm)?;
            let tag = (KIND_TEXTURE << 30) | end_flag;
            [
                position.x,
                position.y,
                position.z,
                (u32::from(accepted) | tag) as i32,
            ]
        }
        Check::Texture(texture::Check::Optifine(check)) => {
            let mask_index = (optifine_masks.len() / 2) as u32;
            if mask_index > MASK_INDEX_MASK {
                return Err("too many OptiFine observations for the GPU backend".to_owned());
            }
            let word0 = u32::from(check.masks[0])
                | (u32::from(check.masks[1]) << 8)
                | (u32::from(check.masks[2]) << 16)
                | (u32::from(check.masks[3]) << 24);
            let word1 = u32::from(check.masks[4])
                | (u32::from(check.masks[5]) << 8)
                | (u32::from(check.sides) << 16);
            optifine_masks.push(word0);
            optifine_masks.push(word1);
            let tag = (KIND_OPTIFINE << 30) | end_flag | mask_index;
            [position.x, position.y, position.z, tag as i32]
        }
        Check::Offset(check) => {
            let tag = (KIND_OFFSET << 30) | end_flag;
            let packed = u32::from(check.0[0]) | (u32::from(check.0[1]) << 16);
            [
                position.x,
                position.z,
                packed as i32,
                (u32::from(check.0[2]) | tag) as i32,
            ]
        }
        Check::Gradient(check) => {
            gradient.expect("gradient observations have a compiled evaluator");
            let tag = (KIND_GRADIENT << 30) | end_flag;
            [
                position.x,
                position.y,
                position.z,
                (u32::from(check.filled) | tag) as i32,
            ]
        }
    };
    Ok(GpuFilter { values })
}

/// A validated GPU search plan. The adapter is opened separately.
pub struct GpuPlan<'a> {
    tiles: ScanPlan<'a>,
    program: GpuProgram,
}

impl<'a> GpuPlan<'a> {
    pub(crate) fn new(settings: &'a SearchSettings, compiled: &CheckSet) -> Result<Self, String> {
        let program = GpuProgram::new(compiled)?;
        let tiles = plan_search(settings, settings.gpu_tile_size)?;
        Ok(Self { tiles, program })
    }

    pub(crate) fn into_tiles(self) -> ScanPlan<'a> {
        self.tiles
    }

    pub fn summary(&self) -> PlanSummary {
        self.tiles.summary()
    }

    /// Opens a compatible adapter and allocates the reusable search buffers.
    pub fn open(&self) -> Result<GpuScanner, String> {
        GpuScanner::new(
            self.tiles.y_range(),
            self.program.max_filters,
            self.program.optifine_masks.len(),
            self.program.max_errors,
            self.program.texture_algorithm,
            self.program.mode,
        )
    }

    /// Streams matches and progress from the prepared GPU plan.
    pub fn scan(
        &self,
        scanner: &GpuScanner,
        sink: impl FnMut(&[Match]),
        progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        scanner.scan_tiles(&self.tiles, &self.program, sink, progress, cancelled)
    }
}

struct SearchKernel {
    pipeline: Box<wgpu::ComputePipeline>,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    filters: wgpu::Buffer,
    boundary: wgpu::Buffer,
    optifine_masks: wgpu::Buffer,
    results: wgpu::Buffer,
    counters: wgpu::Buffer,
}

impl SearchKernel {
    fn new(
        device: &wgpu::Device,
        y_range: IntRange,
        max_filters: usize,
        max_optifine_words: usize,
        max_errors: i32,
        texture_algorithm: u32,
        mode: ProgramMode,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CoordsFinder search shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CoordsFinder search bind group layout"),
            entries: &[
                uniform_layout_entry(0),
                storage_layout_entry(1, true),
                storage_layout_entry(2, true),
                storage_layout_entry(3, false),
                storage_layout_entry(4, false),
                storage_layout_entry(5, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CoordsFinder search pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let y_span = i64::from(y_range.end) - i64::from(y_range.start);
        let constants = [
            ("TEXTURE_ALGORITHM", texture_algorithm as f64),
            ("ERROR_TOLERANCE", max_errors as f64),
            ("Y_START", y_range.start as f64),
            ("Y_SPAN", y_span as f64),
        ];
        let entry_point = match mode {
            ProgramMode::Weighted => "search_weighted",
            ProgramMode::Mixed => "search_mixed",
        };
        let pipeline = Box::new(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("CoordsFinder config-specialized search pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache: None,
            }),
        );
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("search parameters"),
            size: 6 * 4,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let filters = storage_buffer(
            device,
            "search filters",
            (max_filters.max(1) * size_of::<GpuFilter>()) as u64,
            false,
        );
        let boundary = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("search boundary"),
            contents: bytemuck::bytes_of(&GpuBoundary::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let optifine_masks = storage_buffer(
            device,
            "search optifine masks",
            (max_optifine_words.max(2) * size_of::<u32>()) as u64,
            false,
        );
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
                binding(2, &boundary),
                binding(3, &results),
                binding(4, &counters),
                binding(5, &optifine_masks),
            ],
        });
        Self {
            pipeline,
            bind_group,
            params,
            filters,
            boundary,
            optifine_masks,
            results,
            counters,
        }
    }
}

/// A GPU scanner with one shared pipeline specialized for one search configuration.
pub struct GpuScanner {
    gpu: GpuDevice,
    kernel: SearchKernel,
    y_range: IntRange,
    mode: ProgramMode,
}

impl GpuScanner {
    fn new(
        y_range: IntRange,
        max_filters: usize,
        max_optifine_words: usize,
        max_errors: i32,
        texture_algorithm: u32,
        mode: ProgramMode,
    ) -> Result<Self, String> {
        let gpu = GpuDevice::open(wgpu::Features::SHADER_INT64)?;
        let kernel = SearchKernel::new(
            &gpu.device,
            y_range,
            max_filters,
            max_optifine_words,
            max_errors,
            texture_algorithm,
            mode,
        );
        Ok(Self {
            gpu,
            kernel,
            y_range,
            mode,
        })
    }

    /// Returns the human-readable name reported by the selected adapter.
    pub fn adapter_name(&self) -> &str {
        &self.gpu.adapter_info.name
    }

    /// Returns the graphics API used by the selected adapter.
    pub fn adapter_backend(&self) -> wgpu::Backend {
        self.gpu.adapter_info.backend
    }

    fn scan_tiles(
        &self,
        plan: &ScanPlan<'_>,
        program: &GpuProgram,
        mut sink: impl FnMut(&[Match]),
        mut progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        if self.y_range != plan.y_range() || self.mode != program.mode {
            return Err("GPU scanner was used with a different shader configuration".to_owned());
        }
        if program.mode == ProgramMode::Mixed {
            self.gpu.queue.write_buffer(
                &self.kernel.boundary,
                0,
                bytemuck::bytes_of(&program.boundary),
            );
        }
        if !program.optifine_masks.is_empty() {
            self.gpu.queue.write_buffer(
                &self.kernel.optifine_masks,
                0,
                bytemuck::cast_slice(&program.optifine_masks),
            );
        }
        let mut candidates = 0_u64;
        let mut pending = Vec::new();
        'tiles: for (index, item) in plan.iter().enumerate() {
            if cancelled() {
                break;
            }
            let filters = &program.filters[item.direction_index];
            self.gpu
                .queue
                .write_buffer(&self.kernel.filters, 0, bytemuck::cast_slice(filters));
            let count = filters.len() as u32;
            pending.push(item);
            while let Some(part) = pending.pop() {
                if cancelled() {
                    break 'tiles;
                }
                match self.dispatch(&part, count)? {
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

    fn dispatch(&self, item: &WorkItem, count: u32) -> Result<Option<Vec<Match>>, String> {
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
            count,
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
    use super::*;
    use crate::backend::cpu::CpuScanner;
    use crate::search::Search;

    #[test]
    fn generic_shader_is_valid_wgsl() {
        let module = wgpu::naga::front::wgsl::parse_str(include_str!("gpu.wgsl")).unwrap();
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::SHADER_INT64,
        );
        validator.validate(&module).unwrap();
    }

    fn sorted_matches(mut matches: Vec<Match>) -> Vec<Match> {
        matches.sort_unstable_by_key(|found| {
            (found.x, found.y, found.z, found.direction, found.mismatches)
        });
        matches
    }

    fn assert_gpu_matches_cpu(input: &str) {
        let search = Search::parse(input, "combined.toml").unwrap();
        let Ok(scanner) = search.create_gpu() else {
            eprintln!("skipping GPU test: no compatible adapter");
            return;
        };
        let mut gpu = Vec::new();
        search
            .scan_gpu(
                &scanner,
                |batch| gpu.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        let mut cpu = Vec::new();
        search
            .scan_cpu(
                &CpuScanner::new(2).unwrap(),
                |batch| cpu.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        assert_eq!(sorted_matches(gpu), sorted_matches(cpu));
    }

    #[test]
    fn gpu_matches_cpu_for_combined_rules_when_available() {
        assert_gpu_matches_cpu(include_str!("../../examples/v2.toml"));
        assert_gpu_matches_cpu(
            r#"
schema = 2
[game]
edition = "bedrock"
game_version = "26.71"
texture_rule = "bedrock/isotropic-v1"
[search]
x_range = [0, 1]
y_range = [0, 1]
z_range = [0, 1]
headings = [0, 90, 180, 270]
[[faces]]
pos = [0, 0, 1]
block = "minecraft:netherrack"
face = "up"
turn = 270
mirror = false
[[faces]]
pos = [0, 0, 2]
block = "minecraft:netherrack"
face = "up"
turn = 180
mirror = false
"#,
        );
        assert_gpu_matches_cpu(
            r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.4"
texture_rule = "optifine/natural-v1"
offset_rule = "java/block-offset-v1"
[search]
x_range = [0, 5]
y_range = [0, 2]
z_range = [0, 5]
headings = [0, 90]
max_errors = 1
[[faces]]
pos = [0, 0, 0]
block = "minecraft:birch_log"
face = "up"
turn = 180
mirror = true
[[faces]]
pos = [0, 0, 0]
block = "minecraft:birch_log"
face = "north"
turn = 0
mirror = true
[[offsets]]
pos = [0, 0, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 2, z = 10 }
"#,
        );
        assert_gpu_matches_cpu(
            r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
texture_rule = "java/vanilla-v3"
offset_rule = "java/block-offset-v1"
gradient_rule = "java/bedrock-floor-v3"
world_seed = 12345
[search]
x_range = [0, 8]
y_range = [-62, -61]
z_range = [0, 8]
max_errors = 1
headings = [0, 90]
[[faces]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
face = "north"
turn = 90
mirror = false
[[offsets]]
pos = [0, 0, 1]
block = "minecraft:pointed_dripstone"
codes = { x = 2, z = 10 }
[[gradients]]
pos = [0, 0, 0]
block = "minecraft:bedrock"
"#,
        );
    }
}
