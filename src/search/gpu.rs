//! Generic wgpu search backend driven by lowered compiled checks.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::backend::gpu::GpuDevice;
use crate::config::{IntRange, SearchSettings};
use crate::rules::{gradient, texture};
use crate::search::checks::{Check, CheckSet};
use crate::search::plan::{PlanSummary, ScanPlan, WorkItem, candidate_count, plan_search};
use crate::types::Match;

const RESULT_CAPACITY: u32 = 262_144;
const WORKGROUP_XZ: u32 = 16;
const CANDIDATES_PER_THREAD_Y: u32 = 32;

const KIND_TEXTURE: u32 = 0;
const KIND_OFFSET: u32 = 1;
const KIND_GRADIENT: u32 = 2;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuCheck {
    kind: u32,
    values: [i32; 16],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuBlock {
    x: i32,
    y: i32,
    z: i32,
    start: u32,
    len: u32,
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

struct DirectionProgram {
    blocks: Vec<GpuBlock>,
    checks: Vec<GpuCheck>,
}

struct GpuProgram {
    directions: Vec<DirectionProgram>,
    max_blocks: usize,
    max_checks: usize,
    max_errors: i32,
}

impl GpuProgram {
    fn new(compiled: &CheckSet) -> Result<Self, String> {
        let mut directions = Vec::with_capacity(compiled.headings().len());
        let mut max_blocks = 1;
        let mut max_checks = 1;
        for heading in compiled.headings() {
            let mut blocks = Vec::new();
            let mut checks = Vec::new();
            for block in &heading.blocks {
                let start = checks.len();
                for check in &block.checks {
                    checks.push(lower_check(*check, compiled.gradient())?);
                }
                blocks.push(GpuBlock {
                    x: block.position.x,
                    y: block.position.y,
                    z: block.position.z,
                    start: start as u32,
                    len: block.checks.len() as u32,
                });
            }
            max_blocks = max_blocks.max(blocks.len().max(1));
            max_checks = max_checks.max(checks.len().max(1));
            directions.push(DirectionProgram { blocks, checks });
        }
        Ok(Self {
            directions,
            max_blocks,
            max_checks,
            max_errors: compiled.max_errors(),
        })
    }
}

fn lower_check(check: Check, gradient: Option<&gradient::Evaluator>) -> Result<GpuCheck, String> {
    let mut values = [0_i32; 16];
    let kind = match check {
        Check::Texture(texture::Check::Weighted {
            algorithm,
            accepted,
        }) => {
            values[0] = algorithm as i32;
            values[1] = i32::from(accepted);
            KIND_TEXTURE
        }
        Check::Texture(texture::Check::Optifine(_)) => {
            return Err("OptiFine Natural Textures require the CPU backend".to_owned());
        }
        Check::Offset(check) => {
            values[0] = i32::from(check.0[0]);
            values[1] = i32::from(check.0[1]);
            values[2] = i32::from(check.0[2]);
            KIND_OFFSET
        }
        Check::Gradient(check) => {
            let evaluator = gradient.expect("gradient observations have a compiled evaluator");
            let layer = evaluator.layer();
            let transition = evaluator.transition();
            values[0] = i32::from(check.filled);
            values[1] = layer.start;
            values[2] = layer.end;
            values[3] = transition.start;
            values[4] = transition.end;
            for (index, cutoff) in evaluator.cutoffs().iter().enumerate().take(7) {
                values[5 + index] = *cutoff as i32;
            }
            let [low, high] = evaluator.rng_state();
            values[12] = (low as u32) as i32;
            values[13] = (low >> 32) as u32 as i32;
            values[14] = (high as u32) as i32;
            values[15] = (high >> 32) as u32 as i32;
            KIND_GRADIENT
        }
    };
    Ok(GpuCheck { kind, values })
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
            self.program.max_blocks,
            self.program.max_checks,
            self.program.max_errors,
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
    blocks: wgpu::Buffer,
    checks: wgpu::Buffer,
    results: wgpu::Buffer,
    counters: wgpu::Buffer,
}

impl SearchKernel {
    fn new(
        device: &wgpu::Device,
        y_range: IntRange,
        max_blocks: usize,
        max_checks: usize,
        max_errors: i32,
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
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CoordsFinder search pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let y_span = i64::from(y_range.end) - i64::from(y_range.start);
        let constants = [
            ("ERROR_TOLERANCE", max_errors as f64),
            ("Y_START", y_range.start as f64),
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
            size: 6 * 4,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blocks = storage_buffer(
            device,
            "search blocks",
            (max_blocks.max(1) * size_of::<GpuBlock>()) as u64,
            false,
        );
        let checks = storage_buffer(
            device,
            "search checks",
            (max_checks.max(1) * size_of::<GpuCheck>()) as u64,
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
                binding(1, &blocks),
                binding(2, &checks),
                binding(3, &results),
                binding(4, &counters),
            ],
        });
        Self {
            pipeline,
            bind_group,
            params,
            blocks,
            checks,
            results,
            counters,
        }
    }
}

/// A GPU scanner with one shared pipeline specialized for one search height range.
pub struct GpuScanner {
    gpu: GpuDevice,
    kernel: SearchKernel,
    y_range: IntRange,
}

impl GpuScanner {
    fn new(
        y_range: IntRange,
        max_blocks: usize,
        max_checks: usize,
        max_errors: i32,
    ) -> Result<Self, String> {
        let gpu = GpuDevice::open(wgpu::Features::SHADER_INT64)?;
        let kernel = SearchKernel::new(&gpu.device, y_range, max_blocks, max_checks, max_errors);
        Ok(Self {
            gpu,
            kernel,
            y_range,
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
        if self.y_range != plan.y_range() {
            return Err("GPU scanner was used with a different shader configuration".to_owned());
        }
        let mut candidates = 0_u64;
        let mut pending = Vec::new();
        'tiles: for (index, item) in plan.iter().enumerate() {
            if cancelled() {
                break;
            }
            let direction = &program.directions[item.direction_index];
            self.gpu.queue.write_buffer(
                &self.kernel.blocks,
                0,
                bytemuck::cast_slice(&direction.blocks),
            );
            self.gpu.queue.write_buffer(
                &self.kernel.checks,
                0,
                bytemuck::cast_slice(&direction.checks),
            );
            pending.push(item);
            while let Some(part) = pending.pop() {
                if cancelled() {
                    break 'tiles;
                }
                match self.dispatch(&part, direction.blocks.len() as u32)? {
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

    fn dispatch(&self, item: &WorkItem, block_count: u32) -> Result<Option<Vec<Match>>, String> {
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
            block_count,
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
