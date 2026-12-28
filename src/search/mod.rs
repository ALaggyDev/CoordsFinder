//! Public entry point for planning and running a coordinate search.

use std::path::PathBuf;

use crate::backend::{cpu::CpuScanner, gpu::GpuScanner};
use crate::config::{Edition, SearchSettings};
use crate::rules::{gradient, offsets, texture};
use crate::types::Match;

use engine::CompiledSearch;
use plan::{ScanPlan, plan_search};

pub use engine::CpuPlan;
pub use gpu::GpuPlan;

mod checks;
mod compile;
mod engine;
pub mod gpu;
pub mod plan;
mod work;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputFormat {
    Legacy,
    Toml,
    Json,
}

/// Information a CLI or GUI can show without initializing a compute device.
#[derive(Debug)]
pub struct SearchInfo {
    pub source: PathBuf,
    pub format: InputFormat,
    pub edition: Edition,
    pub game_version: Option<String>,
    pub texture_rule: Option<String>,
    pub offset_rule: Option<String>,
    pub gradient_rule: Option<String>,
    pub face_observations: usize,
    pub offset_observations: usize,
    pub gradient_observations: usize,
    /// Offset-only results have unknown height and carry a placeholder `Match::y` of zero.
    pub resolves_height: bool,
}

/// A validated search with observations compiled for its requested headings.
pub struct Search {
    settings: SearchSettings,
    info: SearchInfo,
    compiled: CompiledSearch,
}

impl Search {
    /// Lists rule identifiers accepted by schema v2 and their purpose.
    pub fn supported_rules() -> impl Iterator<Item = (&'static str, &'static str)> {
        texture::Rule::IDS
            .into_iter()
            .map(|(id, _)| (id, "texture"))
            .chain([(offsets::ID, "offset"), (offsets::BEDROCK_ID, "offset")])
            .chain(gradient::RULE_IDS.into_iter().map(|id| (id, "gradient")))
    }

    pub fn info(&self) -> &SearchInfo {
        &self.info
    }

    pub fn settings(&self) -> &SearchSettings {
        &self.settings
    }

    pub fn warning(&self) -> Option<String> {
        self.compiled.warning()
    }

    /// Prepares the CPU traversal and exposes its progress totals.
    pub fn prepare_cpu(&self) -> Result<CpuPlan<'_>, String> {
        self.compiled.prepare_cpu(&self.settings)
    }

    /// Validates and prepares the GPU traversal without opening an adapter.
    pub fn prepare_gpu(&self) -> Result<GpuPlan<'_>, String> {
        self.compiled.prepare_gpu(&self.settings)
    }

    /// CPU bit lifting schedules X seed prefixes in place of spatial tiles.
    pub fn lift_work_items(&self) -> Option<usize> {
        self.compiled.lift_work_items()
    }

    /// Describes the configured CPU tiles. Use prepare_cpu for the selected traversal.
    pub fn cpu_plan(&self) -> Result<ScanPlan<'_>, String> {
        plan_search(&self.settings, self.settings.cpu_tile_size)
    }

    pub fn gpu_plan(&self) -> Result<ScanPlan<'_>, String> {
        Ok(self.prepare_gpu()?.into_tiles())
    }

    pub fn create_gpu(&self) -> Result<GpuScanner, String> {
        self.prepare_gpu()?.open()
    }

    /// Streams batches of matches and progress to the caller. Callbacks may
    /// run on worker threads, with each callback serialized independently.
    pub fn scan_cpu(
        &self,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) -> Result<(), String> {
        self.prepare_cpu()?.scan(scanner, sink, progress, cancelled);
        Ok(())
    }

    pub fn scan_gpu(
        &self,
        scanner: &GpuScanner,
        sink: impl FnMut(&[Match]),
        progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        self.prepare_gpu()?.scan(scanner, sink, progress, cancelled)
    }
}
