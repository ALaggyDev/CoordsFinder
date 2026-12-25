//! Public entry point for planning and running a coordinate search.

use std::{path::PathBuf, sync::Mutex};

use crate::backend::{cpu::CpuScanner, gpu::GpuScanner, lifting};
use crate::config::{Edition, SearchSettings, legacy::LegacyConfig};
use crate::rules::texture::{
    constraints::{PreparedFilters, TextureScan},
    faces,
};
use crate::rules::{gradient, offsets};
use crate::types::{Int3, Match, TextureAlgorithm};

use observations::Combined;
use plan::{ScanPlan, plan_search};

mod compile;
mod observations;
pub mod plan;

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

enum Execution {
    Textures {
        algorithm: TextureAlgorithm,
        filters: PreparedFilters,
    },
    LegacyOffsets {
        config: LegacyConfig,
        filters: PreparedFilters,
    },
    Combined {
        rules: Combined,
        lifted_offsets: Option<Vec<Vec<lifting::Constraint>>>,
    },
}

/// A validated search with observations compiled for its requested headings.
pub struct Search {
    settings: SearchSettings,
    info: SearchInfo,
    execution: Execution,
}

impl Search {
    /// Lists rule identifiers accepted by schema v2 and their purpose.
    pub fn supported_rules() -> impl Iterator<Item = (&'static str, &'static str)> {
        faces::Rule::IDS
            .into_iter()
            .map(|(id, _)| (id, "texture"))
            .chain([(offsets::ID, "offset"), (gradient::ID, "gradient")])
    }

    pub fn info(&self) -> &SearchInfo {
        &self.info
    }

    pub fn settings(&self) -> &SearchSettings {
        &self.settings
    }

    pub fn warning(&self) -> Option<String> {
        match &self.execution {
            Execution::Textures { filters, .. } | Execution::LegacyOffsets { filters, .. } => {
                filters.warning()
            }
            Execution::Combined { .. } => None,
        }
    }

    /// CPU bit lifting schedules X seed prefixes in place of spatial tiles.
    pub fn lift_work_items(&self) -> Option<usize> {
        match &self.execution {
            Execution::LegacyOffsets { .. }
            | Execution::Combined {
                lifted_offsets: Some(_),
                ..
            } => Some(lifting::Columns::new(&self.settings).work_items()),
            _ => None,
        }
    }

    pub fn cpu_plan(&self) -> Result<ScanPlan<'_>, String> {
        plan_search(&self.settings, self.settings.cpu_tile_size)
    }

    pub fn gpu_plan(&self) -> Result<ScanPlan<'_>, String> {
        let textures = self.texture_scan()?;
        GpuScanner::validate_textures(textures)?;
        plan_search(&self.settings, self.settings.gpu_tile_size)
    }

    fn texture_scan(&self) -> Result<TextureScan<'_>, String> {
        match &self.execution {
            Execution::Textures { algorithm, filters } => Ok(TextureScan {
                algorithm: *algorithm,
                max_errors: self.settings.max_errors,
                filters,
            }),
            _ => Err("OptiFine, block offsets, and gradients require the CPU backend".to_owned()),
        }
    }

    pub fn create_gpu(&self) -> Result<GpuScanner, String> {
        self.gpu_plan()?;
        GpuScanner::new_textures(self.texture_scan()?, self.settings.y_range)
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
        let settings = &self.settings;
        match &self.execution {
            Execution::LegacyOffsets { config, filters } => {
                return lifting::scan_legacy(
                    scanner.threads(),
                    config,
                    filters,
                    sink,
                    progress,
                    cancelled,
                );
            }
            Execution::Textures { .. } => scanner.scan_textures(
                &self.cpu_plan()?,
                self.texture_scan()?,
                sink,
                progress,
                cancelled,
            ),
            Execution::Combined {
                rules,
                lifted_offsets: Some(offsets),
            } => {
                let sink = Mutex::new(sink);
                lifting::scan_columns(
                    scanner.threads(),
                    lifting::Columns::new(settings),
                    offsets,
                    &cancelled,
                    progress,
                    |x, z, index| {
                        rules.scan_column(
                            Int3 { x, y: 0, z },
                            settings.y_range.start..settings.y_range.end,
                            (index, settings.headings[index]),
                            settings.max_errors,
                            &cancelled,
                            &mut |found| sink.lock().unwrap()(&[found]),
                        );
                    },
                );
            }
            Execution::Combined {
                rules,
                lifted_offsets: None,
            } => {
                scanner.scan_tiles(
                    &self.cpu_plan()?,
                    sink,
                    progress,
                    &cancelled,
                    |item, emit| {
                        for x in item.start.x..item.end.x {
                            for z in item.start.z..item.end.z {
                                if cancelled() {
                                    return;
                                }
                                rules.scan_column(
                                    Int3 { x, y: 0, z },
                                    item.start.y..item.end.y,
                                    (item.direction_index, item.direction),
                                    settings.max_errors,
                                    &cancelled,
                                    emit,
                                );
                            }
                        }
                    },
                );
            }
        }
        Ok(())
    }

    pub fn scan_gpu(
        &self,
        scanner: &GpuScanner,
        sink: impl FnMut(&[Match]),
        progress: impl FnMut(u64, usize),
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        scanner.scan_textures(
            &self.gpu_plan()?,
            self.texture_scan()?,
            sink,
            progress,
            cancelled,
        )
    }
}
