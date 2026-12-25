//! Dispatches a compiled search to its rule's scanner.

use crate::backend::cpu::CpuScanner;
use crate::config::SearchSettings;
use crate::rules::{gradient, offsets, texture};
use crate::types::Match;

use super::combined::Combined;
use super::plan::{PlanSummary, ScanPlan, plan_search};

pub(super) enum Execution {
    Texture(texture::Search),
    Offset(offsets::Search),
    Gradient(gradient::Search),
    Mixed(Combined),
}

impl Execution {
    pub(super) fn warning(&self) -> Option<String> {
        match self {
            Self::Texture(rule) => rule.warning(),
            _ => None,
        }
    }

    pub(super) fn lift_work_items(&self) -> Option<usize> {
        let lifting = match self {
            Self::Texture(rule) => return rule.lift_work_items(),
            Self::Offset(rule) => rule.lifting.as_ref(),
            Self::Mixed(rule) => rule.lifting.as_ref(),
            Self::Gradient(_) => None,
        };
        lifting.map(|lifting| lifting.work_items())
    }

    pub(super) fn prepare_cpu<'a>(
        &'a self,
        settings: &'a SearchSettings,
    ) -> Result<CpuPlan<'a>, String> {
        let (tiles, summary) = if let Some(items) = self.lift_work_items() {
            (None, PlanSummary::OffsetPrefixes { items })
        } else {
            let tiles = plan_search(settings, settings.cpu_tile_size)?;
            let summary = tiles.summary();
            (Some(tiles), summary)
        };
        Ok(CpuPlan {
            rule: self,
            tiles,
            summary,
        })
    }

    pub(super) fn prepare_gpu<'a>(
        &'a self,
        settings: &'a SearchSettings,
    ) -> Result<texture::gpu::GpuPlan<'a>, String> {
        match self {
            Self::Texture(rule) => rule.prepare_gpu(settings),
            _ => Err("OptiFine, block offsets, and gradients require the CPU backend".to_owned()),
        }
    }
}

/// A CPU search with its traversal and work totals ready to use.
pub struct CpuPlan<'a> {
    rule: &'a Execution,
    tiles: Option<ScanPlan<'a>>,
    summary: PlanSummary,
}

impl CpuPlan<'_> {
    pub fn summary(&self) -> PlanSummary {
        self.summary
    }

    /// Streams matches and progress. Worker threads serialize each callback independently.
    pub fn scan(
        &self,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        let tiles = self.tiles.as_ref();
        match self.rule {
            Execution::Texture(rule) => rule.scan_cpu(tiles, scanner, sink, progress, cancelled),
            Execution::Offset(rule) => rule.scan_cpu(tiles, scanner, sink, progress, cancelled),
            Execution::Gradient(rule) => rule.scan_cpu(
                tiles.expect("gradient search has a tile plan"),
                scanner,
                sink,
                progress,
                cancelled,
            ),
            Execution::Mixed(rule) => rule.scan_cpu(tiles, scanner, sink, progress, cancelled),
        }
    }
}
