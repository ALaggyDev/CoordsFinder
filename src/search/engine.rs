//! Search coordinator owning compiled checks, work scheduling, and backends.

use crate::backend::cpu::CpuScanner;
use crate::config::SearchSettings;
use crate::rules::offsets::lifting::LiftingPlan;
use crate::search::checks::CheckSet;
use crate::search::gpu::GpuPlan;
use crate::search::plan::{PlanSummary, plan_search};
use crate::search::work::WorkSource;
use crate::types::Match;

pub(super) struct CompiledSearch {
    pub(super) checks: CheckSet,
    pub(super) lifting: Option<LiftingPlan>,
    pub(super) warning: Option<String>,
}

impl CompiledSearch {
    pub(super) fn warning(&self) -> Option<String> {
        self.warning.clone()
    }

    pub(super) fn lift_work_items(&self) -> Option<usize> {
        self.lifting.as_ref().map(LiftingPlan::work_items)
    }

    pub(super) fn prepare_cpu<'a>(
        &'a self,
        settings: &'a SearchSettings,
    ) -> Result<CpuPlan<'a>, String> {
        let source = if let Some(lifting) = &self.lifting {
            WorkSource::Lift(lifting)
        } else {
            WorkSource::Tiles(plan_search(settings, settings.cpu_tile_size)?)
        };
        Ok(CpuPlan {
            checks: &self.checks,
            source,
        })
    }

    pub(super) fn prepare_gpu<'a>(
        &'a self,
        settings: &'a SearchSettings,
    ) -> Result<GpuPlan<'a>, String> {
        GpuPlan::new(settings, &self.checks)
    }
}

/// A CPU search with its work source and shared checks ready to use.
pub struct CpuPlan<'a> {
    checks: &'a CheckSet,
    source: WorkSource<'a>,
}

impl CpuPlan<'_> {
    pub fn summary(&self) -> PlanSummary {
        self.source.summary()
    }

    /// Streams matches and progress. Worker threads serialize each callback independently.
    pub fn scan(
        &self,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        self.source
            .scan_cpu(scanner, sink, progress, &cancelled, |item, emit| {
                self.checks.scan_item(item, &cancelled, emit)
            });
    }
}
