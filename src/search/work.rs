//! Candidate work sources shared by CPU execution and rule evaluators.

use crate::backend::cpu::CpuScanner;
use crate::rules::offsets::lifting::LiftingPlan;
use crate::search::plan::{PlanSummary, ScanPlan, WorkItem};
use crate::types::Match;

/// Generates candidates from either spatial tiles or lifted X/Z columns.
pub(crate) enum WorkSource<'a> {
    Tiles(ScanPlan<'a>),
    Lift(&'a LiftingPlan),
}

impl WorkSource<'_> {
    pub(crate) fn summary(&self) -> PlanSummary {
        match self {
            Self::Tiles(plan) => plan.summary(),
            Self::Lift(lifting) => PlanSummary::OffsetPrefixes {
                items: lifting.work_items(),
            },
        }
    }

    pub(crate) fn scan_cpu(
        &self,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: &(impl Fn() -> bool + Sync),
        visit: impl Fn(&WorkItem, &mut dyn FnMut(Match)) + Sync,
    ) {
        match self {
            Self::Tiles(plan) => scanner.scan_tiles(plan, sink, progress, cancelled, visit),
            Self::Lift(lifting) => lifting.scan(scanner, sink, progress, cancelled, visit),
        }
    }
}
