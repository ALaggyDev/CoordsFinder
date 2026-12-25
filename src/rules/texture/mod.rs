//! Compiles texture observations and routes them to their rule's scanner.

use crate::backend::cpu::CpuScanner;
use crate::config::{Edition, SearchSettings};
use crate::search::plan::ScanPlan;
use crate::types::{Int3, Match};

pub(crate) mod faces;
mod optifine;
mod weighted;

pub(crate) use faces::Rule;
pub(crate) use weighted::{TextureAlgorithm, get_texture, gpu, legacy};

pub(crate) enum Compiled {
    Weighted(weighted::Compiled),
    Optifine(Vec<Vec<(Int3, optifine::Check)>>),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Check {
    Weighted {
        algorithm: TextureAlgorithm,
        accepted: u16,
    },
    Optifine(optifine::Check),
}

impl Check {
    pub(crate) fn matches(self, pos: Int3) -> bool {
        match self {
            Self::Weighted {
                algorithm,
                accepted,
            } => accepted & (1 << get_texture(algorithm, pos.x, pos.y, pos.z, 16)) != 0,
            Self::Optifine(check) => check.matches(pos),
        }
    }
}

pub(crate) fn compile(
    observations: &[faces::FaceObservation],
    edition: Edition,
    selected: Option<&str>,
    headings: &[i32],
) -> Result<Option<Compiled>, String> {
    let rule = Rule::parse(selected, edition, !observations.is_empty())?;
    if observations.is_empty() {
        return Ok(None);
    }
    match rule.expect("face observations require a validated rule") {
        Rule::Model(algorithm) => {
            weighted::compile(observations, headings, algorithm).map(Compiled::Weighted)
        }
        Rule::Optifine => optifine::compile(observations, headings).map(Compiled::Optifine),
    }
    .map(Some)
}

impl Compiled {
    pub(crate) fn into_checks(self) -> Vec<Vec<(Int3, Check)>> {
        match self {
            Self::Weighted(compiled) => compiled.into_checks(),
            Self::Optifine(headings) => headings
                .into_iter()
                .map(|checks| {
                    checks
                        .into_iter()
                        .map(|(pos, check)| (pos, Check::Optifine(check)))
                        .collect()
                })
                .collect(),
        }
    }

    pub(crate) fn into_search(self, settings: &SearchSettings) -> Search {
        match self {
            Self::Weighted(compiled) => Search::Weighted(compiled.into_search(settings)),
            Self::Optifine(checks) => {
                Search::Optifine(optifine::Search::new(checks, settings.max_errors))
            }
        }
    }
}

pub(crate) enum Search {
    Weighted(weighted::Search),
    Optifine(optifine::Search),
}

impl Search {
    pub(crate) fn legacy(
        settings: &SearchSettings,
        config: &crate::config::legacy::LegacyConfig,
    ) -> Result<Self, String> {
        weighted::Search::legacy(settings, config).map(Self::Weighted)
    }

    pub(crate) fn warning(&self) -> Option<String> {
        match self {
            Self::Weighted(rule) => rule.filters.warning(),
            Self::Optifine(_) => None,
        }
    }

    pub(crate) fn lift_work_items(&self) -> Option<usize> {
        match self {
            Self::Weighted(rule) => rule.lifting.as_ref().map(|lifting| lifting.work_items()),
            Self::Optifine(_) => None,
        }
    }

    pub(crate) fn prepare_gpu<'a>(
        &'a self,
        settings: &'a SearchSettings,
    ) -> Result<gpu::GpuPlan<'a>, String> {
        match self {
            Self::Weighted(rule) if rule.lifting.is_none() => gpu::GpuPlan::new(settings, rule),
            _ => Err("OptiFine, block offsets, and gradients require the CPU backend".to_owned()),
        }
    }

    pub(crate) fn scan_cpu(
        &self,
        tiles: Option<&ScanPlan<'_>>,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        match self {
            Self::Weighted(rule) => rule.scan_cpu(tiles, scanner, sink, progress, cancelled),
            Self::Optifine(rule) => rule.scan_cpu(
                tiles.expect("OptiFine search has a tile plan"),
                scanner,
                sink,
                progress,
                cancelled,
            ),
        }
    }
}
