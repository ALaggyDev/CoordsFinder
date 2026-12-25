//! Compiles and searches one terrain boundary.

use std::collections::BTreeMap;
use std::ops::Range;

use serde::Deserialize;

use crate::backend::cpu::CpuScanner;
use crate::config::{Edition, SearchSettings};
use crate::search::plan::ScanPlan;
use crate::types::{Int3, Match};

mod overworld;

const BEDROCK_FLOOR: &str = "java/bedrock-floor-v3";
const DEEPSLATE_TRANSITION: &str = "java/deepslate-transition-v3";

pub(crate) const RULE_IDS: [&str; 2] = [BEDROCK_FLOOR, DEEPSLATE_TRANSITION];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Observation {
    pub pos: [i32; 3],
    pub block: String,
}

/// A compiled observation at its absolute world Y, carried by the check position.
#[derive(Clone, Copy)]
pub(crate) struct Check {
    cutoff: u32,
    filled: bool,
}

pub(crate) struct Search {
    rng_state: [u64; 2],
    pub(crate) checks: Vec<Vec<(Int3, Check)>>,
    max_errors: i32,
}

pub(crate) fn compile(
    observations: &[Observation],
    edition: Edition,
    rule: Option<&str>,
    seed: Option<i64>,
    settings: &SearchSettings,
) -> Result<Option<Search>, String> {
    if let Some(id) = rule.filter(|id| edition != Edition::Java || !RULE_IDS.contains(id)) {
        return Err(format!(
            "gradient rule '{id}' is unavailable for {edition} Edition"
        ));
    }
    if observations.is_empty() {
        return Ok(None);
    }
    let boundary = rule.ok_or("game.gradient_rule is required for gradient observations")?;
    let seed = seed.ok_or("game.world_seed is required for Java Overworld gradients")?;

    // Each boundary supplies its two materials, RNG salt, solid layer, and
    // randomized transition height range.
    let (filled_block, gap_block, salt, layer, transition) = match boundary {
        BEDROCK_FLOOR => (
            "minecraft:bedrock",
            "minecraft:deepslate",
            overworld::BEDROCK_SALT,
            -64..1,
            -64..-59,
        ),
        DEEPSLATE_TRANSITION => (
            "minecraft:deepslate",
            "minecraft:stone",
            overworld::DEEPSLATE_SALT,
            -59..320,
            0..8,
        ),
        _ => unreachable!("validated gradient rule"),
    };
    let mut checks = BTreeMap::new();
    for (index, observation) in observations.iter().enumerate() {
        let filled = match observation.block.as_str() {
            block if block == filled_block => true,
            block if block == gap_block => false,
            block => {
                return Err(format!(
                    "gradients[{index}]: '{block}' is outside the material set for '{boundary}'"
                ));
            }
        };
        let pos = Int3::from(observation.pos);
        // Observations outside the boundary's solid layers can never match.
        let (cutoff, filled) = if layer.contains(&pos.y) {
            (cutoff(&transition, pos.y), filled)
        } else {
            (0, true)
        };
        // Schema validation gives repeated observations at one block the same material.
        checks.insert(pos, Check { cutoff, filled });
    }
    let checks = settings
        .headings
        .iter()
        .map(|&heading| {
            checks
                .iter()
                .map(|(&pos, &check)| (pos.rotate_y(heading), check))
                .collect()
        })
        .collect();
    Ok(Some(Search {
        rng_state: overworld::state(seed, salt),
        checks,
        max_errors: settings.max_errors,
    }))
}

/// Returns the filled-material roll threshold at an absolute world Y.
fn cutoff(transition: &Range<i32>, y: i32) -> u32 {
    if y <= transition.start {
        return 1 << 24;
    }
    if y >= transition.end {
        return 0;
    }
    let probability =
        1.0 - f64::from(y - transition.start) / f64::from(transition.end - transition.start);
    // Integer rolls below the Java double are exactly those below its ceiling.
    (probability * f64::from(1 << 24)).ceil() as u32
}

impl Search {
    pub(crate) fn matches(&self, absolute_position: Int3, check: &Check) -> bool {
        (overworld::roll(self.rng_state, absolute_position) < check.cutoff) == check.filled
    }

    pub(crate) fn scan_cpu(
        &self,
        tiles: &ScanPlan<'_>,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        scanner.scan_tiles(tiles, sink, progress, &cancelled, |tile, emit| {
            let checks = &self.checks[tile.direction_index];
            for x in tile.start.x..tile.end.x {
                for z in tile.start.z..tile.end.z {
                    if cancelled() {
                        return;
                    }
                    let origin = Int3 { x, y: 0, z };
                    let mut mismatches = 0;
                    for &(offset, check) in checks {
                        if !self.matches(origin.wrapping_add(offset), &check) {
                            mismatches += 1;
                            if mismatches > self.max_errors {
                                break;
                            }
                        }
                    }
                    if mismatches > self.max_errors {
                        continue;
                    }
                    // Absolute Y makes every candidate height equivalent.
                    for y in tile.start.y..tile.end.y {
                        emit(Match {
                            x,
                            y,
                            z,
                            mismatches,
                            direction: tile.direction,
                        });
                    }
                }
            }
        });
    }
}
