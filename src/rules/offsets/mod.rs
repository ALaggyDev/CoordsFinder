//! Compiles and searches block displacement observations.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use serde::Deserialize;

use crate::backend::cpu::CpuScanner;
use crate::config::{Edition, SearchSettings};
use crate::search::plan::ScanPlan;
use crate::types::{Int3, Match};

use super::validate_java_rule;

pub(crate) mod legacy;
pub(crate) mod lifting;

pub(crate) const ID: &str = "java/block-offset-v1";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Observation {
    pub pos: [i32; 3],
    pub block: String,
    pub codes: Codes,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Codes {
    pub x: Option<u8>,
    pub y: Option<u8>,
    pub z: Option<u8>,
}

/// Visible block displacement, expressed as seed nibbles (0..=15).
/// `None` leaves an axis unknown; Y is always sampled at world Y=0.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OffsetInfo {
    pub position: Int3,
    pub nibbles: [Option<u8>; 3],
    pub dripstone: bool,
}

pub(crate) struct Search {
    pub(crate) checks: Vec<Vec<(Int3, OffsetCheck)>>,
    pub(crate) lifting: Option<lifting::LiftingPlan>,
    max_errors: i32,
}

pub(crate) fn compile(
    observations: &[Observation],
    edition: Edition,
    rule: Option<&str>,
    settings: &SearchSettings,
) -> Result<Search, String> {
    validate_java_rule(rule, ID, "offset", !observations.is_empty(), edition)?;
    let mut checks = BTreeMap::<Int3, OffsetCheck>::new();
    for (index, observation) in observations.iter().enumerate() {
        let offset = OffsetInfo {
            position: observation.pos.into(),
            nibbles: [
                observation.codes.x,
                observation.codes.y,
                observation.codes.z,
            ],
            dripstone: matches!(
                observation.block.as_str(),
                "minecraft:pointed_dripstone" | "minecraft:sulfur_spikes"
            ),
        };
        let check =
            OffsetCheck::new(&offset).map_err(|error| format!("offsets[{index}]: {error}"))?;
        checks
            .entry(offset.position)
            .and_modify(|current| current.intersect(check))
            .or_insert(check);
    }
    let lifting = if settings.max_errors == 0 && !checks.is_empty() {
        lifting::LiftingPlan::from_checks(
            settings,
            checks.iter().map(|(&pos, &check)| (pos, check)),
        )
        .ok()
    } else {
        None
    };
    let checks = settings
        .headings
        .iter()
        .map(|&heading| {
            checks
                .iter()
                .map(|(&pos, &check)| (pos.rotate_y(heading), check.rotate(heading)))
                .collect()
        })
        .collect();
    Ok(Search {
        checks,
        lifting,
        max_errors: settings.max_errors,
    })
}

impl Search {
    pub(crate) fn legacy(
        settings: &SearchSettings,
        offsets: &[OffsetInfo],
    ) -> Result<Self, String> {
        Ok(Self {
            lifting: Some(lifting::LiftingPlan::new(settings, offsets)?),
            checks: Vec::new(),
            max_errors: 0,
        })
    }

    pub(crate) fn scan_cpu(
        &self,
        tiles: Option<&ScanPlan<'_>>,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        if let Some(lifting) = &self.lifting {
            lifting.scan(scanner, sink, progress, &cancelled, |column, emit| {
                let Int3 { x, y, z } = column.start;
                emit(Match {
                    x,
                    y,
                    z,
                    mismatches: 0,
                    direction: column.direction,
                });
            });
            return;
        }
        let tiles = tiles.expect("tiled offset search has a tile plan");
        scanner.scan_tiles(tiles, sink, progress, &cancelled, |tile, emit| {
            let checks = &self.checks[tile.direction_index];
            for x in tile.start.x..tile.end.x {
                'column: for z in tile.start.z..tile.end.z {
                    if cancelled() {
                        return;
                    }
                    let mut mismatches = 0;
                    for (offset, check) in checks {
                        if !check.matches_column(x.wrapping_add(offset.x), z.wrapping_add(offset.z))
                        {
                            mismatches += 1;
                            if mismatches > self.max_errors {
                                continue 'column;
                            }
                        }
                    }
                    emit(Match {
                        x,
                        y: tile.start.y,
                        z,
                        mismatches,
                        direction: tile.direction,
                    });
                }
            }
        });
    }
}

pub(crate) struct ColumnOffset {
    pub(crate) x: i32,
    pub(crate) z: i32,
    pub(crate) check: OffsetCheck,
}

pub(crate) fn validate_world_bounds(ranges: [Range<i32>; 2]) -> Result<(), String> {
    for range in ranges {
        if range.start < -30_000_000 || range.end > 30_000_001 || range.is_empty() {
            return Err("block offset X/Z ranges must lie within [-30000000, 30000000]".to_owned());
        }
    }
    Ok(())
}

/// Merges exact observations of the same X/Z, even at different heights.
pub(crate) fn merge_columns(observations: &[OffsetInfo]) -> Result<Vec<ColumnOffset>, String> {
    let checks = observations
        .iter()
        .map(|observation| Ok((observation.position, OffsetCheck::new(observation)?)))
        .collect::<Result<Vec<_>, String>>()?;
    merge_column_checks(checks)
}

fn merge_column_checks(
    checks: impl IntoIterator<Item = (Int3, OffsetCheck)>,
) -> Result<Vec<ColumnOffset>, String> {
    let mut groups = HashMap::<_, OffsetCheck>::new();
    for (Int3 { x, z, .. }, check) in checks {
        let merged = groups
            .entry((x, z))
            .and_modify(|current| current.intersect(check))
            .or_insert(check);
        if merged.0.contains(&0) {
            return Err(format!("contradictory block offsets at ({x}, {z})"));
        }
    }
    Ok(groups
        .into_iter()
        .map(|((x, z), check)| ColumnOffset { x, z, check })
        .collect())
}

fn nibble_mask(nibble: Option<u8>, clipped: bool) -> u16 {
    match nibble {
        None => u16::MAX,
        Some(0..=3) if clipped => 0x000f,
        Some(12..=15) if clipped => 0xf000,
        Some(n) => 1 << n,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OffsetCheck(pub(crate) [u16; 3]);

impl OffsetCheck {
    pub(crate) fn new(observation: &OffsetInfo) -> Result<Self, String> {
        if observation.nibbles.iter().flatten().any(|&n| n > 15)
            || observation.nibbles.iter().all(Option::is_none)
            || (observation.dripstone && observation.nibbles[1].is_some())
        {
            return Err(
                "expected at least one offset code in 0..=15; clipped blocks have no Y offset"
                    .to_owned(),
            );
        }
        Ok(Self(std::array::from_fn(|axis| {
            nibble_mask(
                observation.nibbles[axis],
                observation.dripstone && axis != 1,
            )
        })))
    }

    pub(crate) fn rotate(self, direction: i32) -> Self {
        let [x, y, z] = self.0;
        Self(match direction {
            90 => [z.reverse_bits(), y, x],
            180 => [x.reverse_bits(), y, z.reverse_bits()],
            270 => [z, y, x.reverse_bits()],
            _ => [x, y, z],
        })
    }

    fn intersect(&mut self, other: Self) {
        for (mask, accepted) in self.0.iter_mut().zip(other.0) {
            *mask &= accepted;
        }
    }

    pub(crate) fn matches(self, pos: Int3) -> bool {
        self.matches_column(pos.x, pos.z)
    }

    fn matches_column(self, x: i32, z: i32) -> bool {
        let seed = coordinate_seed(x as u32, z as u32);
        let [x, y, z] = self.0;
        ((x >> ((seed >> 16) & 15)) & (y >> ((seed >> 20) & 15)) & (z >> ((seed >> 24) & 15))) & 1
            != 0
    }
}

#[inline(always)]
pub(crate) fn coordinate_seed(x: u32, z: u32) -> u32 {
    let seed = x.wrapping_mul(3_129_871) ^ z.wrapping_mul(116_129_781);
    seed.wrapping_mul(seed)
        .wrapping_mul(42_317_861)
        .wrapping_add(seed.wrapping_mul(11))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dripstone_masks_match_visible_java_float_clipping() {
        let displacement =
            |n: u8| ((f64::from(f32::from(n) / 15.0) - 0.5) * 0.5).clamp(-0.125, 0.125);
        for selected in 0..16 {
            let expected = (0..16)
                .filter(|&n| displacement(n) == displacement(selected))
                .fold(0, |mask, n| mask | (1 << n));
            assert_eq!(nibble_mask(Some(selected), true), expected);
        }
        // Mirroring must preserve the full clipped equivalence class.
        assert_eq!(
            nibble_mask(Some(3), true).reverse_bits(),
            nibble_mask(Some(12), true)
        );
    }
}
