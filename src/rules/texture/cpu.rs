//! Specialized CPU scans for weighted texture masks.

use std::ops::Range;

use crate::backend::cpu::CpuScanner;
use crate::search::plan::{ScanPlan, WorkItem};
use crate::types::{Int3, Match};

use super::constraints::{CompiledRotation, TextureScan};
use super::{
    Bedrock, Sodium1, Sodium2, TextureAlgorithm, TextureSampler, Vanilla1, Vanilla2, Vanilla3,
};

// Dispatch outside the candidate loop so each sampler can be inlined.
macro_rules! sample_with {
    ($algorithm:expr, $run:ident) => {
        match $algorithm {
            TextureAlgorithm::Vanilla1 => $run!(Vanilla1),
            TextureAlgorithm::Vanilla2 => $run!(Vanilla2),
            TextureAlgorithm::Vanilla3 => $run!(Vanilla3),
            TextureAlgorithm::Sodium1 => $run!(Sodium1),
            TextureAlgorithm::Sodium2 => $run!(Sodium2),
            TextureAlgorithm::Bedrock => $run!(Bedrock),
        }
    };
}

impl TextureScan<'_> {
    pub(crate) fn scan_cpu(
        self,
        scanner: &CpuScanner,
        plan: &ScanPlan<'_>,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        macro_rules! scan {
            ($sampler:ty) => {
                scanner.scan_tiles(plan, sink, progress, &cancelled, |item, emit| {
                    let filter = &self.filters.directions[item.direction_index];
                    scan_item::<$sampler>(
                        item,
                        &filter.constraints,
                        filter.forced_errors,
                        self.max_errors,
                        &cancelled,
                        emit,
                    );
                })
            };
        }
        sample_with!(self.algorithm, scan);
    }

    pub(crate) fn scan_column(
        self,
        origin: Int3,
        heights: Range<i32>,
        (index, heading): (usize, i32),
        cancelled: &impl Fn() -> bool,
        emit: &mut dyn FnMut(Match),
    ) {
        let filter = &self.filters.directions[index];
        if filter.forced_errors > self.max_errors {
            return;
        }
        macro_rules! scan {
            ($sampler:ty) => {
                for y in heights {
                    if cancelled() {
                        break;
                    }
                    let mismatches = count_mismatches::<$sampler>(
                        origin.x,
                        y,
                        origin.z,
                        &filter.constraints,
                        filter.forced_errors,
                        self.max_errors,
                    );
                    if mismatches <= self.max_errors {
                        emit(Match {
                            x: origin.x,
                            y,
                            z: origin.z,
                            mismatches,
                            direction: heading,
                        });
                    }
                }
            };
        }
        sample_with!(self.algorithm, scan);
    }
}

#[inline(always)]
fn count_mismatches<A: TextureSampler>(
    x: i32,
    y: i32,
    z: i32,
    filter: &[CompiledRotation],
    forced_errors: i32,
    tolerance: i32,
) -> i32 {
    let mut mismatches = forced_errors;
    for sample in filter {
        // Minecraft performs these additions as wrapping Java int operations.
        let variant = A::sample(
            x.wrapping_add(sample.x),
            y.wrapping_add(sample.y),
            z.wrapping_add(sample.z),
            16,
        );
        if sample.accepted_indices & (1 << variant) == 0 {
            mismatches += 1;
            if mismatches > tolerance {
                break;
            }
        }
    }
    mismatches
}

fn scan_item<A: TextureSampler>(
    item: &WorkItem,
    filter: &[CompiledRotation],
    forced_errors: i32,
    max_errors: i32,
    cancelled: &impl Fn() -> bool,
    emit: &mut dyn FnMut(Match),
) {
    if forced_errors > max_errors {
        return;
    }
    for x in item.start.x..item.end.x {
        for z in item.start.z..item.end.z {
            if cancelled() {
                return;
            }
            for y in item.start.y..item.end.y {
                let mismatches = count_mismatches::<A>(x, y, z, filter, forced_errors, max_errors);
                if mismatches <= max_errors {
                    emit(Match {
                        x,
                        y,
                        z,
                        mismatches,
                        direction: item.direction,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::get_texture;
    use super::*;
    use crate::config::{IntRange, ScanOrder, TileSize, legacy::LegacyConfig};
    use crate::rules::texture::{faces::Face, legacy::RotationInfo};
    use crate::search::Search;

    #[test]
    fn matches_all_texture_algorithms() {
        let coordinate = (17, -4, -31);
        for algorithm in [
            TextureAlgorithm::Vanilla1,
            TextureAlgorithm::Vanilla2,
            TextureAlgorithm::Vanilla3,
            TextureAlgorithm::Sodium1,
            TextureAlgorithm::Sodium2,
            TextureAlgorithm::Bedrock,
        ] {
            let config = LegacyConfig {
                algorithm,
                scan_order: ScanOrder::Linear,
                directions: vec![0],
                x_range: IntRange {
                    start: coordinate.0,
                    end: coordinate.0 + 1,
                },
                y_range: IntRange {
                    start: coordinate.1,
                    end: coordinate.1 + 1,
                },
                z_range: IntRange {
                    start: coordinate.2,
                    end: coordinate.2 + 1,
                },
                cpu_tile_size: TileSize { x: 1, z: 1 },
                filter: vec![RotationInfo::new(
                    0,
                    0,
                    0,
                    get_texture(algorithm, coordinate.0, coordinate.1, coordinate.2, 4),
                    false,
                )],
                ..LegacyConfig::default()
            };
            let search = Search::from_legacy(config).unwrap();
            let mut found = Vec::new();
            search
                .scan_cpu(
                    &CpuScanner::new(2).unwrap(),
                    |batch| found.extend_from_slice(batch),
                    |_, _| {},
                    || false,
                )
                .unwrap();
            assert_eq!(
                found,
                vec![Match {
                    x: coordinate.0,
                    y: coordinate.1,
                    z: coordinate.2,
                    mismatches: 0,
                    direction: 0,
                }],
                "{algorithm}"
            );
        }
    }

    #[test]
    fn counts_conflicting_faces_once_per_block() {
        let expected = get_texture(TextureAlgorithm::Vanilla3, 1, 0, 0, 4);
        let config = LegacyConfig {
            algorithm: TextureAlgorithm::Vanilla3,
            scan_order: ScanOrder::Linear,
            directions: vec![0],
            x_range: IntRange { start: 0, end: 1 },
            y_range: IntRange { start: 0, end: 1 },
            z_range: IntRange { start: 0, end: 1 },
            error_tolerance: 1,
            cpu_tile_size: TileSize { x: 1, z: 1 },
            filter: vec![
                RotationInfo::netherrack(0, 0, 0, 0, Face::Up),
                RotationInfo::netherrack(0, 0, 0, 1, Face::Up),
                RotationInfo::new(1, 0, 0, expected, false),
            ],
            ..LegacyConfig::default()
        };
        let search = Search::from_legacy(config).unwrap();
        let mut found = Vec::new();
        search
            .scan_cpu(
                &CpuScanner::new(1).unwrap(),
                |batch| found.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].mismatches, 1);
    }

    #[test]
    fn skips_direction_ruled_out_by_combined_faces() {
        let expected = get_texture(TextureAlgorithm::Vanilla1, 0, 0, 0, 4);
        let config = LegacyConfig {
            algorithm: TextureAlgorithm::Vanilla1,
            scan_order: ScanOrder::Linear,
            directions: vec![0, 90],
            x_range: IntRange { start: 0, end: 1 },
            y_range: IntRange { start: 0, end: 1 },
            z_range: IntRange { start: 0, end: 1 },
            cpu_tile_size: TileSize { x: 1, z: 1 },
            filter: vec![
                RotationInfo::new(0, 0, 0, expected, false),
                RotationInfo::new(0, 0, 0, expected & 1, true),
            ],
            ..LegacyConfig::default()
        };
        let search = Search::from_legacy(config).unwrap();
        let mut found = Vec::new();
        search
            .scan_cpu(
                &CpuScanner::new(1).unwrap(),
                |batch| found.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].direction, 0);
    }
}
