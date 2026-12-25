//! Multithreaded CPU search backend.
//!
//! The scan is generic over [`TextureSampler`]. The scanner selects one
//! monomorphized implementation before worker
//! threads start, keeping algorithm branches out of the inner filter loop.

use std::cmp;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::rules::texture::constraints::TextureScan;
use crate::rules::texture::{
    Bedrock, Sodium1, Sodium2, TextureSampler, Vanilla1, Vanilla2, Vanilla3,
};
use crate::search::plan::{ScanPlan, WorkItem, candidate_count};
use crate::types::{CompiledRotation, Match, TextureAlgorithm};

/// A reusable CPU scanner with a fixed number of worker threads.
pub struct CpuScanner {
    threads: usize,
}

impl CpuScanner {
    /// Creates a scanner that may run up to `threads` workers concurrently.
    pub fn new(threads: usize) -> Result<Self, String> {
        if threads == 0 {
            return Err("CPU thread count must be positive".to_owned());
        }
        Ok(Self { threads })
    }

    /// Returns the configured maximum worker count.
    pub fn threads(&self) -> usize {
        self.threads
    }

    pub(crate) fn scan_textures(
        &self,
        plan: &ScanPlan<'_>,
        textures: TextureScan<'_>,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        macro_rules! scan {
            ($sampler:ty) => {
                self.scan_tiles(plan, sink, progress, &cancelled, |item, emit| {
                    let filter = &textures.filters.directions[item.direction_index];
                    scan_item::<$sampler>(
                        item,
                        &filter.constraints,
                        filter.forced_errors,
                        textures.max_errors,
                        &cancelled,
                        emit,
                    );
                })
            };
        }
        match textures.algorithm {
            TextureAlgorithm::Vanilla1 => scan!(Vanilla1),
            TextureAlgorithm::Vanilla2 => scan!(Vanilla2),
            TextureAlgorithm::Vanilla3 => scan!(Vanilla3),
            TextureAlgorithm::Sodium1 => scan!(Sodium1),
            TextureAlgorithm::Sodium2 => scan!(Sodium2),
            TextureAlgorithm::Bedrock => scan!(Bedrock),
        }
    }

    pub(crate) fn scan_tiles(
        &self,
        plan: &ScanPlan<'_>,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: &(impl Fn() -> bool + Sync),
        scan_item: impl Fn(&WorkItem, &mut dyn FnMut(Match)) + Sync,
    ) {
        let next_item = AtomicUsize::new(0);

        // Callbacks are serialized so callers can use ordinary FnMut state and
        // batches from different workers never interleave on stdout.
        let sink = Mutex::new(sink);
        let progress = Mutex::new((progress, 0_u64, 0_usize));
        let worker_count = cmp::min(self.threads, plan.total_items());

        thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let mut emit = |found| sink.lock().unwrap()(&[found]);
                    while !cancelled() {
                        let work_num = next_item.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = plan.work_item(work_num) else {
                            break;
                        };

                        scan_item(&item, &mut emit);

                        // A cancelled partial tile is not counted as complete.
                        if cancelled() {
                            break;
                        }
                        let mut state = progress.lock().unwrap();
                        let (report, candidates, completed) = &mut *state;
                        *candidates = candidates.saturating_add(candidate_count(&item).0);
                        *completed += 1;
                        report(*candidates, *completed);
                    }
                });
            }
        });
    }
}

#[inline(always)]
pub(crate) fn count_mismatches<A: TextureSampler>(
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
    use super::*;
    use crate::config::{IntRange, ScanOrder, TileSize, legacy::LegacyConfig};
    use crate::rules::texture::get_texture;
    use crate::search::Search;
    use crate::types::RotationInfo;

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
                RotationInfo::netherrack(0, 0, 0, 0, crate::types::Face::Up),
                RotationInfo::netherrack(0, 0, 0, 1, crate::types::Face::Up),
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
