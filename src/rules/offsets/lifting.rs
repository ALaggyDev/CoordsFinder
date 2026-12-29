//! CPU block offset search using fanda857's low-bit lifting algorithm.
//!
//! Enumerate the low 16 X/Z bits, then lift one bit per axis up to bit 28.
//! Each determined seed bit prunes whole subtrees before texture sampling.
//!
//! See `docs/fast_bit_lifting.rs` for the standalone reference traversal.

use crate::backend::cpu::CpuScanner;
use crate::config::{IntRange, SearchSettings};
use crate::search::plan::WorkItem;
use crate::types::{Int3, Match, rotate_xz};

use super::{
    ColumnOffset, OffsetCheck, OffsetInfo, coordinate_seed, merge_column_checks, merge_columns,
    validate_world_bounds,
};

const BASE: u32 = 1 << 16;

/// An exact-offset traversal over X/Z columns for each requested heading.
#[derive(Debug)]
pub(crate) struct LiftingPlan {
    x: IntRange,
    z: IntRange,
    y: IntRange,
    headings: Vec<(i32, Vec<Constraint>)>,
}

/// Allowed low nibble prefixes for each number of known bits (0 through 4).
#[derive(Clone, Debug)]
struct Constraint {
    dx: u32,
    dz: u32,
    possible: [[u16; 5]; 3],
}

fn prefixes(accepted: u16) -> [u16; 5] {
    std::array::from_fn(|bits| {
        let mut possible = 0;
        for n in 0..16 {
            if accepted & (1 << n) != 0 {
                possible |= 1 << (n & ((1 << bits) - 1));
            }
        }
        possible
    })
}

impl LiftingPlan {
    pub(crate) fn new(
        settings: &SearchSettings,
        observations: &[OffsetInfo],
    ) -> Result<Self, String> {
        let (x, z) = (settings.x_range, settings.z_range);
        validate_world_bounds([x.start..x.end, z.start..z.end])?;
        Ok(Self::from_groups(settings, merge_columns(observations)?))
    }

    pub(super) fn from_checks(
        settings: &SearchSettings,
        checks: impl IntoIterator<Item = (Int3, OffsetCheck)>,
    ) -> Result<Self, String> {
        let (x, z) = (settings.x_range, settings.z_range);
        validate_world_bounds([x.start..x.end, z.start..z.end])?;
        Ok(Self::from_groups(settings, merge_column_checks(checks)?))
    }

    fn from_groups(settings: &SearchSettings, mut groups: Vec<ColumnOffset>) -> Self {
        // Check the most restrictive early nibble first, independent of hash order.
        groups.sort_unstable_by_key(|group| (group.check.0.map(u16::count_ones), group.x, group.z));
        let headings = settings
            .headings
            .iter()
            .map(|&heading| {
                let constraints = groups
                    .iter()
                    .map(|&ColumnOffset { x, z, check }| {
                        // Negation mirrors displacement, so nibble n becomes 15-n.
                        let (dx, dz) = rotate_xz(x, z, heading);
                        Constraint {
                            dx: dx as u32,
                            dz: dz as u32,
                            possible: check.rotate(heading).0.map(prefixes),
                        }
                    })
                    .collect();
                (heading, constraints)
            })
            .collect();
        Self {
            x: settings.x_range,
            z: settings.z_range,
            y: settings.y_range,
            headings,
        }
    }

    pub(crate) fn work_items(&self) -> usize {
        root_count(self.x) * self.headings.len()
    }
}

impl Constraint {
    #[inline(always)]
    fn seed(&self, x: u32, z: u32) -> u32 {
        coordinate_seed(x.wrapping_add(self.dx), z.wrapping_add(self.dz))
    }

    #[inline(always)]
    fn accepts(&self, seed: u32, bits: u32) -> bool {
        for axis in 0..3 {
            let shift = 16 + axis as u32 * 4;
            let known = bits.saturating_sub(shift).min(4);
            let value = (seed >> shift) & ((1 << known) - 1);
            if self.possible[axis][known as usize] & (1 << value) == 0 {
                return false;
            }
        }
        true
    }
}

/// A prefix is usable if any integer in the half-open range has these low bits.
fn in_bounds(value: u32, bits: u32, range: IntRange) -> bool {
    let distance = value.wrapping_sub(range.start as u32) & ((1 << bits) - 1);
    i64::from(range.start) + i64::from(distance) < i64::from(range.end)
}

fn root_count(range: IntRange) -> usize {
    (i64::from(range.end) - i64::from(range.start)).clamp(0, i64::from(BASE)) as usize
}

fn lift(
    x: u32,
    z: u32,
    bits: u32,
    plan: &LiftingPlan,
    constraints: &[Constraint],
    cancelled: &impl Fn() -> bool,
    found: &mut impl FnMut(i32, i32),
) {
    if cancelled() {
        return;
    }
    if bits == 28 {
        found((x as i32) << 4 >> 4, (z as i32) << 4 >> 4);
        return;
    }
    // Both multipliers and the polynomial derivative are odd. At the first
    // lift, the next seed bit toggles by X_bit XOR Z_bit for every observation.
    let mut toggles = 3;
    if bits == 16 {
        for constraint in constraints {
            let mut allowed = constraint.possible[0][1];
            if constraint.seed(x, z) & (1 << 16) != 0 {
                allowed = ((allowed & 1) << 1) | (allowed >> 1);
            }
            toggles &= allowed;
            if toggles == 0 {
                return;
            }
        }
    }
    for option in 0..4 {
        if toggles & (1 << ((option & 1) ^ (option >> 1))) == 0 {
            continue;
        }
        let next_x = x | ((option & 1) << bits);
        let next_z = z | ((option >> 1) << bits);
        if in_bounds(next_x, bits + 1, plan.x)
            && in_bounds(next_z, bits + 1, plan.z)
            && constraints
                .iter()
                .all(|c| c.accepts(c.seed(next_x, next_z), bits + 1))
        {
            lift(
                next_x,
                next_z,
                bits + 1,
                plan,
                constraints,
                cancelled,
                found,
            );
        }
    }
}

impl LiftingPlan {
    pub(crate) fn scan(
        &self,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: &(impl Fn() -> bool + Sync),
        visit: impl Fn(&WorkItem, &mut dyn FnMut(Match)) + Sync,
    ) {
        let x_count = root_count(self.x);
        let z_count = root_count(self.z);
        scanner.scan_items(
            self.work_items(),
            sink,
            progress,
            cancelled,
            |item, emit| {
                let direction_index = item / x_count;
                let (direction, constraints) = &self.headings[direction_index];
                let x = (self.x.start as u32).wrapping_add((item % x_count) as u32) & (BASE - 1);
                for ordinal in 0..z_count {
                    if cancelled() {
                        break;
                    }
                    let z = (self.z.start as u32).wrapping_add(ordinal as u32) & (BASE - 1);
                    lift(x, z, 16, self, constraints, cancelled, &mut |x, z| {
                        let column = WorkItem {
                            start: Int3 {
                                x,
                                y: self.y.start,
                                z,
                            },
                            end: Int3 {
                                x: x + 1,
                                y: self.y.end,
                                z: z + 1,
                            },
                            direction_index,
                            direction: *direction,
                        };
                        visit(&column, emit);
                    });
                }
                z_count as u64
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuScanner;
    use crate::config::legacy::LegacyConfig;
    use crate::rules::texture::legacy::{RotationInfo, prepare_filters};
    use crate::rules::texture::{TextureAlgorithm, get_texture, visible_four_way};
    use crate::search::Search;
    use crate::types::{Int3, Match};

    // Independent Java-style 64-bit coordinate hash; offset nibbles are the
    // low 12 bits after the signed shift. The actual block height is ignored.
    fn java_nibbles(x: i32, z: i32) -> [u8; 3] {
        let seed = i64::from(x.wrapping_mul(3_129_871)) ^ (i64::from(z) * 116_129_781);
        let seed = seed
            .wrapping_mul(seed)
            .wrapping_mul(42_317_861)
            .wrapping_add(seed.wrapping_mul(11))
            >> 16;
        std::array::from_fn(|axis| ((seed >> (axis * 4)) & 15) as u8)
    }

    fn prepare(config: &LegacyConfig) -> Result<Vec<Vec<Constraint>>, String> {
        Ok(
            LiftingPlan::new(&SearchSettings::from(config), &config.offsets)?
                .headings
                .into_iter()
                .map(|(_, constraints)| constraints)
                .collect(),
        )
    }

    fn collect(config: &LegacyConfig, threads: usize) -> Vec<Match> {
        let mut found = Vec::new();
        Search::from_legacy(config.clone())
            .unwrap()
            .scan_cpu(
                &CpuScanner::new(threads).unwrap(),
                |batch| found.extend_from_slice(batch),
                |_, _| {},
                || false,
            )
            .unwrap();
        found.sort_unstable_by_key(|m| (m.x, m.y, m.z, m.direction));
        found
    }

    #[test]
    fn supplied_full_xyz_examples_lift_to_signed_coordinates() {
        for (origin, rows) in [
            (
                (12_541_022, 10_457_150),
                [
                    (2, -1, [11, 11, 5]),
                    (1, 0, [3, 2, 15]),
                    (3, -2, [10, 11, 12]),
                    (3, -1, [7, 8, 0]),
                    (-4, 1, [6, 15, 11]),
                ],
            ),
            (
                (-1_392_121, -10_529_167),
                [
                    (2, -1, [13, 6, 2]),
                    (1, 0, [9, 8, 13]),
                    (3, -2, [6, 2, 6]),
                    (3, -1, [6, 5, 12]),
                    (-4, 1, [15, 12, 13]),
                ],
            ),
        ] {
            let config = LegacyConfig {
                x_range: IntRange {
                    start: origin.0 - 3,
                    end: origin.0 + 4,
                },
                y_range: IntRange { start: 0, end: 1 },
                z_range: IntRange {
                    start: origin.1 - 3,
                    end: origin.1 + 4,
                },
                offsets: rows
                    .into_iter()
                    .map(|(x, z, n)| OffsetInfo {
                        position: Int3 { x, y: 7, z },
                        nibbles: n.map(Some),
                        dripstone: false,
                    })
                    .collect(),
                ..LegacyConfig::default()
            };
            assert_eq!(
                collect(&config, 3),
                vec![Match {
                    x: origin.0,
                    y: 0,
                    z: origin.1,
                    mismatches: 0,
                    direction: 0,
                }]
            );
        }
    }

    #[test]
    fn partial_clipped_lifting_matches_brute_force_with_textures_and_rotations() {
        let origin = (-65_540, 65_534);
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
                directions: vec![0, 90, 180, 270],
                x_range: IntRange {
                    start: origin.0 - 14,
                    end: origin.0 + 15,
                },
                y_range: IntRange { start: -2, end: 2 },
                z_range: IntRange {
                    start: origin.1 - 14,
                    end: origin.1 + 15,
                },
                error_tolerance: 1,
                filter: vec![
                    RotationInfo::new(
                        0,
                        0,
                        0,
                        visible_four_way(
                            algorithm,
                            get_texture(algorithm, origin.0, 0, origin.1, 16),
                        ),
                        false,
                    ),
                    RotationInfo::new(1, 0, 0, 0, algorithm != TextureAlgorithm::Bedrock),
                ],
                offsets: vec![OffsetInfo {
                    // Offset positions deliberately exceed the texture int8 limits.
                    position: Int3 {
                        x: i32::MAX,
                        y: 30,
                        z: -300,
                    },
                    nibbles: [Some(3), None, Some(12)],
                    dripstone: true,
                }],
                ..LegacyConfig::default()
            };
            let offsets = prepare(&config).unwrap();
            let textures =
                prepare_filters(&config.filter, algorithm, &config.directions, 1).unwrap();
            let mut expected = Vec::new();
            for x in config.x_range.start..config.x_range.end {
                for z in config.z_range.start..config.z_range.end {
                    for (index, constraints) in offsets.iter().enumerate() {
                        let c = &constraints[0];
                        let n =
                            java_nibbles(x.wrapping_add(c.dx as i32), z.wrapping_add(c.dz as i32));
                        if !(0..3).all(|axis| c.possible[axis][4] & (1 << n[axis]) != 0) {
                            continue;
                        }
                        for y in config.y_range.start..config.y_range.end {
                            let filter = &textures.directions[index];
                            let mismatches = filter.forced_errors
                                + filter
                                    .constraints
                                    .iter()
                                    .filter(|sample| {
                                        let variant = get_texture(
                                            algorithm,
                                            x.wrapping_add(sample.x),
                                            y.wrapping_add(sample.y),
                                            z.wrapping_add(sample.z),
                                            16,
                                        );
                                        sample.accepted_indices & (1 << variant) == 0
                                    })
                                    .count() as i32;
                            if mismatches <= config.error_tolerance {
                                expected.push(Match {
                                    x,
                                    y,
                                    z,
                                    mismatches,
                                    direction: config.directions[index],
                                });
                            }
                        }
                    }
                }
            }
            expected.sort_unstable_by_key(|m| (m.x, m.y, m.z, m.direction));
            assert!(!expected.is_empty());
            assert_eq!(collect(&config, 4), expected, "{algorithm}");
        }
    }

    #[test]
    fn bounds_include_world_edges_and_exclude_range_ends() {
        for (x, z) in [(-30_000_000, 30_000_000), (-1, 0), (65_535, -65_536)] {
            let mut config = LegacyConfig {
                x_range: IntRange {
                    start: x,
                    end: x + 1,
                },
                y_range: IntRange { start: 2, end: 60 },
                z_range: IntRange {
                    start: z,
                    end: z + 1,
                },
                offsets: vec![OffsetInfo {
                    position: Int3::default(),
                    nibbles: java_nibbles(x, z).map(Some),
                    dripstone: false,
                }],
                ..LegacyConfig::default()
            };
            let found = collect(&config, 2);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].y, 0);
            assert!(found.iter().all(|m| m.x == x && m.z == z));
            config.x_range = IntRange {
                start: x - 1,
                end: x,
            };
            if x > -30_000_000 {
                assert!(collect(&config, 2).iter().all(|m| m.x < x));
            }
        }
    }

    #[test]
    fn rotates_displacements_and_merges_heights_without_losing_clipping() {
        let mut config = LegacyConfig {
            directions: vec![0, 90, 180, 270],
            x_range: IntRange { start: 0, end: 1 },
            z_range: IntRange { start: 0, end: 1 },
            offsets: vec![OffsetInfo {
                position: Int3 { x: 2, y: 1, z: -3 },
                nibbles: [Some(3), None, Some(7)],
                dripstone: true,
            }],
            ..LegacyConfig::default()
        };
        let constraints = prepare(&config).unwrap();
        for (index, (dx, dz, x, z)) in [
            (2, -3, 0xf, 1 << 7),
            (3, 2, 1 << 8, 0xf),
            (-2, 3, 0xf000, 1 << 8),
            (-3, -2, 1 << 7, 0xf000),
        ]
        .into_iter()
        .enumerate()
        {
            let c = &constraints[index][0];
            assert_eq!(
                (c.dx as i32, c.dz as i32, c.possible[0][4], c.possible[2][4]),
                (dx, dz, x, z)
            );
        }
        let mut second = config.offsets[0];
        second.position.y = 99;
        second.nibbles[0] = Some(0);
        config.offsets.push(second);
        assert_eq!(prepare(&config).unwrap()[0].len(), 1);
        config.offsets[1].nibbles[0] = Some(4);
        assert!(prepare(&config).unwrap_err().contains("contradictory"));
    }

    #[test]
    fn cancellation_stops_before_reporting_matches_or_progress() {
        let search =
            Search::load(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/offsets.conf")).unwrap();
        search
            .scan_cpu(
                &CpuScanner::new(2).unwrap(),
                |_| panic!("match after cancellation"),
                |_, _| panic!("progress after cancellation"),
                || true,
            )
            .unwrap();
    }
}
