//! Evaluates mixed observations with one shared error count per block.

use crate::backend::cpu::CpuScanner;
use crate::rules::offsets::lifting::LiftingPlan;
use crate::rules::{gradient, offsets, texture};
use crate::search::plan::{ScanPlan, WorkItem};
use crate::types::{Int3, Match};

enum Check {
    Texture(texture::Check),
    Offset(offsets::OffsetCheck),
    Gradient(gradient::Check),
}

impl Check {
    fn matches(
        &self,
        position: Int3,
        gradient_position: Int3,
        gradient: Option<&gradient::Search>,
    ) -> bool {
        match self {
            Self::Texture(check) => check.matches(position),
            Self::Offset(check) => check.matches(position),
            Self::Gradient(check) => gradient
                .expect("gradient observations have a compiled search")
                .matches(gradient_position, check),
        }
    }
}

struct Heading {
    blocks: Vec<(Int3, usize)>,
    checks: Vec<Check>,
}

impl Heading {
    fn new(mut tests: Vec<(Int3, Check)>) -> Self {
        tests.sort_unstable_by_key(|(position, check)| {
            // Offset masks are cheap and can reject an entire block before its other tests.
            (*position, !matches!(check, Check::Offset(_)))
        });
        let mut blocks = Vec::new();
        let mut checks = Vec::with_capacity(tests.len());
        for (position, check) in tests {
            checks.push(check);
            match blocks.last_mut() {
                Some((previous, end)) if *previous == position => *end = checks.len(),
                _ => blocks.push((position, checks.len())),
            }
        }
        Self { blocks, checks }
    }

    fn mismatches(
        &self,
        origin: Int3,
        max_errors: i32,
        gradient: Option<&gradient::Search>,
    ) -> i32 {
        let mut mismatches = 0;
        let mut start = 0;
        for &(offset, end) in &self.blocks {
            let position = origin.wrapping_add(offset);
            let gradient_position = Int3 {
                y: offset.y,
                ..position
            };
            if !self.checks[start..end]
                .iter()
                .all(|check| check.matches(position, gradient_position, gradient))
            {
                mismatches += 1;
                if mismatches > max_errors {
                    break;
                }
            }
            start = end;
        }
        mismatches
    }
}

pub(super) struct Combined {
    headings: Vec<Heading>,
    gradient: Option<gradient::Search>,
    max_errors: i32,
    pub(super) lifting: Option<LiftingPlan>,
}

impl Combined {
    pub(super) fn new(
        faces: Option<texture::Compiled>,
        offsets: offsets::Search,
        mut gradient: Option<gradient::Search>,
        max_errors: i32,
    ) -> Self {
        let faces = faces
            .map(texture::Compiled::into_checks)
            .unwrap_or_else(|| vec![Vec::new(); offsets.checks.len()]);
        let gradient_checks = gradient
            .as_mut()
            .map(|search| std::mem::take(&mut search.checks))
            .unwrap_or_else(|| vec![Vec::new(); offsets.checks.len()]);
        let headings = offsets
            .checks
            .into_iter()
            .zip(faces)
            .zip(gradient_checks)
            .map(|((offset_checks, faces), gradients)| {
                // Lifting already enforced every offset when the error budget is zero.
                let offset_len = if offsets.lifting.is_some() {
                    0
                } else {
                    offset_checks.len()
                };
                Heading::new(
                    offset_checks
                        .into_iter()
                        .take(offset_len)
                        .map(|(pos, check)| (pos, Check::Offset(check)))
                        .chain(
                            faces
                                .into_iter()
                                .map(|(pos, check)| (pos, Check::Texture(check))),
                        )
                        .chain(
                            gradients
                                .into_iter()
                                .map(|(pos, check)| (pos, Check::Gradient(check))),
                        )
                        .collect(),
                )
            })
            .collect();
        Self {
            headings,
            gradient,
            max_errors,
            lifting: offsets.lifting,
        }
    }

    pub(super) fn scan_cpu(
        &self,
        tiles: Option<&ScanPlan<'_>>,
        scanner: &CpuScanner,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: impl Fn() -> bool + Sync,
    ) {
        let visit = |item: &WorkItem, emit: &mut dyn FnMut(Match)| {
            let heading = &self.headings[item.direction_index];
            for x in item.start.x..item.end.x {
                for z in item.start.z..item.end.z {
                    if cancelled() {
                        return;
                    }
                    for y in item.start.y..item.end.y {
                        if y & 255 == 0 && cancelled() {
                            return;
                        }
                        let mismatches = heading.mismatches(
                            Int3 { x, y, z },
                            self.max_errors,
                            self.gradient.as_ref(),
                        );
                        if mismatches <= self.max_errors {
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
        };
        if let Some(lifting) = &self.lifting {
            lifting.scan(scanner, sink, progress, &cancelled, visit);
        } else {
            scanner.scan_tiles(
                tiles.expect("mixed search has a tile plan"),
                sink,
                progress,
                &cancelled,
                visit,
            );
        }
    }
}
