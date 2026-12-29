//! Shared compiled checks and CPU evaluation for every rule family.

use crate::rules::texture::TextureAlgorithm;
use crate::rules::texture::sampler::{self, TextureSampler};
use crate::rules::{gradient, offsets, texture};
use crate::search::plan::WorkItem;
use crate::types::{Int3, Match};

#[derive(Clone, Copy)]
pub(crate) enum Check {
    Texture(texture::Check),
    Offset(offsets::OffsetCheck),
    BedrockOffset(offsets::OffsetCheck),
    Gradient(gradient::Check),
}

impl Check {
    fn rank(self) -> u8 {
        // Offset checks are cheap and can reject a block before its other checks.
        match self {
            Self::Offset(_) | Self::BedrockOffset(_) => 0,
            Self::Texture(_) => 1,
            Self::Gradient(_) => 2,
        }
    }

    fn matches(self, position: Int3, gradient: Option<&gradient::Evaluator>) -> bool {
        match self {
            Self::Texture(check) => check.matches(position),
            Self::Offset(check) => check.matches(position),
            Self::BedrockOffset(check) => check.matches_bedrock(position),
            Self::Gradient(check) => gradient
                .expect("gradient observations have a compiled evaluator")
                .matches(position, &check),
        }
    }
}

pub(crate) struct Block {
    pub(crate) position: Int3,
    pub(crate) checks: Vec<Check>,
}

pub(crate) struct Heading {
    pub(crate) blocks: Vec<Block>,
    textures: Option<TextureChecks>,
}

impl Heading {
    fn new(mut tests: Vec<(Int3, Check)>) -> Self {
        tests.sort_unstable_by_key(|(position, check)| (*position, check.rank()));
        let mut blocks: Vec<Block> = Vec::new();
        for (position, check) in tests {
            match blocks.last_mut() {
                Some(block) if block.position == position => block.checks.push(check),
                _ => blocks.push(Block {
                    position,
                    checks: vec![check],
                }),
            }
        }
        let textures = TextureChecks::new(&blocks);
        Self { blocks, textures }
    }

    fn mismatches(
        &self,
        origin: Int3,
        max_errors: i32,
        gradient: Option<&gradient::Evaluator>,
    ) -> i32 {
        let mut mismatches = 0;
        for block in &self.blocks {
            let position = origin.wrapping_add(block.position);
            if !block
                .checks
                .iter()
                .all(|check| check.matches(position, gradient))
            {
                mismatches += 1;
                if mismatches > max_errors {
                    break;
                }
            }
        }
        mismatches
    }
}

/// Texture-only headings can use contiguous masks and one sampler per work item.
struct TextureChecks {
    algorithm: TextureAlgorithm,
    masks: Vec<(Int3, u16)>,
    forced_errors: i32,
}

impl TextureChecks {
    fn new(blocks: &[Block]) -> Option<Self> {
        let [Check::Texture(first)] = blocks.first()?.checks.as_slice() else {
            return None;
        };
        let mut masks = Vec::with_capacity(blocks.len());
        let mut forced_errors = 0;
        for block in blocks {
            let [Check::Texture(check)] = block.checks.as_slice() else {
                return None;
            };
            if check.algorithm != first.algorithm {
                return None;
            }
            if check.accepted == 0 {
                forced_errors += 1;
            } else {
                masks.push((block.position, check.accepted));
            }
        }
        // Try the most selective masks first so candidates fail sooner.
        masks.sort_by_key(|&(_, mask)| mask.count_ones());
        Some(Self {
            algorithm: first.algorithm,
            masks,
            forced_errors,
        })
    }

    fn scan(
        &self,
        item: &WorkItem,
        max_errors: i32,
        cancelled: &(impl Fn() -> bool + Sync),
        emit: &mut dyn FnMut(Match),
    ) {
        if self.forced_errors > max_errors {
            return;
        }
        macro_rules! scan {
            ($sampler:ty) => {
                self.scan_with::<$sampler, _>(item, max_errors, cancelled, emit)
            };
        }
        match self.algorithm {
            TextureAlgorithm::Vanilla1 => scan!(sampler::Vanilla1),
            TextureAlgorithm::Vanilla2 => scan!(sampler::Vanilla2),
            TextureAlgorithm::Vanilla3 => scan!(sampler::Vanilla3),
            TextureAlgorithm::Sodium1 => scan!(sampler::Sodium1),
            TextureAlgorithm::Sodium2 => scan!(sampler::Sodium2),
            TextureAlgorithm::Bedrock => scan!(sampler::Bedrock),
        }
    }

    fn scan_with<A: TextureSampler, C: Fn() -> bool + Sync>(
        &self,
        item: &WorkItem,
        max_errors: i32,
        cancelled: &C,
        emit: &mut dyn FnMut(Match),
    ) {
        if max_errors == self.forced_errors {
            // Every remaining mask must pass when forced errors exhaust the budget.
            scan_candidates(item, cancelled, emit, |origin| {
                self.masks
                    .iter()
                    .all(|&mask| texture_matches::<A>(origin, mask))
                    .then_some(max_errors)
            });
        } else {
            scan_candidates(item, cancelled, emit, |origin| {
                self.accepted_mismatches::<A>(origin, max_errors)
            });
        }
    }

    #[inline(always)]
    fn accepted_mismatches<A: TextureSampler>(&self, origin: Int3, max_errors: i32) -> Option<i32> {
        let mut mismatches = self.forced_errors;
        for &mask in &self.masks {
            if !texture_matches::<A>(origin, mask) {
                mismatches += 1;
                if mismatches > max_errors {
                    return None;
                }
            }
        }
        Some(mismatches)
    }
}

#[inline(always)]
fn texture_matches<A: TextureSampler>(origin: Int3, (offset, accepted): (Int3, u16)) -> bool {
    let pos = origin.wrapping_add(offset);
    accepted & (1 << A::sample(pos.x, pos.y, pos.z, 16)) != 0
}

/// All compiled observations, grouped for one shared error count per block.
pub(crate) struct CheckSet {
    headings: Vec<Heading>,
    gradient: Option<gradient::Evaluator>,
    max_errors: i32,
}

impl CheckSet {
    pub(crate) fn new(
        mut tests: Vec<Vec<(Int3, Check)>>,
        gradient: Option<gradient::Evaluator>,
        max_errors: i32,
    ) -> Self {
        let headings = tests.drain(..).map(Heading::new).collect();
        Self {
            headings,
            gradient,
            max_errors,
        }
    }

    pub(crate) fn headings(&self) -> &[Heading] {
        &self.headings
    }

    pub(crate) fn max_errors(&self) -> i32 {
        self.max_errors
    }

    pub(crate) fn gradient(&self) -> Option<&gradient::Evaluator> {
        self.gradient.as_ref()
    }

    /// Evaluates one tile or lifted column through the shared CPU loop.
    pub(crate) fn scan_item(
        &self,
        item: &WorkItem,
        cancelled: &(impl Fn() -> bool + Sync),
        emit: &mut dyn FnMut(Match),
    ) {
        let heading = &self.headings[item.direction_index];
        if let Some(textures) = &heading.textures {
            textures.scan(item, self.max_errors, cancelled, emit);
        } else {
            scan_candidates(item, cancelled, emit, |origin| {
                let mismatches =
                    heading.mismatches(origin, self.max_errors, self.gradient.as_ref());
                (mismatches <= self.max_errors).then_some(mismatches)
            });
        }
    }
}

fn scan_candidates(
    item: &WorkItem,
    cancelled: &(impl Fn() -> bool + Sync),
    emit: &mut dyn FnMut(Match),
    accepted_mismatches: impl Fn(Int3) -> Option<i32>,
) {
    for x in item.start.x..item.end.x {
        for z in item.start.z..item.end.z {
            let mut start_y = item.start.y;
            while start_y < item.end.y {
                if cancelled() {
                    return;
                }
                // Poll at the column start and at heights divisible by 256.
                let end_y = (start_y | 255).saturating_add(1).min(item.end.y);
                for y in start_y..end_y {
                    if let Some(mismatches) = accepted_mismatches(Int3 { x, y, z }) {
                        emit(Match {
                            x,
                            y,
                            z,
                            mismatches,
                            direction: item.direction,
                        });
                    }
                }
                start_y = end_y;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn specialized_texture_scans_match_grouped_checks() {
        let item = WorkItem {
            start: [i32::MAX - 2, -258, i32::MIN].into(),
            end: [i32::MAX, 3, i32::MIN + 2].into(),
            direction_index: 0,
            direction: 90,
        };
        for algorithm in [
            TextureAlgorithm::Vanilla1,
            TextureAlgorithm::Vanilla2,
            TextureAlgorithm::Vanilla3,
            TextureAlgorithm::Sodium1,
            TextureAlgorithm::Sodium2,
            TextureAlgorithm::Bedrock,
        ] {
            for max_errors in 0..=2 {
                let tests = [([0, 0, 0], 0), ([3, -2, 0], 0x3333), ([0, 1, -2], 0x5555)]
                    .into_iter()
                    .map(|(pos, accepted)| {
                        (
                            pos.into(),
                            Check::Texture(texture::Check {
                                algorithm,
                                accepted,
                            }),
                        )
                    })
                    .collect();
                let checks = CheckSet::new(vec![tests], None, max_errors);
                let heading = &checks.headings()[0];
                assert!(heading.textures.is_some());

                let mut expected = Vec::new();
                for x in item.start.x..item.end.x {
                    for z in item.start.z..item.end.z {
                        for y in item.start.y..item.end.y {
                            let mismatches = heading.mismatches(Int3 { x, y, z }, max_errors, None);
                            if mismatches <= max_errors {
                                expected.push(Match {
                                    x,
                                    y,
                                    z,
                                    direction: item.direction,
                                    mismatches,
                                });
                            }
                        }
                    }
                }
                let mut actual = Vec::new();
                checks.scan_item(&item, &|| false, &mut |found| actual.push(found));
                assert_eq!(actual, expected, "{algorithm}, tolerance {max_errors}");
            }
        }
    }

    #[test]
    fn polls_cancellation_at_the_next_height_boundary() {
        let item = WorkItem {
            start: [0, -2, 0].into(),
            end: [1, 512, 1].into(),
            direction_index: 0,
            direction: 0,
        };
        let cancelled = AtomicBool::new(false);
        let mut heights = Vec::new();
        scan_candidates(
            &item,
            &|| cancelled.load(Ordering::Relaxed),
            &mut |found| {
                heights.push(found.y);
                cancelled.store(true, Ordering::Relaxed);
            },
            |_| Some(0),
        );
        assert_eq!(heights, [-2, -1]);
    }
}
