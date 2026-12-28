//! Shared compiled checks and CPU evaluation for every rule family.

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
        Self { blocks }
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
    }
}
