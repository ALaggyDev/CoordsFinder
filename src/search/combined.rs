//! Combines independently compiled rule checks under a shared block error budget.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::rules::{HeadingChecks, gradient, offsets, texture::faces};
use crate::types::{Int3, Match};

#[derive(Clone, Copy, Debug)]
enum Check {
    Face(faces::Check),
    Offset(offsets::OffsetCheck),
    Gradient(gradient::Check),
}

impl Check {
    fn matches(self, position: Int3) -> bool {
        match self {
            Self::Face(check) => check.matches(position),
            Self::Offset(check) => check.matches(position),
            Self::Gradient(check) => check.matches(position),
        }
    }
}

#[derive(Debug)]
struct Block {
    position: Int3,
    checks: Vec<Check>,
}

impl Block {
    fn matches(&self, origin: Int3) -> bool {
        let position = origin.wrapping_add(self.position);
        self.checks.iter().all(|check| check.matches(position))
    }
}

#[derive(Debug)]
pub(super) struct Combined {
    headings: Vec<Vec<Block>>,
}

impl Combined {
    pub(super) fn new(
        faces: HeadingChecks<faces::Check>,
        offsets: HeadingChecks<offsets::OffsetCheck>,
        gradients: HeadingChecks<gradient::Check>,
    ) -> Self {
        debug_assert_eq!(faces.len(), offsets.len());
        debug_assert_eq!(faces.len(), gradients.len());
        let headings = offsets
            .into_iter()
            .zip(faces)
            .zip(gradients)
            .map(|((offsets, faces), gradients)| {
                let mut blocks = BTreeMap::<Int3, Vec<Check>>::new();
                let checks = offsets
                    .into_iter()
                    .map(|(pos, check)| (pos, Check::Offset(check)))
                    .chain(
                        faces
                            .into_iter()
                            .map(|(pos, check)| (pos, Check::Face(check))),
                    )
                    .chain(
                        gradients
                            .into_iter()
                            .map(|(pos, check)| (pos, Check::Gradient(check))),
                    );
                for (position, check) in checks {
                    blocks.entry(position).or_default().push(check);
                }
                blocks
                    .into_iter()
                    .map(|(position, checks)| Block { position, checks })
                    .collect()
            })
            .collect();
        Self { headings }
    }

    pub(super) fn scan_column(
        &self,
        mut origin: Int3,
        heights: Range<i32>,
        (index, direction): (usize, i32),
        max_errors: i32,
        cancelled: &impl Fn() -> bool,
        emit: &mut dyn FnMut(Match),
    ) {
        for y in heights {
            if cancelled() {
                break;
            }
            origin.y = y;
            let mut mismatches = 0;
            for block in &self.headings[index] {
                if !block.matches(origin) {
                    mismatches += 1;
                    if mismatches > max_errors {
                        break;
                    }
                }
            }
            if mismatches <= max_errors {
                emit(Match {
                    x: origin.x,
                    y,
                    z: origin.z,
                    mismatches,
                    direction,
                });
            }
        }
    }
}
