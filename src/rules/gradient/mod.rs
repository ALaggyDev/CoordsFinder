//! Compiles observations for one terrain boundary.

use std::collections::BTreeMap;
use std::ops::Range;

use serde::Deserialize;

use crate::config::{Edition, SearchSettings};
use crate::types::Int3;

mod bedrock;
mod nether;
mod overworld;

const JAVA_BEDROCK_FLOOR: &str = "java/bedrock-floor-v3";
const JAVA_DEEPSLATE_TRANSITION: &str = "java/deepslate-transition-v3";
const JAVA_NETHER_FLOOR: &str = "java/nether-floor-v1";
const JAVA_NETHER_CEILING: &str = "java/nether-ceiling-v1";
const BEDROCK_OVERWORLD_FLOOR: &str = "bedrock/overworld-floor-v1";
const BEDROCK_DEEPSLATE_TRANSITION: &str = "bedrock/deepslate-transition-v1";
const BEDROCK_NETHER_FLOOR: &str = "bedrock/nether-floor-v1";
const BEDROCK_NETHER_CEILING: &str = "bedrock/nether-ceiling-v1";

pub(crate) const RULE_IDS: [&str; 8] = [
    JAVA_BEDROCK_FLOOR,
    JAVA_DEEPSLATE_TRANSITION,
    JAVA_NETHER_FLOOR,
    JAVA_NETHER_CEILING,
    BEDROCK_OVERWORLD_FLOOR,
    BEDROCK_DEEPSLATE_TRANSITION,
    BEDROCK_NETHER_FLOOR,
    BEDROCK_NETHER_CEILING,
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GradientObservation {
    pub pos: [i32; 3],
    pub block: String,
}

#[derive(Clone, Copy)]
pub(crate) struct Check {
    pub(crate) filled: bool,
}

pub(crate) struct Evaluator(Generator);

enum Generator {
    // Positional RNG shared by Java gradients and Bedrock's deepslate transition.
    Java(JavaGradient),
    Bedrock(bedrock::Surface),
}

#[derive(Clone, Copy)]
pub(crate) enum JavaRng {
    Xoroshiro([u64; 2]),
    Legacy(u64),
}

pub(crate) struct JavaGradient {
    rng: JavaRng,
    boundary: Boundary,
}

pub(crate) struct Compiled {
    pub(crate) evaluator: Evaluator,
    pub(crate) checks: Vec<Vec<(Int3, Check)>>,
}

/// Compiled absolute-height rules for one terrain boundary.
struct Boundary {
    layer: Range<i32>,
    transition: Range<i32>,
    cutoffs: Vec<u32>,
    ceiling: bool,
}

impl Boundary {
    fn new(layer: Range<i32>, transition: Range<i32>, ceiling: bool) -> Self {
        let cutoffs = (transition.start + 1..transition.end)
            .map(|y| cutoff(&transition, y))
            .collect();
        Self {
            layer,
            transition,
            cutoffs,
            ceiling,
        }
    }

    /// Absolute world heights where a material can occur.
    fn material_heights(&self, filled: bool) -> Range<i32> {
        match (self.ceiling, filled) {
            (false, true) => self.layer.start..self.layer.end.min(self.transition.end),
            (false, false) => self.layer.start.max(self.transition.start + 1)..self.layer.end,
            (true, true) => self.layer.start.max(self.transition.start + 1)..self.layer.end,
            (true, false) => self.layer.start..self.layer.end.min(self.transition.end),
        }
    }

    fn matches(&self, position: Int3, filled: bool, roll: impl FnOnce(Int3) -> u32) -> bool {
        let y = position.y;
        if !self.layer.contains(&y) {
            return false;
        }
        let roll_filled = if y <= self.transition.start {
            !self.ceiling
        } else if y >= self.transition.end {
            self.ceiling
        } else {
            let index = (y - self.transition.start - 1) as usize;
            let value = roll(position);
            if self.ceiling {
                value >= self.cutoffs[index]
            } else {
                value < self.cutoffs[index]
            }
        };
        roll_filled == filled
    }
}

pub(crate) fn compile(
    observations: &[GradientObservation],
    edition: Edition,
    rule: Option<&str>,
    seed: Option<i64>,
    settings: &SearchSettings,
) -> Result<Option<Compiled>, String> {
    if let Some(id) = rule.filter(|id| {
        !matches!(
            (edition, *id),
            (
                Edition::Java,
                JAVA_BEDROCK_FLOOR
                    | JAVA_DEEPSLATE_TRANSITION
                    | JAVA_NETHER_FLOOR
                    | JAVA_NETHER_CEILING
            ) | (
                Edition::Bedrock,
                BEDROCK_OVERWORLD_FLOOR
                    | BEDROCK_DEEPSLATE_TRANSITION
                    | BEDROCK_NETHER_FLOOR
                    | BEDROCK_NETHER_CEILING
            )
        )
    }) {
        return Err(format!(
            "gradient rule '{id}' is unavailable for {edition} Edition"
        ));
    }
    if observations.is_empty() {
        return Ok(None);
    }
    let boundary = rule.ok_or("game.gradient_rule is required for gradient observations")?;

    let (generator, filled_block, gap_block) = match boundary {
        JAVA_BEDROCK_FLOOR => {
            let seed = seed.ok_or("game.world_seed is required for Java gradients")?;
            (
                Generator::Java(JavaGradient {
                    rng: JavaRng::Xoroshiro(overworld::state(seed, overworld::BEDROCK_SALT)),
                    boundary: Boundary::new(-64..1, -64..-59, false),
                }),
                "minecraft:bedrock",
                Some("minecraft:deepslate"),
            )
        }
        JAVA_DEEPSLATE_TRANSITION | BEDROCK_DEEPSLATE_TRANSITION => {
            let seed = match boundary {
                JAVA_DEEPSLATE_TRANSITION => {
                    seed.ok_or("game.world_seed is required for Java gradients")?
                }
                _ => seed.ok_or_else(|| {
                    format!("game.world_seed is required for gradient rule '{boundary}'")
                })?,
            };
            let salt = if boundary == JAVA_DEEPSLATE_TRANSITION {
                overworld::DEEPSLATE_SALT
            } else {
                overworld::BEDROCK_DEEPSLATE_SALT
            };
            (
                Generator::Java(JavaGradient {
                    rng: JavaRng::Xoroshiro(overworld::state(seed, salt)),
                    boundary: Boundary::new(-59..320, 0..8, false),
                }),
                "minecraft:deepslate",
                Some("minecraft:stone"),
            )
        }
        JAVA_NETHER_FLOOR | JAVA_NETHER_CEILING => {
            let seed = seed.ok_or("game.world_seed is required for Java gradients")?;
            let (hash, layer, transition, ceiling) = if boundary == JAVA_NETHER_FLOOR {
                (nether::BEDROCK_FLOOR, 0..5, 0..5, false)
            } else {
                (nether::BEDROCK_ROOF, 123..128, 122..127, true)
            };
            (
                Generator::Java(JavaGradient {
                    rng: JavaRng::Legacy(nether::state(seed, hash)),
                    boundary: Boundary::new(layer, transition, ceiling),
                }),
                "minecraft:bedrock",
                Some("minecraft:netherrack"),
            )
        }
        BEDROCK_OVERWORLD_FLOOR | BEDROCK_NETHER_FLOOR | BEDROCK_NETHER_CEILING => {
            let surface = match boundary {
                BEDROCK_OVERWORLD_FLOOR => bedrock::Surface::OverworldFloor,
                BEDROCK_NETHER_FLOOR => bedrock::Surface::NetherFloor,
                _ => bedrock::Surface::NetherCeiling,
            };
            (Generator::Bedrock(surface), "minecraft:bedrock", None)
        }
        _ => unreachable!("validated gradient rule"),
    };
    let mut checks = BTreeMap::new();
    for (index, observation) in observations.iter().enumerate() {
        let filled = match observation.block.as_str() {
            block if block == filled_block => true,
            block if gap_block.is_none_or(|gap| block == gap) => false,
            block => {
                return Err(format!(
                    "gradients[{index}]: '{block}' is outside the material set for '{boundary}'"
                ));
            }
        };
        let pos = Int3::from(observation.pos);
        // Schema validation gives repeated observations at one block the same material.
        checks.insert(pos, Check { filled });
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
    Ok(Some(Compiled {
        evaluator: Evaluator(generator),
        checks,
    }))
}

/// Returns the filled-material roll threshold at an absolute world Y.
fn cutoff(transition: &Range<i32>, y: i32) -> u32 {
    let probability =
        1.0 - f64::from(y - transition.start) / f64::from(transition.end - transition.start);
    // Integer rolls below the Java double are exactly those below its ceiling.
    (probability * f64::from(1 << 24)).ceil() as u32
}

impl Compiled {
    /// Candidate origin Y values compatible with every gradient observation.
    pub(crate) fn candidate_y_range(&self) -> Range<i64> {
        let mut range = i64::MIN..i64::MAX;
        for &(pos, check) in &self.checks[0] {
            let heights = self.evaluator.material_heights(check.filled);
            let offset = i64::from(pos.y);
            range.start = range
                .start
                .max(i64::from(heights.start).saturating_sub(offset));
            range.end = range.end.min(i64::from(heights.end).saturating_sub(offset));
        }
        range
    }
}

impl Evaluator {
    fn material_heights(&self, filled: bool) -> Range<i32> {
        match &self.0 {
            Generator::Java(java) => java.boundary.material_heights(filled),
            Generator::Bedrock(surface) => surface.heights(filled),
        }
    }

    pub(crate) fn matches(&self, position: Int3, check: &Check) -> bool {
        match &self.0 {
            Generator::Java(java) => {
                java.boundary
                    .matches(position, check.filled, |pos| match java.rng {
                        JavaRng::Xoroshiro(state) => overworld::roll(state, pos),
                        JavaRng::Legacy(state) => nether::roll(state, pos),
                    })
            }
            Generator::Bedrock(surface) => surface.matches(position, check.filled),
        }
    }

    pub(crate) fn java(&self) -> Option<&JavaGradient> {
        match &self.0 {
            Generator::Java(java) => Some(java),
            Generator::Bedrock(_) => None,
        }
    }
}

impl JavaGradient {
    pub(crate) fn rng(&self) -> JavaRng {
        self.rng
    }

    pub(crate) fn ceiling(&self) -> bool {
        self.boundary.ceiling
    }

    pub(crate) fn layer(&self) -> Range<i32> {
        self.boundary.layer.clone()
    }

    pub(crate) fn transition(&self) -> Range<i32> {
        self.boundary.transition.clone()
    }

    pub(crate) fn cutoffs(&self) -> &[u32] {
        &self.boundary.cutoffs
    }
}
