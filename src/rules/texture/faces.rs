//! Compiles visible face transforms into masks over each texture rule's output.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::constraints::{CompiledRotation, PreparedDirection, PreparedFilters, PreparedTextures};
use super::models::{netherrack_turn, visible_four_way};
use super::optifine::{natural_for_face, natural_transform, optifine_index, optifine_side};
use super::{TextureAlgorithm, get_texture};
use crate::config::Edition;
use crate::rules::HeadingChecks;
use crate::types::Int3;

/// One of Minecraft's six world-facing block faces.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub(crate) enum Face {
    Up,
    Down,
    North,
    South,
    East,
    West,
}

impl Face {
    /// Rotates a horizontal face clockwise around Y in world coordinates.
    pub(crate) fn rotate_y(self, quarter_turns: u8) -> Self {
        let mut face = self;
        for _ in 0..quarter_turns % 4 {
            face = match face {
                Self::North => Self::East,
                Self::East => Self::South,
                Self::South => Self::West,
                Self::West => Self::North,
                vertical => vertical,
            };
        }
        face
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FaceObservation {
    pub pos: [i32; 3],
    pub block: String,
    pub face: Face,
    pub turn: u16,
    pub mirror: Option<bool>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Rule {
    Model(TextureAlgorithm),
    Optifine,
}

impl Rule {
    pub(crate) const IDS: [(&str, Self); 7] = [
        ("java/vanilla-v1", Self::Model(TextureAlgorithm::Vanilla1)),
        ("java/vanilla-v2", Self::Model(TextureAlgorithm::Vanilla2)),
        ("java/vanilla-v3", Self::Model(TextureAlgorithm::Vanilla3)),
        ("sodium/weighted-v1", Self::Model(TextureAlgorithm::Sodium1)),
        ("sodium/weighted-v2", Self::Model(TextureAlgorithm::Sodium2)),
        (
            "bedrock/isotropic-v1",
            Self::Model(TextureAlgorithm::Bedrock),
        ),
        ("optifine/natural-v1", Self::Optifine),
    ];

    fn parse(id: &str) -> Result<Self, String> {
        Self::IDS
            .iter()
            .find_map(|&(name, rule)| (name == id).then_some(rule))
            .ok_or_else(|| format!("unknown texture rule '{id}'"))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Transform {
    pub(super) turns: u8,
    pub(super) mirror: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Check {
    Model {
        algorithm: TextureAlgorithm,
        accepted: u16,
    },
    Optifine {
        side: i32,
        accepted: u8,
    },
}

impl Check {
    pub(crate) fn matches(self, pos: Int3) -> bool {
        match self {
            Self::Model {
                algorithm,
                accepted,
            } => {
                let index = get_texture(algorithm, pos.x, pos.y, pos.z, 16);
                accepted & (1 << index) != 0
            }
            Self::Optifine { side, accepted } => accepted & (1 << optifine_index(pos, side)) != 0,
        }
    }

    fn merge(&mut self, other: Self) -> bool {
        match (self, other) {
            (
                Self::Model { accepted, .. },
                Self::Model {
                    accepted: other, ..
                },
            ) => *accepted &= other,
            (
                Self::Optifine { side, accepted },
                Self::Optifine {
                    side: other_side,
                    accepted: other,
                },
            ) if *side == other_side => *accepted &= other,
            _ => return false,
        }
        true
    }
}

pub(crate) enum Compiled {
    Weighted(PreparedTextures),
    Checks(HeadingChecks<Check>),
}

pub(crate) fn compile(
    observations: &[FaceObservation],
    edition: Edition,
    selected: Option<&str>,
    headings: &[i32],
    texture_only: bool,
) -> Result<Compiled, String> {
    let rule = selected.map(Rule::parse).transpose()?;
    if let Some(rule) = rule {
        let bedrock = rule == Rule::Model(TextureAlgorithm::Bedrock);
        if bedrock != (edition == Edition::Bedrock) {
            return Err(format!(
                "texture rule '{}' is unavailable for {edition} Edition",
                selected.unwrap_or_default()
            ));
        }
    }
    if observations.is_empty() {
        return Ok(Compiled::Checks(vec![Vec::new(); headings.len()]));
    }
    let rule = rule.ok_or("game.texture_rule is required for face observations")?;
    let checks = headings
        .iter()
        .map(|&heading| {
            let mut blocks: BTreeMap<Int3, Vec<Check>> = BTreeMap::new();
            for (index, observation) in observations.iter().enumerate() {
                let check = compile_face(rule, observation, heading)
                    .map_err(|error| format!("faces[{index}]: {error}"))?;
                let position = Int3::from(observation.pos).rotate_y(heading);
                let checks = blocks.entry(position).or_default();
                if !checks.iter_mut().any(|existing| existing.merge(check)) {
                    checks.push(check);
                }
            }
            Ok(blocks
                .into_iter()
                .flat_map(|(position, checks)| {
                    checks.into_iter().map(move |check| (position, check))
                })
                .collect())
        })
        .collect::<Result<HeadingChecks<Check>, String>>()?;

    match rule {
        Rule::Model(algorithm) if texture_only => Ok(Compiled::Weighted(weighted_search(
            algorithm, headings, checks,
        ))),
        _ => Ok(Compiled::Checks(checks)),
    }
}

fn weighted_search(
    algorithm: TextureAlgorithm,
    headings: &[i32],
    checks: HeadingChecks<Check>,
) -> PreparedTextures {
    let full_mask = if algorithm == TextureAlgorithm::Bedrock {
        0xf
    } else {
        u16::MAX
    };
    let mut conflicts_by_direction = Vec::new();
    let directions = headings
        .iter()
        .zip(checks)
        .map(|(&heading, checks)| {
            let mut constraints = Vec::new();
            let mut conflicts = Vec::new();
            for (position, check) in checks {
                let Check::Model {
                    accepted: accepted_indices,
                    ..
                } = check
                else {
                    unreachable!("weighted faces compile into model masks");
                };
                match accepted_indices {
                    0 => conflicts.push(position),
                    mask if mask == full_mask => {}
                    _ => constraints.push(CompiledRotation {
                        x: position.x,
                        y: position.y,
                        z: position.z,
                        accepted_indices,
                    }),
                }
            }
            let forced_errors = conflicts.len() as i32;
            if !conflicts.is_empty() {
                conflicts_by_direction.push((heading, conflicts));
            }
            constraints.sort_by_key(|item| item.accepted_indices.count_ones());
            PreparedDirection {
                constraints,
                forced_errors,
            }
        })
        .collect();
    PreparedTextures {
        algorithm,
        filters: PreparedFilters {
            directions,
            conflicts_by_direction,
        },
    }
}

fn quarter_turns(degrees: u16) -> Result<u8, String> {
    match degrees {
        0 | 90 | 180 | 270 => Ok((degrees / 90) as u8),
        _ => Err(format!("turn {degrees} must be 0, 90, 180, or 270")),
    }
}

fn vertical_turn(face: Face, turns: u8) -> u8 {
    match face {
        Face::Up => turns,
        Face::Down => (4 - turns) % 4,
        _ => 0,
    }
}

fn compile_face(
    rule: Rule,
    observation: &FaceObservation,
    direction: i32,
) -> Result<Check, String> {
    let heading = (direction / 90) as u8;
    let face = observation.face.rotate_y(heading);
    let turns = (quarter_turns(observation.turn)? + vertical_turn(face, heading)) % 4;
    let accepts = |transform: Transform| {
        transform.turns == turns
            && observation
                .mirror
                .is_none_or(|mirror| mirror == transform.mirror)
    };

    match rule {
        Rule::Optifine => {
            let natural = natural_for_face(&observation.block, face).ok_or_else(|| {
                format!(
                    "no built-in OptiFine Natural Textures setting for '{}' on its {face:?} face",
                    observation.block
                )
            })?;
            let mut accepted = 0;
            for random in 0..8 {
                if accepts(natural_transform(natural, random)) {
                    accepted |= 1 << random;
                }
            }
            Ok(Check::Optifine {
                side: optifine_side(face),
                accepted,
            })
        }
        Rule::Model(algorithm) => {
            let transforms = model_transforms(algorithm, &observation.block, face)?;
            let mut mask = 0;
            for (index, transform) in transforms.into_iter().enumerate() {
                if accepts(transform) {
                    mask |= 1 << index;
                }
            }
            Ok(Check::Model {
                algorithm,
                accepted: mask,
            })
        }
    }
}

fn model_transforms(
    algorithm: TextureAlgorithm,
    block: &str,
    face: Face,
) -> Result<Vec<Transform>, String> {
    if algorithm == TextureAlgorithm::Bedrock {
        return Ok((0..4)
            .map(|turns| Transform {
                turns,
                mirror: false,
            })
            .collect());
    }

    let mut transforms = Vec::with_capacity(16);
    for index in 0..16 {
        let four_way = visible_four_way(algorithm, index);
        let transform = match block {
            "minecraft:netherrack" => Transform {
                turns: netherrack_turn(index, face),
                mirror: false,
            },
            "minecraft:stone"
            | "minecraft:infested_stone"
            | "minecraft:deepslate"
            | "minecraft:infested_deepslate"
            | "minecraft:bedrock"
            | "minecraft:sculk" => Transform {
                turns: vertical_turn(face, (four_way / 2) * 2),
                mirror: four_way & 1 != 0,
            },
            "minecraft:coarse_dirt" => Transform {
                turns: 0,
                mirror: false,
            },
            "minecraft:dirt"
            | "minecraft:rooted_dirt"
            | "minecraft:grass_block"
            | "minecraft:dirt_path"
            | "minecraft:podzol"
            | "minecraft:mycelium"
            | "minecraft:sand"
            | "minecraft:red_sand" => Transform {
                turns: vertical_turn(face, four_way),
                mirror: false,
            },
            id if id.starts_with("minecraft:") && id.ends_with("_concrete_powder") => Transform {
                turns: vertical_turn(face, four_way),
                mirror: false,
            },
            id => {
                return Err(format!(
                    "no built-in face model for '{id}' under {algorithm}"
                ));
            }
        };
        transforms.push(transform);
    }
    Ok(transforms)
}
