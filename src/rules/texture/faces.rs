//! Compiles visible face transforms into masks over each texture rule's output.

use super::models::{netherrack_turn, visible_four_way};
use super::optifine::{natural_for_face, natural_transform, optifine_side};
use crate::types::{Face, TextureAlgorithm};
use serde::Deserialize;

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

    pub(crate) fn parse(id: &str) -> Result<Self, String> {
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
    Model(u16),
    Optifine { side: i32, accepted: u8 },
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

pub(crate) fn compile(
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
            Ok(Check::Model(mask))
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
