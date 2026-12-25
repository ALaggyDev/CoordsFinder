//! Compiles visible face transforms into masks over each texture rule's output.

use serde::Deserialize;

use super::TextureAlgorithm;
use crate::config::Edition;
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

    pub(super) fn parse(
        selected: Option<&str>,
        edition: Edition,
        has_observations: bool,
    ) -> Result<Option<Self>, String> {
        let Some(id) = selected else {
            return if has_observations {
                Err("game.texture_rule is required for face observations".to_owned())
            } else {
                Ok(None)
            };
        };
        let rule = Self::IDS
            .iter()
            .find_map(|&(name, rule)| (name == id).then_some(rule))
            .ok_or_else(|| format!("unknown texture rule '{id}'"))?;
        if (rule == Self::Model(TextureAlgorithm::Bedrock)) != (edition == Edition::Bedrock) {
            return Err(format!(
                "texture rule '{id}' is unavailable for {edition} Edition"
            ));
        }
        Ok(Some(rule))
    }
}

pub(super) struct ObservedFace<'a> {
    pub(super) pos: Int3,
    pub(super) block: &'a str,
    pub(super) face: Face,
    turns: u8,
    mirror: Option<bool>,
}

impl FaceObservation {
    pub(super) fn rotate(&self, direction: i32) -> Result<ObservedFace<'_>, String> {
        let heading = (direction / 90) as u8;
        let face = self.face.rotate_y(heading);
        let turns = match self.turn {
            0 | 90 | 180 | 270 => (self.turn / 90) as u8,
            degrees => return Err(format!("turn {degrees} must be 0, 90, 180, or 270")),
        };
        Ok(ObservedFace {
            pos: Int3::from(self.pos).rotate_y(direction),
            block: &self.block,
            face,
            turns: (turns + vertical_turn(face, heading)) % 4,
            mirror: self.mirror,
        })
    }
}

impl ObservedFace<'_> {
    pub(super) fn accepts(&self, turns: u8, mirror: bool) -> bool {
        self.turns == turns && self.mirror.is_none_or(|observed| observed == mirror)
    }
}

pub(super) fn vertical_turn(face: Face, turns: u8) -> u8 {
    match face {
        Face::Up => turns,
        Face::Down => (4 - turns) % 4,
        _ => 0,
    }
}
