//! Model index to visible face orientation for Minecraft's weighted models.

use super::super::faces::{Face, ObservedFace, vertical_turn};
use super::TextureAlgorithm;

/// Netherrack's visible raw-PNG rotations for model indices 0 through 15.
/// Face order is up, down, north, south, east, west.
pub(super) const NETHERRACK_FACE_ROTATIONS: [[u8; 6]; 16] = [
    [0, 0, 0, 0, 0, 0],
    [0, 2, 2, 0, 1, 3],
    [0, 0, 2, 2, 2, 2],
    [2, 0, 2, 0, 3, 1],
    [1, 3, 0, 0, 0, 0],
    [1, 1, 3, 1, 2, 0],
    [1, 3, 2, 2, 2, 2],
    [3, 3, 1, 3, 2, 0],
    [2, 2, 0, 0, 0, 0],
    [2, 0, 0, 2, 3, 1],
    [2, 2, 2, 2, 2, 2],
    [0, 2, 0, 2, 1, 3],
    [3, 1, 0, 0, 0, 0],
    [3, 3, 1, 3, 0, 2],
    [3, 1, 2, 2, 2, 2],
    [1, 1, 3, 1, 0, 2],
];

pub(crate) fn netherrack_turn(index: u8, face: Face) -> u8 {
    NETHERRACK_FACE_ROTATIONS[index as usize][face_index(face)]
}

fn face_index(face: Face) -> usize {
    match face {
        Face::Up => 0,
        Face::Down => 1,
        Face::North => 2,
        Face::South => 3,
        Face::East => 4,
        Face::West => 5,
    }
}

pub(crate) fn visible_four_way(algorithm: TextureAlgorithm, index: u8) -> u8 {
    match algorithm {
        TextureAlgorithm::Vanilla3 => index >> 2,
        // Bedrock renders raw rotation IDs 2 and 3 as 270 and 180 degrees.
        TextureAlgorithm::Bedrock => (index & 3) ^ ((index & 3) >> 1),
        _ => index & 3,
    }
}

pub(super) fn observed_mask(
    algorithm: TextureAlgorithm,
    observed: &ObservedFace<'_>,
) -> Result<u16, String> {
    let face = observed.face;
    if algorithm == TextureAlgorithm::Bedrock {
        return Ok(matching_indices(observed, 4, |index| {
            (visible_four_way(algorithm, index), false)
        }));
    }
    let four_way = |index| visible_four_way(algorithm, index);
    let mask = match observed.block {
        "minecraft:netherrack" => {
            matching_indices(observed, 16, |index| (netherrack_turn(index, face), false))
        }
        "minecraft:stone"
        | "minecraft:infested_stone"
        | "minecraft:deepslate"
        | "minecraft:infested_deepslate"
        | "minecraft:bedrock"
        | "minecraft:sculk" => matching_indices(observed, 16, |index| {
            let variant = four_way(index);
            (vertical_turn(face, variant & 2), variant & 1 != 0)
        }),
        "minecraft:coarse_dirt" => {
            if observed.accepts(0, false) {
                u16::MAX
            } else {
                0
            }
        }
        "minecraft:dirt"
        | "minecraft:rooted_dirt"
        | "minecraft:grass_block"
        | "minecraft:dirt_path"
        | "minecraft:podzol"
        | "minecraft:mycelium"
        | "minecraft:sand"
        | "minecraft:red_sand" => matching_indices(observed, 16, |index| {
            (vertical_turn(face, four_way(index)), false)
        }),
        id if id.starts_with("minecraft:") && id.ends_with("_concrete_powder") => {
            matching_indices(observed, 16, |index| {
                (vertical_turn(face, four_way(index)), false)
            })
        }
        id => {
            return Err(format!(
                "no built-in face model for '{id}' under {algorithm}"
            ));
        }
    };
    Ok(mask)
}

fn matching_indices(
    observed: &ObservedFace<'_>,
    variants: u8,
    transform: impl Fn(u8) -> (u8, bool),
) -> u16 {
    (0..variants).fold(0, |mask, index| {
        let (turns, mirror) = transform(index);
        mask | (u16::from(observed.accepts(turns, mirror)) << index)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bedrock_raw_rotation_ids_map_to_clockwise_turns() {
        assert_eq!(
            [0, 1, 2, 3].map(|index| visible_four_way(TextureAlgorithm::Bedrock, index)),
            [0, 1, 3, 2]
        );
    }
}
