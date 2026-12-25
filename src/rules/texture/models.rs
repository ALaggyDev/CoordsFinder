//! Model index to visible face orientation for Minecraft's weighted models.

use crate::types::{Face, TextureAlgorithm};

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
        _ => index & 3,
    }
}
