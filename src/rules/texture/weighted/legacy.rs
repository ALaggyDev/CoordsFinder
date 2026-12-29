//! Semantic filter transformation and compilation into block constraints.

use std::collections::HashMap;

use crate::types::{Int3, rotate_xz};

use super::super::faces::Face;
use super::TextureAlgorithm;
use super::constraints::{CompiledRotation, MAX_FILTER_COUNT, PreparedDirection, PreparedFilters};
use super::models::{netherrack_turn, visible_four_way};

/// How a configured texture observation is interpreted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RotationKind {
    StandardFourWay,
    StandardSide,
    Netherrack(Face),
}

/// One texture observation at an offset from a candidate origin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RotationInfo {
    pub x: i8,
    pub y: i8,
    pub z: i8,
    pub rotation: u8,
    pub kind: RotationKind,
}

impl RotationInfo {
    /// Creates a normalized observation for a four-state face or two-state side.
    pub(crate) fn new(x: i8, y: i8, z: i8, rotation: u8, side: bool) -> Self {
        let kind = if side {
            RotationKind::StandardSide
        } else {
            RotationKind::StandardFourWay
        };
        Self {
            x,
            y,
            z,
            rotation: rotation % if side { 2 } else { 4 },
            kind,
        }
    }

    /// Creates a netherrack face observation.
    pub(crate) fn netherrack(x: i8, y: i8, z: i8, rotation: u8, face: Face) -> Self {
        Self {
            x,
            y,
            z,
            rotation: rotation % 4,
            kind: RotationKind::Netherrack(face),
        }
    }
}

pub(crate) fn parse_row(value: &str) -> Result<RotationInfo, String> {
    let (coordinates, variant) = value
        .split_once('|')
        .ok_or_else(|| "filter rows must be: x y z | variant [side]".to_owned())?;
    let coordinates = coordinates
        .split_whitespace()
        .map(str::parse::<i8>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "filter offsets must fit in int8 range [-128, 127]".to_owned())?;
    if coordinates.len() != 3 {
        return Err("filter rows must contain three coordinates".to_owned());
    }

    let mut variant = variant.split_whitespace();
    let rotation = variant
        .next()
        .ok_or_else(|| "filter row is missing a variant".to_owned())?
        .parse::<u8>()
        .map_err(|_| "filter variant must be a non-negative integer".to_owned())?;
    let marker = variant.next().map(str::to_ascii_lowercase);
    if variant.next().is_some() {
        return Err("unexpected extra token in filter row".to_owned());
    }
    let (side, netherrack_face) = match marker.as_deref() {
        None | Some("normal" | "false" | "0") => (false, None),
        Some("side" | "true" | "1") => (true, None),
        Some("netherrack-up") => (false, Some(Face::Up)),
        Some("netherrack-down") => (false, Some(Face::Down)),
        Some("netherrack-north") => (false, Some(Face::North)),
        Some("netherrack-south") => (false, Some(Face::South)),
        Some("netherrack-east") => (false, Some(Face::East)),
        Some("netherrack-west") => (false, Some(Face::West)),
        Some(marker) => return Err(format!("invalid filter marker '{marker}'")),
    };
    let maximum = if side { 1 } else { 3 };
    if rotation > maximum {
        return Err(format!("variant {rotation} exceeds maximum {maximum}"));
    }
    Ok(match netherrack_face {
        Some(face) => RotationInfo::netherrack(
            coordinates[0],
            coordinates[1],
            coordinates[2],
            rotation,
            face,
        ),
        None => RotationInfo::new(
            coordinates[0],
            coordinates[1],
            coordinates[2],
            rotation,
            side,
        ),
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SelectorFamily {
    Standard,
    Netherrack,
}

fn family(kind: RotationKind) -> SelectorFamily {
    match kind {
        RotationKind::StandardFourWay | RotationKind::StandardSide => SelectorFamily::Standard,
        RotationKind::Netherrack(_) => SelectorFamily::Netherrack,
    }
}

fn acceptance_mask(observation: RotationInfo, algorithm: TextureAlgorithm) -> u16 {
    let mut mask = 0_u16;
    // Bedrock returns a rotation directly, so only indices 0 through 3 exist.
    let index_count = if algorithm == TextureAlgorithm::Bedrock {
        4
    } else {
        16
    };
    for index in 0..index_count {
        let accepted = match observation.kind {
            RotationKind::StandardFourWay => {
                visible_four_way(algorithm, index) == observation.rotation
            }
            RotationKind::StandardSide => {
                visible_four_way(algorithm, index) & 1 == observation.rotation
            }
            RotationKind::Netherrack(face) => netherrack_turn(index, face) == observation.rotation,
        };
        if accepted {
            mask |= 1 << index;
        }
    }
    mask
}

fn rotate_observation(mut observation: RotationInfo, direction: i32) -> RotationInfo {
    let turns = (direction / 90) as u8;
    let (x, z) = rotate_xz(
        i32::from(observation.x),
        i32::from(observation.z),
        direction,
    );
    observation.x = x as i8;
    observation.z = z as i8;
    match observation.kind {
        RotationKind::StandardFourWay => {
            observation.rotation = (observation.rotation + turns) % 4;
        }
        RotationKind::StandardSide => {}
        RotationKind::Netherrack(face) => {
            observation.kind = RotationKind::Netherrack(face.rotate_y(turns));
            observation.rotation = match face {
                Face::Up => (observation.rotation + turns) % 4,
                Face::Down => (observation.rotation + 4 - turns) % 4,
                _ => observation.rotation,
            };
        }
    }
    observation
}

fn compile_direction(
    observations: &[RotationInfo],
    algorithm: TextureAlgorithm,
    direction: i32,
) -> Result<(PreparedDirection, Vec<Int3>), String> {
    let mut groups: HashMap<(i8, i8, i8), (SelectorFamily, u16)> = HashMap::new();
    for &raw in observations {
        let observation = rotate_observation(raw, direction);
        let key = (observation.x, observation.y, observation.z);
        let observation_family = family(observation.kind);
        let mask = acceptance_mask(observation, algorithm);
        match groups.get_mut(&key) {
            Some((existing_family, combined_mask)) => {
                if *existing_family != observation_family {
                    return Err(format!(
                        "block offset ({}, {}, {}) mixes ordinary and netherrack observations",
                        raw.x, raw.y, raw.z
                    ));
                }
                *combined_mask &= mask;
            }
            None => {
                groups.insert(key, (observation_family, mask));
            }
        }
    }

    let mut conflicts = Vec::new();
    let mut constraints = Vec::new();
    for ((x, y, z), (_, accepted_indices)) in groups {
        if accepted_indices == 0 {
            conflicts.push(Int3 {
                x: i32::from(x),
                y: i32::from(y),
                z: i32::from(z),
            });
        } else {
            constraints.push(CompiledRotation {
                x: i32::from(x),
                y: i32::from(y),
                z: i32::from(z),
                accepted_indices,
            });
        }
    }
    constraints.sort_by_key(|item| item.accepted_indices.count_ones());
    conflicts.sort_by_key(|item| (item.x, item.y, item.z));
    Ok((
        PreparedDirection {
            constraints,
            forced_errors: conflicts.len() as i32,
        },
        conflicts,
    ))
}

/// Compiles semantic face observations into one acceptance mask per block.
pub(crate) fn prepare_filters(
    observations: &[RotationInfo],
    algorithm: TextureAlgorithm,
    directions: &[i32],
    error_tolerance: i32,
) -> Result<PreparedFilters, String> {
    if algorithm == TextureAlgorithm::Bedrock
        && observations
            .iter()
            .any(|observation| observation.kind != RotationKind::StandardFourWay)
    {
        return Err("Bedrock supports ordinary four-way filters only; side and netherrack mappings are Java-specific".to_owned());
    }
    for &direction in directions {
        for filter in observations {
            let (x, z) = rotate_xz(i32::from(filter.x), i32::from(filter.z), direction);
            if i8::try_from(x).is_err() || i8::try_from(z).is_err() {
                return Err(format!(
                    "direction {direction} rotates a filter offset outside int8 range"
                ));
            }
        }
    }
    let mut prepared = Vec::with_capacity(directions.len());
    let mut conflicts_by_direction = Vec::new();
    let mut viable_directions = 0;
    for &direction in directions {
        let (compiled, conflicts) = compile_direction(observations, algorithm, direction)?;
        if compiled.forced_errors <= error_tolerance {
            viable_directions += 1;
        }
        if compiled.constraints.len() > MAX_FILTER_COUNT {
            return Err(format!(
                "filter contains more than {MAX_FILTER_COUNT} unique usable block offsets"
            ));
        }
        if !observations.is_empty()
            && compiled.constraints.is_empty()
            && compiled.forced_errors <= error_tolerance
        {
            return Err(
                "filter has no usable block constraints after combining observations".to_owned(),
            );
        }
        if !conflicts.is_empty() {
            conflicts_by_direction.push((direction, conflicts));
        }
        prepared.push(compiled);
    }
    if viable_directions == 0 {
        let details = conflicts_by_direction
            .iter()
            .map(|(direction, offsets)| {
                format!(
                    "direction {direction} has {} forced error(s)",
                    offsets.len()
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "combined observations exceed errorTolerance {error_tolerance} in every requested direction ({details})"
        ));
    }
    Ok(PreparedFilters {
        directions: prepared,
        conflicts_by_direction,
    })
}

#[cfg(test)]
mod tests {
    use super::super::Compiled;
    use super::super::models::NETHERRACK_FACE_ROTATIONS;
    use super::*;
    use crate::rules::texture::get_texture;

    #[test]
    fn bedrock_rejects_java_face_mappings() {
        for observation in [
            RotationInfo::new(0, 0, 0, 0, true),
            RotationInfo::netherrack(0, 0, 0, 0, Face::Up),
        ] {
            assert!(
                prepare_filters(&[observation], TextureAlgorithm::Bedrock, &[0], 0)
                    .unwrap_err()
                    .contains("four-way filters only")
            );
        }
    }

    #[test]
    fn legacy_masks_reproduce_bound_four_sampling() {
        for algorithm in [
            TextureAlgorithm::Vanilla1,
            TextureAlgorithm::Vanilla2,
            TextureAlgorithm::Vanilla3,
            TextureAlgorithm::Sodium1,
            TextureAlgorithm::Sodium2,
            TextureAlgorithm::Bedrock,
        ] {
            for x in -12..=12 {
                for y in -3..=3 {
                    let z = x * 17 - y * 31;
                    let index = get_texture(algorithm, x, y, z, 16);
                    let expected = visible_four_way(algorithm, index);
                    let full = RotationInfo::new(0, 0, 0, expected, false);
                    let side = RotationInfo::new(0, 0, 0, expected & 1, true);
                    assert_ne!(acceptance_mask(full, algorithm) & (1 << index), 0);
                    if algorithm != TextureAlgorithm::Bedrock {
                        assert_ne!(acceptance_mask(side, algorithm) & (1 << index), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn all_netherrack_faces_follow_yaw_direction_rules() {
        let faces = [
            Face::Up,
            Face::Down,
            Face::North,
            Face::South,
            Face::East,
            Face::West,
        ];
        for (index, rotations) in NETHERRACK_FACE_ROTATIONS.iter().enumerate() {
            let x_rotation = index % 4;
            let y_rotation = index / 4;
            for (face_index_value, face) in faces.into_iter().enumerate() {
                let rotation = rotations[face_index_value];
                for turns in 0..4_usize {
                    let observation = RotationInfo::netherrack(0, 0, 0, rotation, face);
                    let rotated = rotate_observation(observation, (turns * 90) as i32);
                    let rotated_index = ((y_rotation + turns) % 4) * 4 + x_rotation;
                    assert_ne!(
                        acceptance_mask(rotated, TextureAlgorithm::Vanilla3) & (1 << rotated_index),
                        0,
                        "index={index}, face={face:?}, turns={turns}"
                    );
                }
            }
        }
    }

    #[test]
    fn combines_correlated_netherrack_faces() {
        let observations = [
            RotationInfo::netherrack(0, 0, 0, 1, Face::Up),
            RotationInfo::netherrack(0, 0, 0, 3, Face::North),
            RotationInfo::netherrack(0, 0, 0, 2, Face::East),
        ];
        let prepared = prepare_filters(&observations, TextureAlgorithm::Vanilla3, &[0], 0).unwrap();
        assert_eq!(prepared.directions[0].constraints.len(), 1);
        assert_eq!(
            prepared.directions[0].constraints[0].accepted_indices,
            1 << 5
        );
    }

    #[test]
    fn removes_recoverable_forced_errors() {
        let observations = [
            RotationInfo::netherrack(0, 0, 0, 0, Face::Up),
            RotationInfo::netherrack(0, 0, 0, 1, Face::Up),
            RotationInfo::new(1, 0, 0, 2, false),
        ];
        let prepared = prepare_filters(&observations, TextureAlgorithm::Vanilla3, &[0], 1).unwrap();
        assert_eq!(prepared.directions[0].forced_errors, 1);
        assert_eq!(prepared.directions[0].constraints.len(), 1);
        assert!(
            Compiled::from_prepared(prepared, TextureAlgorithm::Vanilla3, &[0])
                .warning(&[0])
                .is_some()
        );
        assert!(prepare_filters(&observations, TextureAlgorithm::Vanilla3, &[0], 0).is_err());
    }

    #[test]
    fn keeps_viable_directions_when_grouped_faces_rule_one_out() {
        let observations = [
            RotationInfo::new(0, 0, 0, 0, false),
            RotationInfo::new(0, 0, 0, 0, true),
        ];
        let prepared =
            prepare_filters(&observations, TextureAlgorithm::Vanilla1, &[0, 90], 0).unwrap();
        assert_eq!(prepared.directions[0].forced_errors, 0);
        assert_eq!(prepared.directions[1].forced_errors, 1);
        assert!(
            Compiled::from_prepared(prepared, TextureAlgorithm::Vanilla1, &[0, 90])
                .warning(&[0, 90])
                .is_some()
        );
    }

    #[test]
    fn rejects_mixed_selector_families_at_one_block() {
        let observations = [
            RotationInfo::new(0, 0, 0, 0, false),
            RotationInfo::netherrack(0, 0, 0, 0, Face::Up),
        ];
        assert!(
            prepare_filters(&observations, TextureAlgorithm::Vanilla3, &[0], 0)
                .unwrap_err()
                .contains("mixes ordinary and netherrack")
        );
    }

    #[test]
    fn rotates_netherrack_faces_and_rotations() {
        let observations = [
            RotationInfo::netherrack(2, 0, -3, 0, Face::Up),
            RotationInfo::netherrack(2, 0, -3, 0, Face::Down),
            RotationInfo::netherrack(2, 0, -3, 0, Face::North),
        ];
        let (prepared, _) =
            compile_direction(&observations, TextureAlgorithm::Vanilla3, 90).unwrap();
        assert_eq!(prepared.constraints.len(), 1);
        // These transformed faces are jointly satisfied by model index 4.
        assert_ne!(prepared.constraints[0].accepted_indices & (1 << 4), 0);
        assert_eq!(
            (prepared.constraints[0].x, prepared.constraints[0].z),
            (3, 2)
        );
    }
}
