//! Java offset rows from the legacy configuration format.

use crate::config::IntRange;
use crate::types::Int3;

use super::{OffsetInfo, merge_columns, validate_world_bounds};

pub(crate) fn parse_row(value: &str) -> Result<OffsetInfo, String> {
    let (position, nibbles) = value
        .split_once('|')
        .ok_or("offset rows must be: x y z | offx offy offz [dripstone]")?;
    let position = position
        .split_whitespace()
        .map(str::parse::<i32>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| "offset positions must fit in signed 32-bit integers")?;
    if position.len() != 3 {
        return Err("offset rows must contain three block coordinates".to_owned());
    }
    let tokens: Vec<_> = nibbles.split_whitespace().collect();
    let dripstone = tokens
        .get(3)
        .is_some_and(|s| s.eq_ignore_ascii_case("dripstone"));
    if tokens.len() != 3 && !(tokens.len() == 4 && dripstone) {
        return Err("expected offx offy offz [dripstone]; use * for an unknown axis".to_owned());
    }
    let mut nibbles = [None; 3];
    for (axis, token) in tokens[..3].iter().enumerate() {
        if *token != "*" {
            nibbles[axis] = Some(
                token
                    .parse::<u8>()
                    .ok()
                    .filter(|n| *n < 16)
                    .ok_or("offset nibbles must be 0..15 or *")?,
            );
        }
    }
    if nibbles.iter().all(Option::is_none) {
        return Err("offset row must constrain at least one axis".to_owned());
    }
    if dripstone && nibbles[1].is_some() {
        return Err("dripstone has no vertical offset; use * for offy".to_owned());
    }
    Ok(OffsetInfo {
        position: Int3 {
            x: position[0],
            y: position[1],
            z: position[2],
        },
        nibbles,
        dripstone,
    })
}

pub(crate) fn validate(
    x: IntRange,
    z: IntRange,
    observations: &[OffsetInfo],
) -> Result<(), String> {
    validate_world_bounds([x.start..x.end, z.start..z.end])?;
    merge_columns(observations)?;
    Ok(())
}
