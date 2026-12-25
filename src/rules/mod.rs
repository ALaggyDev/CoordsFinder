//! Edition-specific Minecraft observation rules.

use crate::config::Edition;
use crate::types::Int3;

pub(crate) mod gradient;
pub(crate) mod offsets;
mod random;
pub(crate) mod texture;

/// Compiled checks at rotated relative positions, in search heading order.
pub(crate) type HeadingChecks<T> = Vec<Vec<(Int3, T)>>;

fn validate_java_rule(
    selected: Option<&str>,
    supported: &str,
    kind: &str,
    has_observations: bool,
    edition: Edition,
) -> Result<(), String> {
    match selected {
        Some(id) if id != supported || edition != Edition::Java => Err(format!(
            "{kind} rule '{id}' is unavailable for {edition} Edition"
        )),
        None if has_observations => Err(format!(
            "game.{kind}_rule is required for {kind} observations"
        )),
        _ => Ok(()),
    }
}
