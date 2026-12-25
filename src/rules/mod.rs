//! Edition-specific Minecraft observation rules.

use crate::config::Edition;

pub(crate) mod gradient;
pub(crate) mod offsets;
mod random;
pub(crate) mod texture;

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
