//! Compiles texture observations into checks.

use crate::config::{Edition, legacy::LegacyConfig};
use crate::types::Int3;

pub(crate) mod faces;
mod weighted;

pub(crate) use faces::Rule;
#[cfg(test)]
pub(crate) use weighted::visible_four_way;
pub(crate) use weighted::{TextureAlgorithm, get_texture, legacy, sampler};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Check {
    pub(crate) algorithm: TextureAlgorithm,
    pub(crate) accepted: u16,
}

impl Check {
    pub(crate) fn matches(self, pos: Int3) -> bool {
        self.accepted & (1 << get_texture(self.algorithm, pos.x, pos.y, pos.z, 16)) != 0
    }
}

pub(crate) fn compile(
    observations: &[faces::FaceObservation],
    edition: Edition,
    selected: Option<&str>,
    headings: &[i32],
) -> Result<Option<weighted::Compiled>, String> {
    let rule = Rule::parse(selected, edition, !observations.is_empty())?;
    if observations.is_empty() {
        return Ok(None);
    }
    let Rule::Model(algorithm) = rule.expect("face observations require a validated rule");
    weighted::compile(observations, headings, algorithm).map(Some)
}

/// Compiles numeric legacy texture rows into the shared weighted representation.
pub(crate) fn compile_legacy(config: &LegacyConfig) -> Result<Option<weighted::Compiled>, String> {
    if config.filter.is_empty() {
        return Ok(None);
    }
    let prepared = weighted::legacy::prepare_filters(
        &config.filter,
        config.algorithm,
        &config.directions,
        config.error_tolerance,
    )?;
    Ok(Some(weighted::Compiled::from_prepared(
        prepared,
        config.algorithm,
        &config.directions,
    )))
}
