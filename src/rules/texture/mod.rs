//! Compiles texture observations into checks.

use crate::config::{Edition, legacy::LegacyConfig};
use crate::types::Int3;

pub(crate) mod faces;
mod weighted;

pub(crate) use faces::Rule;
#[cfg(test)]
pub(crate) use weighted::visible_four_way;
pub(crate) use weighted::{TextureAlgorithm, get_texture, legacy};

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

/// Compiles numeric legacy texture rows into the shared check representation.
pub(crate) fn compile_legacy(
    config: &LegacyConfig,
) -> Result<(Vec<Vec<(Int3, Check)>>, Option<String>), String> {
    let prepared = weighted::legacy::prepare_filters(
        &config.filter,
        config.algorithm,
        &config.directions,
        config.error_tolerance,
    )?;
    let warning = prepared.warning();
    let weighted::constraints::PreparedFilters {
        directions,
        conflicts_by_direction,
    } = prepared;
    let algorithm = config.algorithm;
    let checks = directions
        .into_iter()
        .enumerate()
        .map(|(index, direction)| {
            let heading = config.directions[index];
            let mut tests: Vec<(Int3, Check)> = direction
                .constraints
                .into_iter()
                .map(|constraint| {
                    (
                        Int3 {
                            x: constraint.x,
                            y: constraint.y,
                            z: constraint.z,
                        },
                        Check {
                            algorithm,
                            accepted: constraint.accepted_indices,
                        },
                    )
                })
                .collect();
            if let Some((_, conflicts)) = conflicts_by_direction
                .iter()
                .find(|(direction, _)| *direction == heading)
            {
                tests.extend(conflicts.iter().map(|&pos| {
                    (
                        pos,
                        Check {
                            algorithm,
                            accepted: 0,
                        },
                    )
                }));
            }
            tests
        })
        .collect();
    Ok((checks, warning))
}
