//! Compiles texture observations into checks.

use crate::config::{Edition, legacy::LegacyConfig};
use crate::types::Int3;

pub(crate) mod faces;
pub(crate) mod optifine;
mod weighted;

pub(crate) use faces::Rule;
#[cfg(test)]
pub(crate) use weighted::visible_four_way;
pub(crate) use weighted::{TextureAlgorithm, get_texture, legacy};

pub(crate) enum Compiled {
    Weighted(weighted::Compiled),
    Optifine(Vec<Vec<(Int3, optifine::Check)>>),
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Check {
    Weighted {
        algorithm: TextureAlgorithm,
        accepted: u16,
    },
    Optifine(optifine::Check),
}

impl Check {
    pub(crate) fn matches(self, pos: Int3) -> bool {
        match self {
            Self::Weighted {
                algorithm,
                accepted,
            } => accepted & (1 << get_texture(algorithm, pos.x, pos.y, pos.z, 16)) != 0,
            Self::Optifine(check) => check.matches(pos),
        }
    }
}

pub(crate) fn compile(
    observations: &[faces::FaceObservation],
    edition: Edition,
    selected: Option<&str>,
    headings: &[i32],
) -> Result<Option<Compiled>, String> {
    let rule = Rule::parse(selected, edition, !observations.is_empty())?;
    if observations.is_empty() {
        return Ok(None);
    }
    match rule.expect("face observations require a validated rule") {
        Rule::Model(algorithm) => {
            weighted::compile(observations, headings, algorithm).map(Compiled::Weighted)
        }
        Rule::Optifine => optifine::compile(observations, headings).map(Compiled::Optifine),
    }
    .map(Some)
}

impl Compiled {
    pub(crate) fn warning(&self, headings: &[i32]) -> Option<String> {
        match self {
            Self::Weighted(compiled) => compiled.warning(headings),
            Self::Optifine(_) => None,
        }
    }

    pub(crate) fn into_checks(self) -> Vec<Vec<(Int3, Check)>> {
        match self {
            Self::Weighted(compiled) => compiled.into_checks(),
            Self::Optifine(headings) => headings
                .into_iter()
                .map(|checks| {
                    checks
                        .into_iter()
                        .map(|(pos, check)| (pos, Check::Optifine(check)))
                        .collect()
                })
                .collect(),
        }
    }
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
                        Check::Weighted {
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
                        Check::Weighted {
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
