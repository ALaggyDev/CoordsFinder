//! Compiles weighted model masks for Vanilla, Sodium, and Bedrock.

use std::collections::BTreeMap;

use crate::config::{SearchSettings, legacy::LegacyConfig};
use crate::rules::offsets::lifting::LiftingPlan;
use crate::types::Int3;

use self::constraints::{CompiledRotation, PreparedDirection, PreparedFilters};
use super::{Check, faces::FaceObservation};

mod constraints;
mod cpu;
pub(crate) mod gpu;
pub(crate) mod legacy;
mod models;
mod sampler;

pub(crate) use sampler::{TextureAlgorithm, get_texture};

pub(crate) struct Compiled {
    algorithm: TextureAlgorithm,
    masks: Vec<Vec<(Int3, u16)>>,
}

pub(super) fn compile(
    observations: &[FaceObservation],
    headings: &[i32],
    algorithm: TextureAlgorithm,
) -> Result<Compiled, String> {
    let masks = headings
        .iter()
        .map(|&heading| {
            let mut masks = BTreeMap::new();
            for (index, observation) in observations.iter().enumerate() {
                let (pos, mask) = observation
                    .rotate(heading)
                    .and_then(|face| Ok((face.pos, models::observed_mask(algorithm, &face)?)))
                    .map_err(|error| format!("faces[{index}]: {error}"))?;
                masks
                    .entry(pos)
                    .and_modify(|current| *current &= mask)
                    .or_insert(mask);
            }
            Ok(masks.into_iter().collect())
        })
        .collect::<Result<Vec<Vec<(Int3, u16)>>, String>>()?;
    Ok(Compiled { algorithm, masks })
}

impl Compiled {
    pub(super) fn into_checks(self) -> Vec<Vec<(Int3, Check)>> {
        let algorithm = self.algorithm;
        self.masks
            .into_iter()
            .map(|checks| {
                checks
                    .into_iter()
                    .map(|(pos, accepted)| {
                        (
                            pos,
                            Check::Weighted {
                                algorithm,
                                accepted,
                            },
                        )
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn into_search(self, settings: &SearchSettings) -> Search {
        let full_mask = if self.algorithm == TextureAlgorithm::Bedrock {
            0xf
        } else {
            u16::MAX
        };
        let mut conflicts_by_direction = Vec::new();
        let directions = settings
            .headings
            .iter()
            .zip(self.masks)
            .map(|(&heading, masks)| {
                let mut constraints = Vec::new();
                let mut conflicts = Vec::new();
                for (pos, accepted_indices) in masks {
                    match accepted_indices {
                        0 => conflicts.push(pos),
                        mask if mask == full_mask => {}
                        _ => constraints.push(CompiledRotation {
                            x: pos.x,
                            y: pos.y,
                            z: pos.z,
                            accepted_indices,
                        }),
                    }
                }
                let forced_errors = conflicts.len() as i32;
                if !conflicts.is_empty() {
                    conflicts_by_direction.push((heading, conflicts));
                }
                constraints.sort_by_key(|item| item.accepted_indices.count_ones());
                PreparedDirection {
                    constraints,
                    forced_errors,
                }
            })
            .collect();
        Search {
            algorithm: self.algorithm,
            filters: PreparedFilters {
                directions,
                conflicts_by_direction,
            },
            max_errors: settings.max_errors,
            lifting: None,
        }
    }
}

pub(crate) struct Search {
    algorithm: TextureAlgorithm,
    pub(super) filters: PreparedFilters,
    max_errors: i32,
    pub(super) lifting: Option<LiftingPlan>,
}

impl Search {
    pub(super) fn legacy(settings: &SearchSettings, config: &LegacyConfig) -> Result<Self, String> {
        let filters = legacy::prepare_filters(
            &config.filter,
            config.algorithm,
            &config.directions,
            config.error_tolerance,
        )?;
        // Legacy offsets are exact, even when the texture masks have an error budget.
        let lifting = if config.offsets.is_empty() {
            None
        } else {
            Some(LiftingPlan::new(settings, &config.offsets)?)
        };
        Ok(Self {
            algorithm: config.algorithm,
            filters,
            max_errors: settings.max_errors,
            lifting,
        })
    }
}
