//! Compiles weighted model masks for Vanilla, Sodium, and Bedrock.

use std::collections::BTreeMap;

use crate::types::Int3;

use super::Check;
use super::faces::FaceObservation;
use constraints::PreparedFilters;

pub(crate) mod constraints;
pub(crate) mod legacy;
mod models;
pub(crate) mod sampler;

#[cfg(test)]
pub(crate) use models::visible_four_way;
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
    /// Builds compiled masks from legacy prepared filters, keeping forced conflicts as zero masks.
    pub(crate) fn from_prepared(
        prepared: PreparedFilters,
        algorithm: TextureAlgorithm,
        headings: &[i32],
    ) -> Self {
        let PreparedFilters {
            directions,
            conflicts_by_direction,
        } = prepared;
        let masks = headings
            .iter()
            .copied()
            .zip(directions)
            .map(|(heading, direction)| {
                let mut masks: Vec<(Int3, u16)> = direction
                    .constraints
                    .into_iter()
                    .map(|constraint| {
                        (
                            Int3 {
                                x: constraint.x,
                                y: constraint.y,
                                z: constraint.z,
                            },
                            constraint.accepted_indices,
                        )
                    })
                    .collect();
                if let Some((_, conflicts)) = conflicts_by_direction
                    .iter()
                    .find(|(direction, _)| *direction == heading)
                {
                    masks.extend(conflicts.iter().map(|&pos| (pos, 0)));
                }
                masks
            })
            .collect();
        Self { algorithm, masks }
    }

    pub(crate) fn warning(&self, headings: &[i32]) -> Option<String> {
        let conflicts_by_direction: Vec<_> = headings
            .iter()
            .zip(&self.masks)
            .filter_map(|(&heading, masks)| {
                let conflicts: Vec<_> = masks
                    .iter()
                    .filter(|(_, accepted)| *accepted == 0)
                    .map(|(pos, _)| *pos)
                    .collect();
                (!conflicts.is_empty()).then_some((heading, conflicts))
            })
            .collect();
        if conflicts_by_direction.is_empty() {
            return None;
        }
        let details = conflicts_by_direction
            .iter()
            .map(|(direction, offsets)| {
                let offsets = offsets
                    .iter()
                    .map(|offset| format!("({}, {}, {})", offset.x, offset.y, offset.z))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("direction {direction}: {offsets}")
            })
            .collect::<Vec<_>>()
            .join("; ");
        Some(format!(
            "combined observations create forced block errors ({details})"
        ))
    }

    pub(crate) fn into_checks(self) -> Vec<Vec<(Int3, Check)>> {
        let algorithm = self.algorithm;
        self.masks
            .into_iter()
            .map(|checks| {
                checks
                    .into_iter()
                    .map(|(pos, accepted)| {
                        (
                            pos,
                            Check {
                                algorithm,
                                accepted,
                            },
                        )
                    })
                    .collect()
            })
            .collect()
    }
}
