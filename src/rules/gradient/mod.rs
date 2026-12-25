//! Compiles and evaluates terrain gradient observations.

use serde::Deserialize;

use crate::config::Edition;
use crate::types::Int3;

use super::{HeadingChecks, validate_java_rule};

mod overworld;

pub(crate) const ID: &str = "java/overworld-v3";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Observation {
    pub pos: [i32; 3],
    pub block: String,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Check {
    surface: overworld::Overworld,
    material: overworld::Material,
}

impl Check {
    pub(crate) fn matches(self, position: Int3) -> bool {
        self.surface.matches(position, self.material)
    }
}

pub(crate) fn compile(
    observations: &[Observation],
    edition: Edition,
    rule: Option<&str>,
    seed: Option<i64>,
    headings: &[i32],
) -> Result<HeadingChecks<Check>, String> {
    validate_java_rule(rule, ID, "gradient", !observations.is_empty(), edition)?;
    if observations.is_empty() {
        return Ok(vec![Vec::new(); headings.len()]);
    }

    let seed = seed.ok_or("game.world_seed is required for Java Overworld gradients")?;
    let surface = overworld::Overworld::new(seed);
    let checks = observations
        .iter()
        .enumerate()
        .map(|(index, observation)| {
            let material = overworld::Material::parse(&observation.block)
                .map_err(|error| format!("gradients[{index}]: {error}"))?;
            Ok((Int3::from(observation.pos), Check { surface, material }))
        })
        .collect::<Result<Vec<_>, String>>()?;

    Ok(headings
        .iter()
        .map(|&heading| {
            checks
                .iter()
                .map(|&(position, check)| (position.rotate_y(heading), check))
                .collect()
        })
        .collect())
}
