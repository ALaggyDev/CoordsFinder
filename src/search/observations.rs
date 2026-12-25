//! From screenshot-local observations to per-heading block constraints.

use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::Range;

use crate::config::schema_v2::Document;
use crate::rules::gradient;
use crate::rules::offsets::OffsetCheck;
use crate::rules::texture::constraints::{PreparedDirection, PreparedFilters};
use crate::rules::texture::{faces, get_texture, optifine};
use crate::types::{CompiledRotation, Int3, Match, OffsetInfo, TextureAlgorithm, rotate_xz};

#[derive(Clone, Copy, Debug)]
enum Check {
    Face(faces::Check),
    Offset(OffsetCheck),
    Gradient(gradient::Material),
}

#[derive(Debug)]
struct Block {
    position: Int3,
    checks: Vec<Check>,
}

impl Block {
    fn add(&mut self, check: Check) {
        for existing in &mut self.checks {
            match (existing, check) {
                (Check::Face(faces::Check::Model(mask)), Check::Face(faces::Check::Model(new))) => {
                    *mask &= new;
                    return;
                }
                (
                    Check::Face(faces::Check::Optifine { side, accepted }),
                    Check::Face(faces::Check::Optifine {
                        side: new_side,
                        accepted: new,
                    }),
                ) if *side == new_side => {
                    *accepted &= new;
                    return;
                }
                _ => {}
            }
        }
        self.checks.push(check);
    }
}

#[derive(Debug)]
pub(crate) struct Combined {
    headings: Vec<Vec<Block>>,
    algorithm: TextureAlgorithm,
    gradient: Option<gradient::Overworld>,
}

fn position(pos: [i32; 3], direction: i32) -> Int3 {
    let [x, y, z] = pos;
    let (x, z) = rotate_xz(x, z, direction);
    Int3 { x, y, z }
}

fn offset_observation(observation: &crate::config::schema_v2::OffsetObservation) -> OffsetInfo {
    OffsetInfo {
        position: observation.pos.into(),
        nibbles: [
            observation.codes.x,
            observation.codes.y,
            observation.codes.z,
        ],
        dripstone: matches!(
            observation.block.as_str(),
            "minecraft:pointed_dripstone" | "minecraft:sulfur_spikes"
        ),
    }
}

fn resource_id(id: &str) -> bool {
    fn valid(part: &str, slash: bool) -> bool {
        !part.is_empty()
            && part.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'_' | b'-' | b'.')
                    || (slash && byte == b'/')
            })
    }
    id.split_once(':')
        .is_some_and(|(namespace, path)| valid(namespace, false) && valid(path, true))
}

pub(crate) fn observations(document: &Document) -> Result<Vec<OffsetInfo>, String> {
    let mut names = BTreeMap::new();
    let all = [
        (
            "faces",
            document
                .faces
                .iter()
                .map(|item| (item.pos, item.block.as_str()))
                .collect::<Vec<_>>(),
        ),
        (
            "offsets",
            document
                .offsets
                .iter()
                .map(|item| (item.pos, item.block.as_str()))
                .collect(),
        ),
        (
            "gradients",
            document
                .gradients
                .iter()
                .map(|item| (item.pos, item.block.as_str()))
                .collect(),
        ),
    ];
    for (section, items) in all {
        for (index, (pos, id)) in items.into_iter().enumerate() {
            if !resource_id(id) {
                return Err(format!(
                    "{section}[{index}].block must be a namespaced block identifier"
                ));
            }
            match names.entry(pos) {
                Entry::Occupied(existing) if *existing.get() != id => {
                    return Err(format!(
                        "{section}[{index}] uses '{id}' at {pos:?}, already observed as '{}'",
                        existing.get()
                    ));
                }
                Entry::Vacant(entry) => {
                    entry.insert(id);
                }
                Entry::Occupied(_) => {}
            }
        }
    }
    Ok(document.offsets.iter().map(offset_observation).collect())
}

impl Combined {
    pub(crate) fn compile(
        document: &Document,
        texture: Option<faces::Rule>,
        offsets: &[OffsetInfo],
        gradient: Option<gradient::Overworld>,
        algorithm: TextureAlgorithm,
    ) -> Result<Self, String> {
        let mut headings = Vec::new();
        for &heading in &document.search.headings {
            let mut groups = BTreeMap::new();
            let mut add = |pos, check| {
                let position = position(pos, heading);
                groups
                    .entry(position)
                    .or_insert_with(|| Block {
                        position,
                        checks: Vec::new(),
                    })
                    .add(check);
            };
            for (index, observation) in offsets.iter().enumerate() {
                let check = OffsetCheck::new(observation)
                    .map_err(|error| format!("offsets[{index}]: {error}"))?;
                add(
                    document.offsets[index].pos,
                    Check::Offset(check.rotate(heading)),
                );
            }
            for (index, observation) in document.faces.iter().enumerate() {
                let rule = texture.expect("texture rule validated for face observations");
                let check = faces::compile(rule, observation, heading)
                    .map_err(|error| format!("faces[{index}]: {error}"))?;
                add(observation.pos, Check::Face(check));
            }
            for (index, observation) in document.gradients.iter().enumerate() {
                let material = gradient::Material::parse(&observation.block)
                    .map_err(|error| format!("gradients[{index}]: {error}"))?;
                add(observation.pos, Check::Gradient(material));
            }
            headings.push(groups.into_values().collect());
        }
        Ok(Self {
            headings,
            algorithm,
            gradient,
        })
    }

    pub(crate) fn texture_filters(&self, headings: &[i32]) -> PreparedFilters {
        let mut conflicts_by_direction = Vec::new();
        let directions = self
            .headings
            .iter()
            .zip(headings)
            .map(|(blocks, &heading)| {
                let mut constraints = Vec::new();
                let mut conflicts = Vec::new();
                for block in blocks {
                    let [Check::Face(faces::Check::Model(accepted_indices))] =
                        block.checks.as_slice()
                    else {
                        unreachable!("only weighted texture checks use the texture backend");
                    };
                    let Int3 { x, y, z } = block.position;
                    match accepted_indices {
                        0 => conflicts.push(block.position),
                        0xffff => {}
                        0x000f if self.algorithm == TextureAlgorithm::Bedrock => {}
                        &accepted_indices => constraints.push(CompiledRotation {
                            x,
                            y,
                            z,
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
        PreparedFilters {
            directions,
            conflicts_by_direction,
        }
    }

    fn accepts(&self, block: &Block, origin: Int3) -> bool {
        let pos = origin.wrapping_add(block.position);
        block.checks.iter().all(|check| match *check {
            Check::Face(faces::Check::Model(mask)) => {
                let variant = get_texture(self.algorithm, pos.x, pos.y, pos.z, 16);
                mask & (1 << variant) != 0
            }
            Check::Face(faces::Check::Optifine { side, accepted }) => {
                accepted & (1 << optifine::optifine_index(pos, side)) != 0
            }
            Check::Offset(check) => check.matches(pos),
            Check::Gradient(material) => self
                .gradient
                .expect("validated gradient rule")
                .matches(pos, material),
        })
    }

    pub(crate) fn scan_column(
        &self,
        mut origin: Int3,
        heights: Range<i32>,
        (index, direction): (usize, i32),
        max_errors: i32,
        cancelled: &impl Fn() -> bool,
        emit: &mut dyn FnMut(Match),
    ) {
        for y in heights {
            if cancelled() {
                break;
            }
            origin.y = y;
            let mut mismatches = 0;
            for block in &self.headings[index] {
                if !self.accepts(block, origin) {
                    mismatches += 1;
                    if mismatches > max_errors {
                        break;
                    }
                }
            }
            if mismatches <= max_errors {
                emit(Match {
                    x: origin.x,
                    y,
                    z: origin.z,
                    mismatches,
                    direction,
                });
            }
        }
    }
}
