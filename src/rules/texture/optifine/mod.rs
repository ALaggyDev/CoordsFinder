//! OptiFine Natural Textures face hash and transform selection.

use std::collections::BTreeMap;

use crate::types::Int3;

use super::faces::{Face, FaceObservation};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Natural {
    Rotate2,
    Rotate4,
    Flip,
    Rotate2Flip,
    Rotate4Flip,
}

/// Resolves the supplied Natural Textures defaults for canonical block models.
/// Log and slab face mappings use the upright models.
fn natural_for_face(block: &str, face: Face) -> Option<Natural> {
    use Natural::{Flip, Rotate2, Rotate2Flip, Rotate4, Rotate4Flip};

    let name = block.strip_prefix("minecraft:")?;
    let up = face == Face::Up;
    let down = face == Face::Down;
    let side = !up && !down;
    let natural = match name {
        "grass_block" if side => Flip,
        "mycelium" | "podzol" if side => Flip,
        "mycelium" | "podzol" if up => Rotate4Flip,
        "grass_path" | "dirt_path" if side => Flip,
        "grass_path" | "dirt_path" if up => Rotate4,
        "farmland" if up => Rotate2Flip,
        "sandstone" if up => Rotate4,
        "sandstone" if down => Rotate4Flip,
        "smooth_stone" => Flip,
        "smooth_stone_slab" if !side => Flip,
        "cactus" if side => Rotate2Flip,
        "birch_log" if side => Flip,
        "oak_log" | "spruce_log" | "birch_log" | "jungle_log" | "acacia_log" | "dark_oak_log" => {
            if side {
                Rotate2Flip
            } else {
                Rotate4Flip
            }
        }
        "end_stone" | "glowstone" => Rotate4,
        "gravel" | "jungle_leaves" | "nether_quartz_ore" | "quartz_ore" => Rotate2,
        "granite" | "diorite" | "andesite" | "oak_leaves" | "spruce_leaves" | "birch_leaves"
        | "dark_oak_leaves" | "acacia_leaves" | "gold_ore" | "iron_ore" | "coal_ore"
        | "diamond_ore" | "redstone_ore" | "lapis_ore" => Rotate2Flip,
        "snow" | "snow_block" | "snow_layer" | "coarse_dirt" | "clay" | "netherrack"
        | "soul_sand" | "redstone_lamp" | "lit_redstone_lamp" | "prismarine" | "obsidian" => {
            Rotate4Flip
        }
        _ => return None,
    };
    Some(natural)
}

fn optifine_side(face: Face) -> usize {
    match face {
        Face::Down => 0,
        Face::Up => 1,
        Face::North => 2,
        Face::South => 3,
        Face::West => 4,
        Face::East => 5,
    }
}

fn natural_transform(natural: Natural, random: u8) -> (u8, bool) {
    let turns = match natural {
        Natural::Rotate2 | Natural::Rotate2Flip => random & 2,
        Natural::Rotate4 | Natural::Rotate4Flip => random & 3,
        Natural::Flip => 0,
    };
    let mirror = matches!(
        natural,
        Natural::Flip | Natural::Rotate2Flip | Natural::Rotate4Flip
    ) && random & 4 != 0;
    (turns, mirror)
}

const fn optifine_hash(mut value: i32) -> i32 {
    value ^= 61 ^ (value >> 16);
    value = value.wrapping_add(value << 3);
    value ^= value >> 4;
    value = value.wrapping_mul(668_265_261);
    value ^ (value >> 15)
}

const SIDE_SEEDS: [i32; 6] = [
    optifine_hash(37),
    optifine_hash(38),
    optifine_hash(39),
    optifine_hash(40),
    optifine_hash(41),
    optifine_hash(42),
];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Check {
    pub(crate) masks: [u8; 6],
    pub(crate) sides: u8,
}

impl Check {
    pub(crate) fn matches(self, pos: Int3) -> bool {
        let mut sides = self.sides;
        while sides != 0 {
            let side = sides.trailing_zeros() as usize;
            sides &= sides - 1;
            let x = optifine_hash(SIDE_SEEDS[side].wrapping_add(pos.x));
            let z = optifine_hash(x.wrapping_add(pos.z));
            let index = optifine_hash(z.wrapping_add(pos.y)) & 7;
            if self.masks[side] & (1 << index) == 0 {
                return false;
            }
        }
        true
    }
}

pub(super) fn compile(
    observations: &[FaceObservation],
    headings: &[i32],
) -> Result<Vec<Vec<(Int3, Check)>>, String> {
    headings.iter().map(|&heading| {
        let mut blocks = BTreeMap::new();
        for (index, observation) in observations.iter().enumerate() {
            let observed = observation.rotate(heading).map_err(|error| format!("faces[{index}]: {error}"))?;
            let natural = natural_for_face(observed.block, observed.face).ok_or_else(|| format!(
                "faces[{index}]: no built-in OptiFine Natural Textures setting for '{}' on its {:?} face",
                observed.block, observed.face
            ))?;
            let side = optifine_side(observed.face);
            let mut mask = 0;
            for random in 0..8 {
                let (turns, mirror) = natural_transform(natural, random);
                if observed.accepts(turns, mirror) {
                    mask |= 1 << random;
                }
            }
            let block = blocks.entry(observed.pos).or_insert(Check { masks: [u8::MAX; 6], sides: 0 });
            if mask != u8::MAX {
                block.sides |= 1 << side;
                block.masks[side] &= mask;
            }
        }
        Ok(blocks.into_iter().collect())
    }).collect()
}
