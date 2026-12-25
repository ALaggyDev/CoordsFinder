//! OptiFine Natural Textures face hash and transform selection.

use crate::types::{Face, Int3};

use super::faces::Transform;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Natural {
    Rotate2,
    Rotate4,
    Flip,
    Rotate2Flip,
    Rotate4Flip,
}

/// Resolves the supplied Natural Textures defaults for canonical block models.
/// Log and slab face mappings use the upright models.
pub(super) fn natural_for_face(block: &str, face: Face) -> Option<Natural> {
    use Natural::{Flip, Rotate2, Rotate2Flip, Rotate4, Rotate4Flip};

    let name = block.strip_prefix("minecraft:")?;
    let side = !matches!(face, Face::Up | Face::Down);
    let natural = match name {
        "grass_block" if side => Flip,
        "mycelium" | "podzol" if side => Flip,
        "mycelium" | "podzol" if face == Face::Up => Rotate4Flip,
        "grass_path" | "dirt_path" if side => Flip,
        "grass_path" | "dirt_path" if face == Face::Up => Rotate4,
        "farmland" if face == Face::Up => Rotate2Flip,
        "sandstone" if face == Face::Up => Rotate4,
        "sandstone" if face == Face::Down => Rotate4Flip,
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

pub(super) fn optifine_side(face: Face) -> i32 {
    match face {
        Face::Down => 0,
        Face::Up => 1,
        Face::North => 2,
        Face::South => 3,
        Face::West => 4,
        Face::East => 5,
    }
}

pub(super) fn natural_transform(natural: Natural, random: u8) -> Transform {
    let turns = match natural {
        Natural::Rotate2 | Natural::Rotate2Flip => random & 2,
        Natural::Rotate4 | Natural::Rotate4Flip => random & 3,
        Natural::Flip => 0,
    };
    let mirror = matches!(
        natural,
        Natural::Flip | Natural::Rotate2Flip | Natural::Rotate4Flip
    ) && random & 4 != 0;
    Transform { turns, mirror }
}

fn optifine_hash(mut value: i32) -> i32 {
    value ^= 61 ^ (value >> 16);
    value = value.wrapping_add(value << 3);
    value ^= value >> 4;
    value = value.wrapping_mul(668_265_261);
    value ^ (value >> 15)
}

pub(crate) fn optifine_index(position: Int3, side: i32) -> u8 {
    let mut random = optifine_hash(side + 37);
    for axis in [position.x, position.z, position.y] {
        random = optifine_hash(random.wrapping_add(axis));
    }
    (random & 7) as u8
}
