//! Positional random rolls for Overworld gradients.
//!
//! Java's Overworld gradients and Bedrock's depth-based deepslate transition
//! use the same xoroshiro positional RNG, differing only in their string salt.

use crate::rules::random::{coord_seed, stafford_mix13};
use crate::types::Int3;

const GOLDEN_RATIO: u64 = 0x9e3779b97f4a7c15;
const SILVER_RATIO: u64 = 0x6a09e667f3bcc909;

// Big-endian MD5 words for minecraft:bedrock_floor and minecraft:deepslate.
pub(super) const BEDROCK_SALT: [u64; 2] = [0xbbf7928b7bf1d285, 0xc4dc7cf90e1b3b94];
pub(super) const DEEPSLATE_SALT: [u64; 2] = [0x907ddbc8bae95dcf, 0xcfada31a09f26a63];
// Bedrock names its depth-based layer "minecraft:depth_based_layer".
pub(super) const BEDROCK_DEEPSLATE_SALT: [u64; 2] = [0xf7ab2eecfc5e218c, 0xb2d3e1ba8e823528];

pub(super) fn state(world_seed: i64, salt: [u64; 2]) -> [u64; 2] {
    let low = world_seed as u64 ^ SILVER_RATIO;
    let [low, high] = fork(
        stafford_mix13(low),
        stafford_mix13(low.wrapping_add(GOLDEN_RATIO)),
    );
    fork(low ^ salt[0], high ^ salt[1])
}

pub(super) fn roll([low, high]: [u64; 2], pos: Int3) -> u32 {
    let [low, high] = nonzero([low ^ coord_seed(pos.x, pos.y, pos.z) as u64, high]);
    (output(low, high) >> 40) as u32
}

fn nonzero([low, high]: [u64; 2]) -> [u64; 2] {
    if low | high == 0 {
        [GOLDEN_RATIO, SILVER_RATIO]
    } else {
        [low, high]
    }
}

fn output(low: u64, high: u64) -> u64 {
    low.wrapping_add(high).rotate_left(17).wrapping_add(low)
}

fn fork(low: u64, high: u64) -> [u64; 2] {
    let [low, high] = nonzero([low, high]);
    let mixed = high ^ low;
    [
        output(low, high),
        output(
            low.rotate_left(49) ^ mixed ^ (mixed << 21),
            mixed.rotate_left(28),
        ),
    ]
}
