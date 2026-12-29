//! Positional rolls for Java Nether gradients using the legacy 48-bit LCG.

use crate::rules::random::coord_seed;
use crate::types::Int3;

const MULTIPLIER: u64 = 0x5deece66d;
const ADDEND: u64 = 11;
const MASK: u64 = (1 << 48) - 1;

// Java String.hashCode() values for minecraft:bedrock_floor and minecraft:bedrock_roof.
pub(super) const BEDROCK_FLOOR: u32 = 0x79bd6ae6;
pub(super) const BEDROCK_ROOF: u32 = 0x1476f6ba;

/// Precomputes the positional LCG state before coordinate mixing.
pub(super) fn state(world_seed: i64, hash: u32) -> u64 {
    let mut root = JavaRand::new(world_seed);
    let positional = root.fork_positional();
    let mut hashed = JavaRand::new(positional ^ i64::from(hash as i32));
    let seed = hashed.fork_positional();
    ((seed as u64) ^ MULTIPLIER) & MASK
}

/// Returns the 24-bit integer roll at a world position.
pub(super) fn roll(state: u64, pos: Int3) -> u32 {
    let coord = coord_seed(pos.x, pos.y, pos.z) as u64;
    let state = ((state ^ coord) & MASK)
        .wrapping_mul(MULTIPLIER)
        .wrapping_add(ADDEND)
        & MASK;
    (state >> 24) as u32
}

struct JavaRand {
    state: u64,
}

impl JavaRand {
    fn new(seed: i64) -> Self {
        Self {
            state: ((seed as u64) ^ MULTIPLIER) & MASK,
        }
    }

    fn next_bits(&mut self, bits: u32) -> u32 {
        self.state = self.state.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND) & MASK;
        (self.state >> (48 - bits)) as u32
    }

    fn next_long(&mut self) -> i64 {
        let upper = self.next_bits(32) as i32 as i64;
        let lower = self.next_bits(32) as i32 as i64;
        upper.wrapping_shl(32).wrapping_add(lower)
    }

    fn fork_positional(&mut self) -> i64 {
        self.next_long()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_rolls_match_reference_vectors() {
        let floor = state(12345, BEDROCK_FLOOR);
        let roof = state(12345, BEDROCK_ROOF);
        for (pos, floor_roll, roof_roll) in [
            ([0, 0, 0], 12_558_022, 11_875_870),
            ([1, 0, 0], 6_136_490, 13_966_807),
            ([0, 1, 0], 11_988_414, 12_833_234),
            ([0, 0, 1], 4_752_294, 2_200_226),
            ([-1, 2, -3], 8_914_521, 9_481_430),
        ] {
            let position = Int3::from(pos);
            assert_eq!(roll(floor, position), floor_roll);
            assert_eq!(roll(roof, position), roof_roll);
        }
    }
}
