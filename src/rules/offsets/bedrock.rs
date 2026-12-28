//! Position-based model offsets in Minecraft Bedrock 26.71.

use crate::rules::random::stafford_mix13;
use crate::types::Int3;

const GOLDEN_RATIO: u64 = 0x9e3779b97f4a7c15;
const SILVER_RATIO: u64 = 0x6a09e667f3bcc909;

pub(super) fn matches(position: Int3, masks: [u16; 3]) -> bool {
    let [mut low, mut high] = state(position.x, position.z);
    for (axis, mask) in masks.into_iter().enumerate() {
        // A 16-step axis uses floor(nextFloat * 16), i.e. the top four bits.
        let code = low.wrapping_add(high).rotate_left(17).wrapping_add(low) >> 60;
        if (mask >> code) & 1 == 0 {
            return false;
        }
        if axis != 2 {
            // The third draw belongs to Z even when the Y displacement is fixed.
            let mixed = low ^ high;
            low = low.rotate_left(49) ^ mixed ^ (mixed << 21);
            high = mixed.rotate_left(28);
        }
    }
    true
}

fn state(x: i32, z: i32) -> [u64; 2] {
    // Both coordinate products use the full 64-bit width.
    let key = (i64::from(x) * 3_129_871) ^ (i64::from(z) * 116_129_781);
    let hash = key.wrapping_mul(key.wrapping_mul(42_317_861).wrapping_add(11));
    let seed = (hash >> 16) as i32;
    let low = (i64::from(seed) as u64) ^ SILVER_RATIO;
    let state = [
        stafford_mix13(low),
        stafford_mix13(low.wrapping_add(GOLDEN_RATIO)),
    ];
    if state == [0, 0] {
        [GOLDEN_RATIO, SILVER_RATIO]
    } else {
        state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bedrock_offsets_use_three_draws_and_signed_seed() {
        let vectors = [
            ((0, 0), [2, 12, 4]),
            ((100, 40), [5, 8, 5]),
            ((-1, 1), [12, 15, 12]),
            ((30_000_000, -30_000_000), [7, 13, 11]),
        ];
        for ((x, z), codes) in vectors {
            let masks = codes.map(|code| 1 << code);
            for y in [-64, 0, 120] {
                let position = Int3 { x, y, z };
                assert!(matches(position, masks));
                assert!(matches(position, [masks[0], u16::MAX, masks[2]]));
                assert!(!matches(position, [masks[0], u16::MAX, !masks[2]]));
            }
        }
    }
}
