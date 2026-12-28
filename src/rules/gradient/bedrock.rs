//! Bedrock Edition's seed-independent bedrock thickness at each chunk column.

use std::cell::RefCell;
use std::ops::Range;

use crate::types::Int3;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Surface {
    OverworldFloor,
    NetherFloor,
    NetherCeiling,
}

impl Surface {
    pub(super) fn heights(self, filled: bool) -> Range<i32> {
        match (self, filled) {
            (Self::OverworldFloor, true) => -64..-59,
            (Self::OverworldFloor, false) => -62..-59,
            (Self::NetherFloor, true) => 0..5,
            (Self::NetherFloor, false) => 2..5,
            (Self::NetherCeiling, true) => 123..128,
            (Self::NetherCeiling, false) => 123..127,
        }
    }

    pub(super) fn matches(self, position: Int3, filled: bool) -> bool {
        if !self.heights(filled).contains(&position.y) {
            return false;
        }
        let depth = match self {
            Self::OverworldFloor => position.y + 64,
            Self::NetherFloor => position.y,
            Self::NetherCeiling => 127 - position.y,
        };
        let solid = if depth == 0 || (depth == 1 && self != Self::NetherCeiling) {
            true
        } else {
            depth < i32::from(self.thickness(position.x, position.z))
        };
        solid == filled
    }

    fn thickness(self, x: i32, z: i32) -> u8 {
        let chunk_x = x >> 4;
        let chunk_z = z >> 4;
        let seed = self.chunk_seed(chunk_x, chunk_z);
        let slot = (((chunk_x & 15) << 4) | (chunk_z & 15)) as usize;
        let column = (((x & 15) << 4) | (z & 15)) as usize;
        CHUNKS.with_borrow_mut(|cache| {
            let entry = &mut cache[slot];
            if entry.key != Some((self, seed)) {
                entry.thickness = self.generate_chunk(seed);
                entry.key = Some((self, seed));
            }
            entry.thickness[column]
        })
    }

    fn chunk_seed(self, x: i32, z: i32) -> u32 {
        let [x_multiplier, z_multiplier] = match self {
            Self::OverworldFloor => [341_872_712, 132_899_541],
            // The Nether uses the low words of 341873128712 and 132897987541.
            Self::NetherFloor | Self::NetherCeiling => [0x9939_f508, 0xf156_5bd5],
        };
        (x as u32)
            .wrapping_mul(x_multiplier)
            .wrapping_add((z as u32).wrapping_mul(z_multiplier))
    }

    fn generate_chunk(self, seed: u32) -> [u8; 256] {
        let mut mt = Mt19937::new(seed);
        match self {
            Self::OverworldFloor | Self::NetherFloor => {
                std::array::from_fn(|_| 2 + (mt.next() & 3) as u8)
            }
            Self::NetherCeiling => {
                // The roof follows all 256 floor draws in the same chunk stream.
                for _ in 0..256 {
                    mt.twist();
                }
                std::array::from_fn(|_| 1 + (mt.next() % 5) as u8)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CachedChunk {
    key: Option<(Surface, u32)>,
    thickness: [u8; 256],
}

thread_local! {
    // Nearby observations can cross several chunk boundaries. Each worker
    // retains a bounded 16-by-16 window of recently sampled chunk columns.
    static CHUNKS: RefCell<[CachedChunk; 256]> = const {
        RefCell::new([CachedChunk { key: None, thickness: [0; 256] }; 256])
    };
}

struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for index in 1..state.len() {
            let previous = state[index - 1];
            state[index] = (previous ^ (previous >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(index as u32);
        }
        Self { state, index: 0 }
    }

    fn twist(&mut self) -> u32 {
        let index = self.index;
        let following = self.state[index + 1];
        let joined = (self.state[index] & 0x8000_0000) | (following & 0x7fff_ffff);
        let source = (index + 397) % self.state.len();
        let value =
            self.state[source] ^ (joined >> 1) ^ (0u32.wrapping_sub(joined & 1) & 0x9908_b0df);
        self.state[index] = value;
        self.index += 1;
        value
    }

    fn next(&mut self) -> u32 {
        // Only the first 512 outputs are used, so a second twist pass is never needed.
        let mut value = self.twist();
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }
}
