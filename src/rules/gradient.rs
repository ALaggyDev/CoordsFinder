//! Positional surface gradients for the modern Java Overworld.

use super::random::{coord_seed, stafford_mix13};
use crate::types::Int3;

pub(crate) const ID: &str = "java/overworld-v3";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Material {
    Bedrock,
    Deepslate,
    Stone,
}

impl Material {
    pub(crate) fn parse(block: &str) -> Result<Self, String> {
        match block {
            "minecraft:bedrock" => Ok(Self::Bedrock),
            "minecraft:deepslate" => Ok(Self::Deepslate),
            "minecraft:stone" => Ok(Self::Stone),
            _ => Err(format!(
                "'{block}' is outside the {ID} material set (bedrock, deepslate, stone)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Xoroshiro {
    low: u64,
    high: u64,
}

impl Xoroshiro {
    fn from_words(low: u64, high: u64) -> Self {
        if low == 0 && high == 0 {
            Self {
                low: 0x9e3779b97f4a7c15,
                high: 0x6a09e667f3bcc909,
            }
        } else {
            Self { low, high }
        }
    }

    fn next(&mut self) -> u64 {
        let result = self
            .low
            .wrapping_add(self.high)
            .rotate_left(17)
            .wrapping_add(self.low);
        self.high ^= self.low;
        self.low = self.low.rotate_left(49) ^ self.high ^ (self.high << 21);
        self.high = self.high.rotate_left(28);
        result
    }

    fn fork_positional(mut self) -> Self {
        Self {
            low: self.next(),
            high: self.next(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Overworld {
    bedrock: Xoroshiro,
    deepslate: Xoroshiro,
}

impl Overworld {
    pub(crate) fn new(seed: i64) -> Self {
        let low = seed as u64 ^ 0x6a09e667f3bcc909;
        let high = low.wrapping_add(0x9e3779b97f4a7c15);
        let root =
            Xoroshiro::from_words(stafford_mix13(low), stafford_mix13(high)).fork_positional();
        // The positional factory xors the two big-endian words of the MD5
        // digest of each resource name into its forked seed.
        Self {
            bedrock: Xoroshiro::from_words(
                root.low ^ 0xbbf7928b7bf1d285,
                root.high ^ 0xc4dc7cf90e1b3b94,
            )
            .fork_positional(),
            deepslate: Xoroshiro::from_words(
                root.low ^ 0x907ddbc8bae95dcf,
                root.high ^ 0xcfada31a09f26a63,
            )
            .fork_positional(),
        }
    }

    pub(crate) fn matches(self, pos: Int3, expected: Material) -> bool {
        pos.y >= -64 && pos.y < 320 && self.material(pos) == expected
    }

    fn material(self, pos: Int3) -> Material {
        if in_gradient(self.bedrock, pos, -64, -59) {
            Material::Bedrock
        } else if in_gradient(self.deepslate, pos, 0, 8) {
            Material::Deepslate
        } else {
            Material::Stone
        }
    }
}

fn in_gradient(seed: Xoroshiro, pos: Int3, full: i32, empty: i32) -> bool {
    if pos.y <= full {
        return true;
    }
    if pos.y >= empty {
        return false;
    }
    let low = seed.low ^ coord_seed(pos.x, pos.y, pos.z) as u64;
    let bits = Xoroshiro::from_words(low, seed.high).next() >> 40;
    let probability = 1.0 - f64::from(pos.y - full) / f64::from(empty - full);
    (bits as f64) < probability * f64::from(1 << 24)
}
