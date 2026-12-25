//! Minecraft texture variant algorithms.
//!
//! The structure follows TextureRotations' small Java implementations. Rust's
//! explicit wrapping methods preserve the algorithms' two's-complement overflow.

use std::fmt;
use std::str::FromStr;

use super::random::{coord_seed, stafford_mix13};

pub(crate) mod constraints;
mod cpu;
pub(crate) mod faces;
pub(crate) mod gpu;
pub(crate) mod legacy;
mod models;
pub(crate) mod optifine;

/// Texture randomization implementation to reproduce during a search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub(crate) enum TextureAlgorithm {
    Vanilla1,
    Vanilla2,
    Vanilla3,
    Sodium1,
    Sodium2,
    Bedrock,
}

impl fmt::Display for TextureAlgorithm {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Vanilla1 => "Vanilla-1",
            Self::Vanilla2 => "Vanilla-2",
            Self::Vanilla3 => "Vanilla-3",
            Self::Sodium1 => "Sodium-1",
            Self::Sodium2 => "Sodium-2",
            Self::Bedrock => "Bedrock",
        };
        output.write_str(name)
    }
}

impl FromStr for TextureAlgorithm {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "vanilla-1" => Ok(Self::Vanilla1),
            "vanilla-2" => Ok(Self::Vanilla2),
            "vanilla-3" => Ok(Self::Vanilla3),
            "sodium-1" => Ok(Self::Sodium1),
            "sodium-2" => Ok(Self::Sodium2),
            "bedrock" => Ok(Self::Bedrock),
            _ => Err(format!("unknown texture algorithm '{value}'")),
        }
    }
}

const JAVA_MULTIPLIER: u64 = 0x5deece66d;
const JAVA_MASK: u64 = (1 << 48) - 1;
const SODIUM_PHI: u64 = 0x9e3779b97f4a7c15;

#[inline(always)]
#[lower::apply(wrapping)]
fn coord_seed_legacy(x: i32, y: i32, z: i32) -> i32 {
    let seed = (x * 3_129_871) ^ (z * 116_129_781) ^ y;
    (seed * seed * 42_317_861 + seed * 11) >> 16
}

#[inline(always)]
fn absolute_modulo(value: i32, modulus: u8) -> u8 {
    (value.unsigned_abs() % u32::from(modulus)) as u8
}

#[inline(always)]
#[lower::apply(wrapping)]
fn java_next_long(seed: i64) -> i32 {
    let seed = ((seed as u64) ^ JAVA_MULTIPLIER) & JAVA_MASK;
    ((seed * 0xbb20b4600a69 + 0x40942de6ba) >> 16) as i32
}

#[inline(always)]
#[lower::apply(wrapping)]
fn java_next_int(seed: i64, bound: u32) -> u32 {
    let mut seed = ((seed as u64) ^ JAVA_MULTIPLIER) & JAVA_MASK;

    if bound.is_power_of_two() {
        seed = ((seed * JAVA_MULTIPLIER) + 11) & JAVA_MASK;
        return (seed >> (48u32 - bound.ilog2())) as u32;
    }

    loop {
        seed = ((seed * JAVA_MULTIPLIER) + 11) & JAVA_MASK;
        let bits = (seed >> 17) as u32;
        let value = bits % bound;
        if (bits - value + bound - 1) as i32 >= 0 {
            return value;
        }
    }
}

#[inline(always)]
#[lower::apply(wrapping)]
fn murmurhash3(seed: i64) -> i32 {
    let mut seed = seed as u64;
    seed ^= seed >> 33;
    seed = seed * 0xff51afd7ed558ccd;
    seed ^= seed >> 33;
    seed = seed * 0xc4ceb9fe1a85ec53;
    seed ^= seed >> 33;
    let first = stafford_mix13(seed + SODIUM_PHI);
    let second = stafford_mix13(seed + SODIUM_PHI * 2);
    (first + second) as i32
}

#[inline(always)]
#[lower::apply(wrapping)]
fn xoroshiro(seed: i64) -> i32 {
    let seed = seed as u64;
    let low = stafford_mix13(seed ^ 7_640_891_576_956_012_809);
    let high = stafford_mix13((seed ^ 7_640_891_576_956_012_809) - 7_046_029_254_386_353_131);
    ((low + high).rotate_left(17) + low) as i32
}

/// A compile-time texture sampler used by performance-sensitive scan loops.
///
/// Each algorithm is represented by a zero-sized type. Making the CPU scanner
/// generic over this trait lets LLVM inline the selected algorithm rather than
/// branching once for every filter sample.
pub(crate) trait TextureSampler: Send + Sync {
    fn sample(x: i32, y: i32, z: i32, variants: u8) -> u8;
}

macro_rules! sampler {
    ($name:ident, $body:expr) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $name;

        impl TextureSampler for $name {
            #[inline(always)]
            fn sample(x: i32, y: i32, z: i32, variants: u8) -> u8 {
                debug_assert!(variants > 0);
                $body(x, y, z, variants)
            }
        }
    };
}

sampler!(Vanilla1, |x, y, z, variants| {
    let seed = coord_seed_legacy(x, y, z);
    absolute_modulo(seed, variants)
});
sampler!(Vanilla2, |x, y, z, variants| {
    let seed = coord_seed(x, y, z);
    absolute_modulo(java_next_long(seed), variants)
});
sampler!(Vanilla3, |x, y, z, variants| {
    let seed = coord_seed(x, y, z);
    java_next_int(seed, variants as u32) as u8
});
sampler!(Sodium1, |x, y, z, variants| {
    let seed = coord_seed(x, y, z);
    absolute_modulo(murmurhash3(seed), variants)
});
sampler!(Sodium2, |x, y, z, variants| {
    let seed = coord_seed(x, y, z);
    absolute_modulo(xoroshiro(seed), variants)
});

sampler!(Bedrock, |x, y, z, variants| {
    let seed = (z as u32).wrapping_mul(0x6ebfff5) ^ (x as u32).wrapping_mul(0x2fc20f) ^ y as u32;
    let mixed = seed
        .wrapping_mul(0x285b825)
        .wrapping_add(11)
        .wrapping_mul(seed);
    let rotation = (mixed >> 24) & 3;
    // Swap rotations 2 and 3 without branching. Bedrock has only four states,
    // including when the scanner requests a 16-way index for its shared masks.
    ((rotation ^ (rotation >> 1)) as u8) % variants
});

/// Samples an algorithm selected at runtime.
///
/// Scanners should dispatch once and use [`TextureSampler`] instead. This
/// convenience function is useful for tests and non-hot-path callers.
pub(crate) fn get_texture(algorithm: TextureAlgorithm, x: i32, y: i32, z: i32, variants: u8) -> u8 {
    assert!(variants > 0, "variant count must be positive");
    match algorithm {
        TextureAlgorithm::Vanilla1 => Vanilla1::sample(x, y, z, variants),
        TextureAlgorithm::Vanilla2 => Vanilla2::sample(x, y, z, variants),
        TextureAlgorithm::Vanilla3 => Vanilla3::sample(x, y, z, variants),
        TextureAlgorithm::Sodium1 => Sodium1::sample(x, y, z, variants),
        TextureAlgorithm::Sodium2 => Sodium2::sample(x, y, z, variants),
        TextureAlgorithm::Bedrock => Bedrock::sample(x, y, z, variants),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bedrock_matches_reference_vectors() {
        for (x, y, z, expected) in [
            (0, 0, 0, 0),
            (1, 2, 3, 1),
            (-1, -2, -3, 1),
            (353, -60, -53, 3),
            (-29_999_984, -64, 29_999_983, 0),
            (29_999_999, 319, -29_999_999, 2),
            (-538, 67, -575, 1),
            (17, -4, -31, 1),
            (i32::MIN, i32::MIN, i32::MIN, 0),
            (i32::MAX, i32::MAX, i32::MAX, 3),
            (i32::MAX, i32::MIN, -1, 1),
            (i32::MIN, i32::MAX, 1, 1),
        ] {
            for variants in [4, 16] {
                assert_eq!(
                    Bedrock::sample(x, y, z, variants),
                    expected,
                    "({x}, {y}, {z})"
                );
            }
        }
    }

    #[test]
    fn bedrock_matches_wide_arithmetic_reference() {
        let mut state = 0x12345678_u32;
        for _ in 0..10_000 {
            let [x, y, z] = std::array::from_fn(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state as i32
            });
            // Compute the supplied polynomial without overflow, then truncate.
            let seed = (((z as u32 as u128) * 0x6ebfff5)
                ^ ((x as u32 as u128) * 0x2fc20f)
                ^ (y as u32 as u128))
                & 0xffff_ffff;
            let mixed = ((seed * 0x285b825 + 11) * seed) as u32;
            let mut expected = ((mixed >> 24) & 3) as u8;
            if expected & 2 != 0 {
                expected ^= 1;
            }
            assert_eq!(Bedrock::sample(x, y, z, 4), expected);
        }
    }

    #[test]
    fn matches_texture_rotations_reference_vectors() {
        let algorithms = [
            TextureAlgorithm::Vanilla1,
            TextureAlgorithm::Vanilla2,
            TextureAlgorithm::Vanilla3,
            TextureAlgorithm::Sodium1,
            TextureAlgorithm::Sodium2,
        ];
        let vectors = [
            (0, 0, 0, [0, 0, 2, 3, 2]),
            (1, 2, 3, [0, 2, 3, 2, 0]),
            (-1, -2, -3, [3, 3, 0, 1, 0]),
            (353, -60, -53, [2, 2, 0, 1, 3]),
            (-29_999_984, -64, 29_999_983, [1, 2, 1, 3, 0]),
            (29_999_999, 319, -29_999_999, [3, 3, 2, 3, 3]),
            (-538, 67, -575, [3, 3, 1, 0, 2]),
            (17, -4, -31, [3, 0, 3, 0, 3]),
            (1_000_000, 319, -1_000_000, [0, 0, 2, 0, 0]),
            (-30_000_000, -64, 30_000_000, [0, 2, 0, 0, 2]),
            (1_234_567, 72, -7_654_321, [0, 1, 2, 2, 1]),
            (-16_777_216, 255, 16_777_215, [3, 2, 3, 1, 1]),
            (31, 63, 127, [1, 1, 1, 2, 2]),
            (-32, -64, -128, [1, 2, 0, 0, 0]),
            (4096, 0, 4096, [3, 0, 3, 2, 3]),
            (-4096, 1, -4096, [1, 1, 0, 2, 1]),
        ];

        for (x, y, z, expected) in vectors {
            for (index, algorithm) in algorithms.into_iter().enumerate() {
                assert_eq!(get_texture(algorithm, x, y, z, 4), expected[index]);
            }
        }
    }
}
