//! Shared Minecraft coordinate and seed arithmetic.

#[inline(always)]
#[lower::apply(wrapping)]
pub(crate) fn coord_seed(x: i32, y: i32, z: i32) -> i64 {
    let seed = ((x * 3_129_871) as i64) ^ ((z as i64) * 116_129_781) ^ (y as i64);
    (seed * seed * 42_317_861 + seed * 11) >> 16
}

#[inline(always)]
#[lower::apply(wrapping)]
pub(crate) fn stafford_mix13(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9;
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb;
    value ^ (value >> 31)
}
