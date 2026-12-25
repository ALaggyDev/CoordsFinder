//! Shared value types used by configuration, planning, and scan backends.

/// A signed three-dimensional coordinate or half-open bound.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct Int3 {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl From<[i32; 3]> for Int3 {
    fn from([x, y, z]: [i32; 3]) -> Self {
        Self { x, y, z }
    }
}

impl Int3 {
    pub(crate) fn rotate_y(self, heading: i32) -> Self {
        let (x, z) = rotate_xz(self.x, self.z, heading);
        Self { x, y: self.y, z }
    }

    pub(crate) fn wrapping_add(self, other: Self) -> Self {
        Self {
            x: self.x.wrapping_add(other.x),
            y: self.y.wrapping_add(other.y),
            z: self.z.wrapping_add(other.z),
        }
    }
}

/// A candidate coordinate accepted by a scan backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Match {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub mismatches: i32,
    pub direction: i32,
}

pub(crate) fn rotate_xz(x: i32, z: i32, direction: i32) -> (i32, i32) {
    match direction / 90 {
        1 => (z.wrapping_neg(), x),
        2 => (x.wrapping_neg(), z.wrapping_neg()),
        3 => (z, x.wrapping_neg()),
        _ => (x, z),
    }
}
