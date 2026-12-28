//! Legacy texture mask preparation and validation.

use crate::types::Int3;

/// Maximum number of compiled block constraints accepted by legacy filters.
pub(crate) const MAX_FILTER_COUNT: usize = 256;

/// One preprocessed block constraint consumed by legacy filter compilation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CompiledRotation {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    /// Bit `i` is set when 16-way model index `i` satisfies this block.
    pub accepted_indices: u16,
}

/// One direction-specific, fully compiled runtime filter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PreparedDirection {
    pub constraints: Vec<CompiledRotation>,
    pub forced_errors: i32,
}

/// Compiled filters for every configured direction, plus recoverable conflicts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PreparedFilters {
    pub directions: Vec<PreparedDirection>,
    pub conflicts_by_direction: Vec<(i32, Vec<Int3>)>,
}
