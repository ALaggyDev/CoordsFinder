//! Shared acceptance masks for the CPU and wgpu texture kernels.

use crate::types::{CompiledRotation, Int3, TextureAlgorithm};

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

impl PreparedFilters {
    /// Describes masks that can never match and consume the error budget.
    pub(crate) fn warning(&self) -> Option<String> {
        if self.conflicts_by_direction.is_empty() {
            return None;
        }
        let details = self
            .conflicts_by_direction
            .iter()
            .map(|(direction, offsets)| {
                let offsets = offsets
                    .iter()
                    .map(|offset| format!("({}, {}, {})", offset.x, offset.y, offset.z))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("direction {direction}: {offsets}")
            })
            .collect::<Vec<_>>()
            .join("; ");
        Some(format!(
            "combined observations create forced block errors ({details})"
        ))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TextureScan<'a> {
    pub(crate) algorithm: TextureAlgorithm,
    pub(crate) max_errors: i32,
    pub(crate) filters: &'a PreparedFilters,
}
