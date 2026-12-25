//! Shared acceptance masks for the CPU and wgpu texture kernels.

use crate::types::Int3;

use super::TextureAlgorithm;

/// Maximum number of compiled block constraints supported by the GPU layout.
pub(crate) const MAX_FILTER_COUNT: usize = 256;

/// One preprocessed block constraint consumed by both scan backends.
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

/// A weighted texture search with acceptance masks compiled for each heading.
pub(crate) struct PreparedTextures {
    pub algorithm: TextureAlgorithm,
    pub filters: PreparedFilters,
}

impl PreparedTextures {
    pub(crate) fn with_budget(&self, max_errors: i32) -> TextureScan<'_> {
        TextureScan {
            algorithm: self.algorithm,
            max_errors,
            filters: &self.filters,
        }
    }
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
