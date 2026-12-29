//! Core types and algorithms for CoordsFinder.

pub mod backend;
pub mod config;
mod rules;
pub mod search;
pub mod types;

/// Version of the CoordsFinder crate and command-line application.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
