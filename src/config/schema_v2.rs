//! Serde representation shared by the TOML and JSON input formats.

use serde::Deserialize;

use super::{Edition, ScanOrder};
use crate::rules::texture::faces::FaceObservation;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Document {
    pub schema: u32,
    pub game: Game,
    pub search: Settings,
    #[serde(default)]
    pub faces: Vec<FaceObservation>,
    #[serde(default)]
    pub offsets: Vec<OffsetObservation>,
    #[serde(default)]
    pub gradients: Vec<GradientObservation>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Game {
    pub edition: Edition,
    pub game_version: String,
    pub texture_rule: Option<String>,
    pub offset_rule: Option<String>,
    pub gradient_rule: Option<String>,
    pub world_seed: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    pub x_range: [i32; 2],
    pub y_range: Option<[i32; 2]>,
    pub z_range: [i32; 2],
    #[serde(default = "default_headings")]
    pub headings: Vec<i32>,
    #[serde(default)]
    pub max_errors: i32,
    #[serde(default)]
    pub order: ScanOrder,
    pub cpu_tile_size: Option<[i32; 2]>,
    pub gpu_tile_size: Option<[i32; 2]>,
    #[serde(default)]
    pub verbose: bool,
}

fn default_headings() -> Vec<i32> {
    vec![0]
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OffsetObservation {
    pub pos: [i32; 3],
    pub block: String,
    pub codes: Codes,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Codes {
    pub x: Option<u8>,
    pub y: Option<u8>,
    pub z: Option<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GradientObservation {
    pub pos: [i32; 3],
    pub block: String,
}
