//! Serde representation shared by the TOML and JSON input formats.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::{Edition, ScanOrder};
use crate::rules::texture::faces::FaceObservation;
use crate::rules::{gradient, offsets};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Document {
    pub schema: u32,
    pub game: Game,
    pub search: Settings,
    #[serde(default)]
    pub faces: Vec<FaceObservation>,
    #[serde(default)]
    pub offsets: Vec<offsets::Observation>,
    #[serde(default)]
    pub gradients: Vec<gradient::Observation>,
}

impl Document {
    pub(crate) fn validate_blocks(&self) -> Result<(), String> {
        let faces = self
            .faces
            .iter()
            .enumerate()
            .map(|(index, row)| ("faces", index, row.pos, row.block.as_str()));
        let offsets = self
            .offsets
            .iter()
            .enumerate()
            .map(|(index, row)| ("offsets", index, row.pos, row.block.as_str()));
        let gradients = self
            .gradients
            .iter()
            .enumerate()
            .map(|(index, row)| ("gradients", index, row.pos, row.block.as_str()));
        let mut names = BTreeMap::new();
        for (section, index, pos, id) in faces.chain(offsets).chain(gradients) {
            if !resource_id(id) {
                return Err(format!(
                    "{section}[{index}].block must be a namespaced block identifier"
                ));
            }
            let existing = names.entry(pos).or_insert(id);
            if *existing != id {
                return Err(format!(
                    "{section}[{index}] uses '{id}' at {pos:?}, already observed as '{existing}'"
                ));
            }
        }
        Ok(())
    }
}

fn resource_id(id: &str) -> bool {
    fn valid(part: &str, slash: bool) -> bool {
        !part.is_empty()
            && part.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'_' | b'-' | b'.')
                    || (slash && byte == b'/')
            })
    }
    id.split_once(':')
        .is_some_and(|(namespace, path)| valid(namespace, false) && valid(path, true))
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
