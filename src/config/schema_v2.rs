//! Serde representation shared by the TOML and JSON input formats.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, de::Error};

use super::{Edition, IntRange, ScanOrder, SearchSettings, TileSize};
use crate::rules::gradient::GradientObservation;
use crate::rules::offsets::OffsetObservation;
use crate::rules::texture::faces::FaceObservation;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Document {
    #[serde(rename = "schema", deserialize_with = "require_v2")]
    _schema: (),
    pub game: Game,
    pub search: Settings,
    #[serde(default)]
    pub faces: Vec<FaceObservation>,
    #[serde(default)]
    pub offsets: Vec<OffsetObservation>,
    #[serde(default)]
    pub gradients: Vec<GradientObservation>,
}

fn require_v2<'de, D: Deserializer<'de>>(input: D) -> Result<(), D::Error> {
    match u32::deserialize(input)? {
        2 => Ok(()),
        version => Err(D::Error::custom(format!(
            "unsupported schema {version}; expected 2"
        ))),
    }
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

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(untagged)]
pub(crate) enum RangeSpec {
    Single(i32),
    Pair([i32; 2]),
}

impl RangeSpec {
    fn bounds(self) -> Result<[i32; 2], String> {
        match self {
            Self::Single(value) => value
                .checked_add(1)
                .map(|end| [value, end])
                .ok_or_else(|| "search.y_range single value must be less than i32::MAX".to_owned()),
            Self::Pair(pair) => Ok(pair),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    pub x_range: [i32; 2],
    pub y_range: Option<RangeSpec>,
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

impl Settings {
    pub(crate) fn compile(&self, resolves_height: bool) -> Result<SearchSettings, String> {
        let x_range = range("x_range", self.x_range)?;
        let y_range = self.y_range.map(RangeSpec::bounds).transpose()?;
        let y_range = range("y_range", y_range.unwrap_or([0, 1]))?;
        let z_range = range("z_range", self.z_range)?;
        if resolves_height && self.y_range.is_none() {
            return Err("search.y_range is required for face or gradient observations".to_owned());
        }
        if self.max_errors < 0 {
            return Err("search.max_errors must be non-negative".to_owned());
        }
        validate_headings(&self.headings)?;
        let [cpu_x, cpu_z] = self.cpu_tile_size.unwrap_or([128, 128]);
        let [gpu_x, gpu_z] = self.gpu_tile_size.unwrap_or([8192, 8192]);
        Ok(SearchSettings {
            order: self.order,
            headings: self.headings.clone(),
            max_errors: self.max_errors,
            x_range,
            y_range: if resolves_height {
                y_range
            } else {
                IntRange { start: 0, end: 1 }
            },
            z_range,
            cpu_tile_size: tile_size("cpu_tile_size", cpu_x, cpu_z)?,
            gpu_tile_size: tile_size("gpu_tile_size", gpu_x, gpu_z)?,
            verbose: self.verbose,
        })
    }
}

fn range(name: &str, [start, end]: [i32; 2]) -> Result<IntRange, String> {
    if start >= end {
        return Err(format!("search.{name} must have start < end (exclusive)"));
    }
    Ok(IntRange { start, end })
}

fn tile_size(name: &str, x: i32, z: i32) -> Result<TileSize, String> {
    if x <= 0 || z <= 0 {
        return Err(format!("search.{name} dimensions must be positive"));
    }
    Ok(TileSize { x, z })
}

fn validate_headings(headings: &[i32]) -> Result<(), String> {
    if headings.is_empty() {
        return Err("search.headings must contain at least one heading".to_owned());
    }
    for (index, heading) in headings.iter().enumerate() {
        if !matches!(heading, 0 | 90 | 180 | 270) || headings[..index].contains(heading) {
            return Err(format!(
                "search.headings contains an invalid or duplicate heading {heading}"
            ));
        }
    }
    Ok(())
}
