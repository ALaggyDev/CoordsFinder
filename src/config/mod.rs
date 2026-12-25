//! Scan settings and supported input representations.

pub(crate) mod legacy;
pub(crate) mod schema_v2;

#[derive(Clone, Copy, Debug, serde::Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Edition {
    Java,
    Bedrock,
}

impl std::fmt::Display for Edition {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        output.write_str(match self {
            Self::Java => "Java",
            Self::Bedrock => "Bedrock",
        })
    }
}

/// A half-open integer range used for one scan axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntRange {
    pub start: i32,
    pub end: i32,
}

/// Horizontal dimensions of one independently scheduled scan tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TileSize {
    pub x: i32,
    pub z: i32,
}

/// The order in which scan tiles are visited.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScanOrder {
    #[default]
    Linear,
    Spiral,
    ReverseSpiral,
}

/// Backend-independent search bounds and scheduling options.
#[derive(Clone, Debug)]
pub struct SearchSettings {
    pub order: ScanOrder,
    pub headings: Vec<i32>,
    pub x_range: IntRange,
    pub y_range: IntRange,
    pub z_range: IntRange,
    pub max_errors: i32,
    pub cpu_tile_size: TileSize,
    pub gpu_tile_size: TileSize,
    pub verbose: bool,
}
