//! Java-only compatibility parser for CoordsFinder v1 input files.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use super::{IntRange, ScanOrder, SearchSettings, TileSize};
use crate::rules::offsets::{OffsetInfo, legacy as offset_legacy};
use crate::rules::texture::{
    TextureAlgorithm,
    legacy::{self as texture_legacy, RotationInfo},
};

impl From<&LegacyConfig> for SearchSettings {
    fn from(config: &LegacyConfig) -> Self {
        Self {
            order: config.scan_order,
            headings: config.directions.clone(),
            x_range: config.x_range,
            y_range: config.y_range,
            z_range: config.z_range,
            max_errors: config.error_tolerance,
            cpu_tile_size: config.cpu_tile_size,
            gpu_tile_size: config.gpu_tile_size,
            verbose: config.verbose,
        }
    }
}

/// Search settings and numeric observations decoded from a legacy config.
#[derive(Clone, Debug)]
pub(crate) struct LegacyConfig {
    pub algorithm: TextureAlgorithm,
    pub scan_order: ScanOrder,
    pub directions: Vec<i32>,
    pub x_range: IntRange,
    pub y_range: IntRange,
    pub z_range: IntRange,
    pub error_tolerance: i32,
    pub cpu_tile_size: TileSize,
    pub gpu_tile_size: TileSize,
    pub verbose: bool,
    pub filter: Vec<RotationInfo>,
    pub offsets: Vec<OffsetInfo>,
    pub source_path: PathBuf,
}

impl Default for LegacyConfig {
    fn default() -> Self {
        Self {
            algorithm: TextureAlgorithm::Vanilla3,
            scan_order: ScanOrder::Linear,
            directions: vec![0],
            x_range: IntRange { start: 0, end: 0 },
            y_range: IntRange { start: 0, end: 0 },
            z_range: IntRange { start: 0, end: 0 },
            error_tolerance: 0,
            cpu_tile_size: TileSize { x: 1024, z: 1024 },
            gpu_tile_size: TileSize { x: 8192, z: 8192 },
            verbose: false,
            filter: Vec::new(),
            offsets: Vec::new(),
            source_path: PathBuf::new(),
        }
    }
}

fn compact_name(value: &str) -> String {
    value
        .chars()
        .filter(|character| !matches!(character, ' ' | '_' | '-' | '.'))
        .flat_map(char::to_lowercase)
        .collect()
}

fn parse_pair(value: &str) -> Result<(i32, i32), String> {
    let value = value.trim();
    let contents = value
        .strip_prefix('(')
        .and_then(|text| text.strip_suffix(')'))
        .ok_or_else(|| format!("expected '(first, second)', got '{value}'"))?;
    let (first, second) = contents
        .split_once(',')
        .ok_or_else(|| format!("expected two comma-separated integers, got '{value}'"))?;
    let first = first
        .trim()
        .parse::<i32>()
        .map_err(|_| format!("invalid integer '{}'", first.trim()))?;
    let second = second
        .trim()
        .parse::<i32>()
        .map_err(|_| format!("invalid integer '{}'", second.trim()))?;
    Ok((first, second))
}

fn parse_directions(value: &str) -> Result<Vec<i32>, String> {
    let contents = value
        .trim()
        .strip_prefix('[')
        .and_then(|text| text.strip_suffix(']'))
        .ok_or_else(|| "directions must use [0, 90, ...] syntax".to_owned())?;
    let mut directions = Vec::new();
    for item in contents.split(',') {
        let direction = item
            .trim()
            .parse::<i32>()
            .map_err(|_| format!("invalid direction '{}'", item.trim()))?;
        if !matches!(direction, 0 | 90 | 180 | 270) || directions.contains(&direction) {
            return Err(format!("direction {direction} is invalid or duplicated"));
        }
        directions.push(direction);
    }
    if directions.is_empty() {
        return Err("directions must not be empty".to_owned());
    }
    Ok(directions)
}

fn parse_bool(value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        _ => Err(format!("invalid boolean '{value}'")),
    }
}

fn line_error(path: &Path, line: usize, message: impl std::fmt::Display) -> String {
    format!("{}:{line}: {message}", path.display())
}

#[cfg(test)]
fn load(path: impl AsRef<Path>) -> Result<LegacyConfig, String> {
    let path = path.as_ref();
    let contents = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    parse(&contents, path)
}

pub(crate) fn parse(contents: &str, path: &Path) -> Result<LegacyConfig, String> {
    let mut config = LegacyConfig {
        source_path: path.to_owned(),
        ..LegacyConfig::default()
    };
    let mut section = String::new();
    let mut seen = HashSet::new();

    for (index, original) in contents.lines().enumerate() {
        let line_number = index + 1;
        // Comments are deliberately stripped before section and value parsing.
        let line = original.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if let Some(name) = line
            .strip_prefix('[')
            .and_then(|text| text.strip_suffix(']'))
        {
            section = compact_name(name);
            if !matches!(section.as_str(), "filter" | "offsets" | "scan" | "settings") {
                return Err(line_error(
                    path,
                    line_number,
                    format!("unknown section '{name}'"),
                ));
            }
            continue;
        }
        if section == "filter" {
            config.filter.push(
                texture_legacy::parse_row(line)
                    .map_err(|error| line_error(path, line_number, error))?,
            );
            continue;
        }
        if section == "offsets" {
            config.offsets.push(
                offset_legacy::parse_row(line)
                    .map_err(|error| line_error(path, line_number, error))?,
            );
            continue;
        }

        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| line_error(path, line_number, "expected key=value setting"))?;
        let key_name = compact_name(key);
        if !seen.insert(key_name.clone()) {
            return Err(line_error(
                path,
                line_number,
                format!("duplicate setting '{}'", key.trim()),
            ));
        }
        let value = value.trim();
        let result = match key_name.as_str() {
            "algorithm" => {
                let parsed = TextureAlgorithm::from_str(value)
                    .map_err(|error| line_error(path, line_number, error))?;
                if parsed == TextureAlgorithm::Bedrock {
                    Err("Bedrock texture searches require schema = 2".to_owned())
                } else {
                    config.algorithm = parsed;
                    Ok(())
                }
            }
            "scanorder" => match value.to_ascii_lowercase().as_str() {
                "linear" | "native" => {
                    config.scan_order = ScanOrder::Linear;
                    Ok(())
                }
                "spiral" => {
                    config.scan_order = ScanOrder::Spiral;
                    Ok(())
                }
                "reverse-spiral" => {
                    config.scan_order = ScanOrder::ReverseSpiral;
                    Ok(())
                }
                _ => Err(format!("invalid scan order '{value}'")),
            },
            "directions" => parse_directions(value).map(|parsed| config.directions = parsed),
            "xrange" | "yrange" | "zrange" => parse_pair(value).map(|(start, end)| {
                let range = IntRange { start, end };
                match key_name.as_str() {
                    "xrange" => config.x_range = range,
                    "yrange" => config.y_range = range,
                    _ => config.z_range = range,
                }
            }),
            "cputilesize" => {
                parse_pair(value).map(|(x, z)| config.cpu_tile_size = TileSize { x, z })
            }
            "cudatilesize" | "gputilesize" => {
                parse_pair(value).map(|(x, z)| config.gpu_tile_size = TileSize { x, z })
            }
            "errortolerance" => value
                .parse::<i32>()
                .map(|parsed| config.error_tolerance = parsed)
                .map_err(|_| format!("invalid error tolerance '{value}'")),
            "verbose" => parse_bool(value).map(|parsed| config.verbose = parsed),
            _ => Err(format!("unknown setting '{}'", key.trim())),
        };
        result.map_err(|error| line_error(path, line_number, error))?;
    }

    let offsets_only = config.filter.is_empty() && !config.offsets.is_empty();
    // Offsets cannot resolve height, so report each X/Z once when Y is omitted.
    if offsets_only && !seen.contains("yrange") {
        config.y_range = IntRange { start: 0, end: 1 };
    }
    for required in ["algorithm", "xrange", "yrange", "zrange", "errortolerance"] {
        if offsets_only && matches!(required, "algorithm" | "yrange" | "errortolerance") {
            continue;
        }
        if !seen.contains(required) {
            return Err(format!(
                "{}: missing required setting {required}",
                path.display()
            ));
        }
    }

    validate(&config).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(config)
}

fn validate(config: &LegacyConfig) -> Result<(), String> {
    if config.x_range.start >= config.x_range.end
        || config.y_range.start >= config.y_range.end
        || config.z_range.start >= config.z_range.end
    {
        return Err("scan range starts must be less than their ends".to_owned());
    }
    if config.cpu_tile_size.x <= 0
        || config.cpu_tile_size.z <= 0
        || config.gpu_tile_size.x <= 0
        || config.gpu_tile_size.z <= 0
    {
        return Err("tile size dimensions must be positive".to_owned());
    }
    if config.error_tolerance < 0 {
        return Err("errorTolerance must be non-negative".to_owned());
    }
    if config.filter.is_empty() && config.offsets.is_empty() {
        return Err("filter or offsets must contain at least one row".to_owned());
    }
    texture_legacy::prepare_filters(
        &config.filter,
        config.algorithm,
        &config.directions,
        config.error_tolerance,
    )?;
    if !config.offsets.is_empty() {
        offset_legacy::validate(config.x_range, config.z_range, &config.offsets)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::texture::faces::Face;
    use crate::types::Int3;

    #[test]
    fn legacy_bedrock_requires_v2() {
        let error = parse(
            "algorithm = bEdRoCk\nxRange = (-4, 4)\nyRange = (-2, 2)\nzRange = (-4, 4)\nerrorTolerance = 0\n[filter]\n0 0 0 | 3\n",
            Path::new("bedrock.conf"),
        )
        .unwrap_err();
        assert!(error.contains("require schema = 2"));
    }

    #[test]
    fn parses_existing_configuration() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let config = load(root.join("tests/modern.conf")).unwrap();
        assert_eq!(config.cpu_tile_size, TileSize { x: 7, z: 9 });
        assert_eq!(config.gpu_tile_size, TileSize { x: 70, z: 90 });
        assert_eq!(config.error_tolerance, 2);
        assert_eq!(config.scan_order, ScanOrder::Spiral);
    }

    #[test]
    fn parses_reverse_spiral_scan_order() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let config = load(root.join("tests/reverse_spiral.conf")).unwrap();
        assert_eq!(config.scan_order, ScanOrder::ReverseSpiral);
    }

    #[test]
    fn parses_netherrack_face_markers() {
        let parsed = texture_legacy::parse_row("1 -2 3 | 3 netherrack-west").unwrap();
        assert_eq!(parsed, RotationInfo::netherrack(1, -2, 3, 3, Face::West));
        assert!(texture_legacy::parse_row("0 0 0 | 4 netherrack-up").is_err());
        assert!(texture_legacy::parse_row("0 0 0 | 0 netherrack").is_err());
    }

    #[test]
    fn parses_partial_xyz_and_dripstone_offsets() {
        let config =
            load(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/offsets.conf")).unwrap();
        assert!(config.filter.is_empty());
        assert_eq!(config.y_range, IntRange { start: 0, end: 1 });
        assert_eq!(config.error_tolerance, 0);
        assert_eq!(config.offsets.len(), 5);
        assert_eq!(config.offsets[0].nibbles, [Some(11), Some(11), Some(5)]);
        let partial = offset_legacy::parse_row("300 -9 -400 | 3 * 12 dripstone").unwrap();
        assert_eq!(
            partial.position,
            Int3 {
                x: 300,
                y: -9,
                z: -400
            }
        );
        assert_eq!(partial.nibbles, [Some(3), None, Some(12)]);
        assert!(partial.dripstone);
        for row in [
            "0 0 | 1 * 2",
            "0 0 0 | 16 * 2",
            "0 0 0 | -1 * 2",
            "0 0 0 | * * *",
            "0 0 0 | 1 2 3 dripstone",
            "0 0 0 | 1 * 2 flower",
            "0 0 0 | 1 *",
            "0 0 0 | 1 * 2 dripstone extra",
        ] {
            assert!(offset_legacy::parse_row(row).is_err(), "{row}");
        }
    }

    #[test]
    fn offset_only_settings_remain_optional_and_overridable() {
        let settings = "xRange = (0, 1)\nzRange = (0, 1)\n";
        let offsets = "[offsets]\n0 0 0 | 0 * 0\n";
        let path = Path::new("test.conf");
        let config = parse(&format!("{settings}{offsets}"), path).unwrap();
        assert_eq!(config.algorithm, TextureAlgorithm::Vanilla3);
        let config = parse(
            &format!(
                "{settings}algorithm = Sodium-2\nyRange = (-4, -2)\nerrorTolerance = 2\n{offsets}"
            ),
            path,
        )
        .unwrap();
        assert_eq!(config.algorithm, TextureAlgorithm::Sodium2);
        assert_eq!(config.y_range, IntRange { start: -4, end: -2 });
        assert_eq!(config.error_tolerance, 2);

        // Texture-only and mixed searches still require all texture settings.
        for observations in [
            "[filter]\n0 0 0 | 0\n".to_owned(),
            format!("{offsets}[filter]\n0 0 0 | 0\n"),
        ] {
            for (setting, missing) in [
                ("yRange = (0, 1)\nerrorTolerance = 0\n", "algorithm"),
                ("algorithm = Vanilla-3\nerrorTolerance = 0\n", "yrange"),
                ("algorithm = Vanilla-3\nyRange = (0, 1)\n", "errortolerance"),
            ] {
                assert!(
                    parse(&format!("{settings}{setting}{observations}"), path)
                        .unwrap_err()
                        .contains(&format!("missing required setting {missing}"))
                );
            }
        }
    }

    #[test]
    fn reports_invalid_existing_configurations() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(
            load(root.join("tests/invalid_duplicate.conf"))
                .unwrap_err()
                .contains("duplicate setting")
        );
        assert!(
            load(root.join("tests/invalid_empty_range.conf"))
                .unwrap_err()
                .contains("starts must be less than their ends")
        );
    }
}
