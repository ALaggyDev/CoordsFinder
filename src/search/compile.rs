//! Input format detection, validation, and construction of a search.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::observations::Combined;
use super::{Execution, InputFormat, Search, SearchInfo, observations};
use crate::backend::lifting;
use crate::config::{
    Edition, IntRange, SearchSettings, TileSize,
    legacy::{self, LegacyConfig},
    schema_v2,
};
use crate::rules::texture::faces;
use crate::rules::texture::legacy::prepare_filters;
use crate::rules::{gradient, offsets};
use crate::types::TextureAlgorithm;

impl Search {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|error| format!("could not read {}: {error}", path.display()))?;
        Self::parse(&text, path)
    }

    /// Parses a config string. `source` is used for format hints and diagnostics.
    pub fn parse(text: &str, source: impl AsRef<Path>) -> Result<Self, String> {
        let source = source.as_ref();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        match detect_format(text, source) {
            InputFormat::Legacy => Self::from_legacy(legacy::parse(text, source)?),
            format => Self::v2(text, source.to_owned(), format)
                .map_err(|error| format!("{}: {error}", source.display())),
        }
    }

    pub(crate) fn from_legacy(config: LegacyConfig) -> Result<Self, String> {
        let filters = prepare_filters(
            &config.filter,
            config.algorithm,
            &config.directions,
            config.error_tolerance,
        )?;
        let resolves_height = !config.filter.is_empty();
        let mut settings = SearchSettings::from(&config);
        if !resolves_height {
            settings.y_range = IntRange { start: 0, end: 1 };
        }
        let info = SearchInfo {
            source: config.source_path.clone(),
            format: InputFormat::Legacy,
            edition: Edition::Java,
            game_version: None,
            texture_rule: resolves_height.then(|| config.algorithm.to_string()),
            offset_rule: (!config.offsets.is_empty()).then(|| offsets::ID.to_owned()),
            gradient_rule: None,
            face_observations: config.filter.len(),
            offset_observations: config.offsets.len(),
            gradient_observations: 0,
            resolves_height,
        };
        let execution = if config.offsets.is_empty() {
            Execution::Textures {
                algorithm: config.algorithm,
                filters,
            }
        } else {
            Execution::LegacyOffsets { config, filters }
        };
        Ok(Self {
            settings,
            info,
            execution,
        })
    }

    fn v2(text: &str, source_path: PathBuf, format: InputFormat) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Header {
            schema: u32,
        }

        type ParseDocument = fn(&str) -> Result<schema_v2::Document, String>;
        let (header, deserialize): (Header, ParseDocument) = match format {
            InputFormat::Json => (
                serde_json::from_str(text).map_err(|error| error.to_string())?,
                |text| serde_json::from_str(text).map_err(|error| error.to_string()),
            ),
            InputFormat::Toml => (
                toml::from_str(text).map_err(|error| error.to_string())?,
                |text| toml::from_str(text).map_err(|error| error.to_string()),
            ),
            InputFormat::Legacy => unreachable!(),
        };
        if header.schema != 2 {
            return Err(format!("unsupported schema {}; expected 2", header.schema));
        }
        let document = deserialize(text)?;
        Self::compile(document, source_path, format)
    }

    fn compile(
        document: schema_v2::Document,
        source_path: PathBuf,
        format: InputFormat,
    ) -> Result<Self, String> {
        let schema_v2::Document {
            game,
            search,
            faces,
            offsets,
            gradients,
            ..
        } = &document;
        debug_assert_eq!(document.schema, 2);
        if faces.is_empty() && offsets.is_empty() && gradients.is_empty() {
            return Err("add at least one face, offset, or gradient observation".to_owned());
        }
        let resolves_height = !faces.is_empty() || !gradients.is_empty();
        let (texture, gradient) = rules_for(
            game,
            !faces.is_empty(),
            !offsets.is_empty(),
            !gradients.is_empty(),
        )?;
        let observation_offsets = observations::observations(&document)?;
        let algorithm = match texture {
            Some(faces::Rule::Model(algorithm)) => algorithm,
            _ => TextureAlgorithm::Vanilla3,
        };
        let mut settings = SearchSettings {
            order: search.order,
            headings: search.headings.clone(),
            max_errors: search.max_errors,
            x_range: range("x_range", search.x_range)?,
            y_range: range("y_range", search.y_range.unwrap_or([0, 1]))?,
            z_range: range("z_range", search.z_range)?,
            cpu_tile_size: TileSize { x: 128, z: 128 },
            gpu_tile_size: TileSize { x: 8192, z: 8192 },
            verbose: search.verbose,
        };
        if resolves_height && search.y_range.is_none() {
            return Err("search.y_range is required for face or gradient observations".to_owned());
        }
        if !resolves_height {
            settings.y_range = IntRange { start: 0, end: 1 };
        }
        if search.max_errors < 0 {
            return Err("search.max_errors must be non-negative".to_owned());
        }
        validate_headings(&search.headings)?;
        if let Some([x, z]) = search.cpu_tile_size {
            settings.cpu_tile_size = tile_size("cpu_tile_size", x, z)?;
        }
        if let Some([x, z]) = search.gpu_tile_size {
            settings.gpu_tile_size = tile_size("gpu_tile_size", x, z)?;
        }

        let rules = Combined::compile(
            &document,
            texture,
            &observation_offsets,
            gradient,
            algorithm,
        )?;
        let execution = if matches!(texture, Some(faces::Rule::Model(_)))
            && offsets.is_empty()
            && gradients.is_empty()
        {
            Execution::Textures {
                algorithm,
                filters: rules.texture_filters(&settings.headings),
            }
        } else {
            let lifted_offsets = if !offsets.is_empty() && search.max_errors == 0 {
                // Lifting needs exact constraints and a bounded X/Z range. The
                // tile evaluator also supports wider ranges and error budgets.
                lifting::prepare_offsets(lifting::Columns::new(&settings), &observation_offsets)
                    .ok()
            } else {
                None
            };
            Execution::Combined {
                rules,
                lifted_offsets,
            }
        };
        let info = SearchInfo {
            source: source_path,
            format,
            edition: game.edition,
            game_version: Some(game.game_version.clone()),
            texture_rule: game.texture_rule.clone(),
            offset_rule: game.offset_rule.clone(),
            gradient_rule: game.gradient_rule.clone(),
            face_observations: faces.len(),
            offset_observations: offsets.len(),
            gradient_observations: gradients.len(),
            resolves_height,
        };
        Ok(Self {
            settings,
            info,
            execution,
        })
    }
}

fn detect_format(text: &str, source: &Path) -> InputFormat {
    if text.trim_start().starts_with('{')
        || source
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        return InputFormat::Json;
    }
    let v2 = text.lines().any(|line| {
        let line = line.split('#').next().unwrap_or_default().trim();
        [
            "[game]",
            "[search]",
            "[[faces]]",
            "[[offsets]]",
            "[[gradients]]",
        ]
        .contains(&line)
            || line
                .split_once('=')
                .is_some_and(|(key, _)| key.trim().trim_matches(['"', '\'']) == "schema")
    });
    if v2
        || source
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
    {
        InputFormat::Toml
    } else {
        InputFormat::Legacy
    }
}

fn rules_for(
    game: &schema_v2::Game,
    faces: bool,
    offsets: bool,
    gradients: bool,
) -> Result<(Option<faces::Rule>, Option<gradient::Overworld>), String> {
    if game.game_version.trim().is_empty() {
        return Err("game.game_version must not be empty".to_owned());
    }
    let texture = game
        .texture_rule
        .as_deref()
        .map(faces::Rule::parse)
        .transpose()?;
    if faces && texture.is_none() {
        return Err("game.texture_rule is required for face observations".to_owned());
    }
    if let Some(rule) = texture {
        let bedrock = rule == faces::Rule::Model(TextureAlgorithm::Bedrock);
        if bedrock != (game.edition == Edition::Bedrock) {
            return Err(format!(
                "texture rule '{}' is unavailable for {} Edition",
                game.texture_rule.as_deref().unwrap(),
                game.edition
            ));
        }
    }
    validate_rule(
        game.offset_rule.as_deref(),
        offsets::ID,
        "offset",
        offsets,
        game.edition,
    )?;
    validate_rule(
        game.gradient_rule.as_deref(),
        gradient::ID,
        "gradient",
        gradients,
        game.edition,
    )?;
    let gradient = if gradients {
        let seed = game
            .world_seed
            .ok_or("game.world_seed is required for Java Overworld gradients")?;
        Some(gradient::Overworld::new(seed))
    } else {
        None
    };
    Ok((texture, gradient))
}

fn validate_rule(
    id: Option<&str>,
    supported: &str,
    kind: &str,
    has_observations: bool,
    edition: Edition,
) -> Result<(), String> {
    match id {
        Some(id) if id != supported || edition != Edition::Java => Err(format!(
            "{kind} rule '{id}' is unavailable for {edition} Edition"
        )),
        None if has_observations => Err(format!(
            "game.{kind}_rule is required for {kind} observations"
        )),
        _ => Ok(()),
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
