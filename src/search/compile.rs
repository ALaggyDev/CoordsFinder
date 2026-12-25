//! Input format detection, validation, and construction of a search.

use std::fs;
use std::path::{Path, PathBuf};

use super::combined::Combined;
use super::execution::Execution;
use super::{InputFormat, Search, SearchInfo};
use crate::config::{
    Edition, IntRange, SearchSettings,
    legacy::{self, LegacyConfig},
    schema_v2,
};
use crate::rules::{gradient, offsets, texture};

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
            InputFormat::Legacy => Self::from_legacy(legacy::parse(text, source)?)
                .map_err(|error| format!("{}: {error}", source.display())),
            format => Self::v2(text, source.to_owned(), format)
                .map_err(|error| format!("{}: {error}", source.display())),
        }
    }

    pub(crate) fn from_legacy(config: LegacyConfig) -> Result<Self, String> {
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
        let execution = if resolves_height {
            Execution::Texture(texture::Search::legacy(&settings, &config)?)
        } else {
            Execution::Offset(offsets::Search::legacy(&settings, &config.offsets)?)
        };
        Ok(Self {
            settings,
            info,
            execution,
        })
    }

    fn v2(text: &str, source_path: PathBuf, format: InputFormat) -> Result<Self, String> {
        let document: schema_v2::Document = match format {
            InputFormat::Json => serde_json::from_str(text).map_err(|error| error.to_string())?,
            InputFormat::Toml => toml::from_str(text).map_err(|error| error.to_string())?,
            InputFormat::Legacy => unreachable!(),
        };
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
        if faces.is_empty() && offsets.is_empty() && gradients.is_empty() {
            return Err("add at least one face, offset, or gradient observation".to_owned());
        }
        if game.game_version.trim().is_empty() {
            return Err("game.game_version must not be empty".to_owned());
        }
        let resolves_height = !faces.is_empty() || !gradients.is_empty();
        document.validate_blocks()?;
        let settings = search.compile(resolves_height)?;

        let textures = texture::compile(
            faces,
            game.edition,
            game.texture_rule.as_deref(),
            &settings.headings,
        )?;
        let offset_search = offsets::compile(
            offsets,
            game.edition,
            game.offset_rule.as_deref(),
            &settings,
        )?;
        let gradient_search = gradient::compile(
            gradients,
            game.edition,
            game.gradient_rule.as_deref(),
            game.world_seed,
            &settings,
        )?;
        let execution = match (textures, offsets.is_empty(), gradient_search) {
            (Some(textures), true, None) => Execution::Texture(textures.into_search(&settings)),
            (None, false, None) => Execution::Offset(offset_search),
            (None, true, Some(gradient)) => Execution::Gradient(gradient),
            (textures, _, gradient) => Execution::Mixed(Combined::new(
                textures,
                offset_search,
                gradient,
                settings.max_errors,
            )),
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
