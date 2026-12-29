//! Input format detection, validation, and construction of a search.

use std::fs;
use std::path::{Path, PathBuf};

use super::checks::{Check, CheckSet};
use super::engine::CompiledSearch;
use super::{InputFormat, Search, SearchInfo};
use crate::config::{
    Edition, IntRange, SearchSettings,
    legacy::{self, LegacyConfig},
    schema_v2,
};
use crate::rules::offsets::lifting::LiftingPlan;
use crate::rules::{gradient, offsets, texture};
use crate::types::Int3;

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
        let textures = texture::compile_legacy(&config)?;
        let warning = textures
            .as_ref()
            .and_then(|compiled| compiled.warning(&settings.headings));
        let texture_checks = textures.map(|compiled| compiled.into_checks());
        let lifting = if config.offsets.is_empty() {
            None
        } else {
            Some(LiftingPlan::new(&settings, &config.offsets)?)
        };
        let mut tests = Self::build_tests(
            settings.headings.len(),
            texture_checks,
            Vec::new(),
            Check::Offset,
            None,
        );
        if !config.offsets.is_empty() {
            let raw = config
                .offsets
                .iter()
                .enumerate()
                .map(|(index, observation)| {
                    offsets::OffsetCheck::new(observation)
                        .map(|check| (observation.position, check))
                        .map_err(|error| format!("offsets[{index}]: {error}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (heading_index, &heading) in settings.headings.iter().enumerate() {
                tests[heading_index].extend(raw.iter().map(|&(pos, check)| {
                    (pos.rotate_y(heading), Check::Offset(check.rotate(heading)))
                }));
            }
        }
        let checks = CheckSet::new(tests, None, settings.max_errors);
        Ok(Self {
            settings,
            info,
            compiled: CompiledSearch {
                checks,
                lifting,
                warning,
            },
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

    fn build_tests(
        heading_count: usize,
        textures: Option<Vec<Vec<(Int3, texture::Check)>>>,
        offsets: Vec<Vec<(Int3, offsets::OffsetCheck)>>,
        offset_check: fn(offsets::OffsetCheck) -> Check,
        gradients: Option<Vec<Vec<(Int3, gradient::Check)>>>,
    ) -> Vec<Vec<(Int3, Check)>> {
        let mut tests = vec![Vec::new(); heading_count];
        if let Some(textures) = textures {
            for (heading, checks) in tests.iter_mut().zip(textures) {
                heading.extend(
                    checks
                        .into_iter()
                        .map(|(pos, check)| (pos, Check::Texture(check))),
                );
            }
        }
        for (heading, checks) in tests.iter_mut().zip(offsets) {
            heading.extend(
                checks
                    .into_iter()
                    .map(|(pos, check)| (pos, offset_check(check))),
            );
        }
        if let Some(gradients) = gradients {
            for (heading, checks) in tests.iter_mut().zip(gradients) {
                heading.extend(
                    checks
                        .into_iter()
                        .map(|(pos, check)| (pos, Check::Gradient(check))),
                );
            }
        }
        tests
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
        let mut settings = search.compile(resolves_height)?;

        let gradient_search = gradient::compile(
            gradients,
            game.edition,
            game.gradient_rule.as_deref(),
            game.world_seed,
            &settings,
        )?;
        if settings.max_errors == 0 {
            if let Some(gradient) = &gradient_search {
                let feasible = gradient.candidate_y_range();
                let start = i64::from(settings.y_range.start).max(feasible.start);
                let end = i64::from(settings.y_range.end).min(feasible.end);
                if start >= end {
                    return Err(
                        "gradient observations do not match any Y in search.y_range".to_owned()
                    );
                }
                settings.y_range = IntRange {
                    start: start as i32,
                    end: end as i32,
                };
            }
        }

        let textures = texture::compile(
            faces,
            game.edition,
            game.texture_rule.as_deref(),
            &settings.headings,
        )?;
        let warning = textures
            .as_ref()
            .and_then(|compiled| compiled.warning(&settings.headings));
        let texture_checks = textures.map(|compiled| compiled.into_checks());
        let offset_search = offsets::compile(
            offsets,
            game.edition,
            game.offset_rule.as_deref(),
            &settings,
        )?;
        let (gradient_evaluator, gradient_checks) = match gradient_search {
            Some(compiled) => (Some(compiled.evaluator), Some(compiled.checks)),
            None => (None, None),
        };
        let tests = Self::build_tests(
            settings.headings.len(),
            texture_checks,
            offset_search.checks,
            match game.edition {
                Edition::Java => Check::Offset,
                Edition::Bedrock => Check::BedrockOffset,
            },
            gradient_checks,
        );
        let checks = CheckSet::new(tests, gradient_evaluator, settings.max_errors);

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
            compiled: CompiledSearch {
                checks,
                lifting: offset_search.lifting,
                warning,
            },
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
