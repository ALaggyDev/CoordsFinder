//! Human-readable terminal output for search setup and command results.

use std::io::{self, IsTerminal, Write};

use anstream::{AutoStream, ColorChoice};
use clap::builder::styling::{AnsiColor, Style};
use coordsfinder::config::{IntRange, ScanOrder};
use coordsfinder::search::{InputFormat, Search, plan::PlanSummary};

use super::{Backend, ColorMode};

pub(super) const ACCENT: Style = AnsiColor::BrightCyan.on_default();
pub(super) const HEADING: Style = Style::new().bold();
pub(super) const MUTED: Style = Style::new().dimmed();
pub(super) const SUCCESS: Style = AnsiColor::BrightGreen.on_default().bold();
pub(super) const WARNING: Style = AnsiColor::BrightYellow.on_default().bold();
pub(super) const ERROR: Style = AnsiColor::BrightRed.on_default().bold();

#[derive(Clone, Copy)]
pub(super) struct Terminal {
    color: ColorChoice,
}

impl Terminal {
    /// Translates the CLI color preference to the output stream policy.
    pub(super) fn new(color: ColorMode) -> Self {
        Self {
            color: match color {
                ColorMode::Auto => ColorChoice::Auto,
                ColorMode::Always => ColorChoice::Always,
                ColorMode::Never => ColorChoice::Never,
            },
        }
    }

    /// Opens stdout for styled human-readable data.
    pub(super) fn stdout(self) -> AutoStream<io::Stdout> {
        AutoStream::new(io::stdout(), self.color)
    }

    /// Opens stderr for styled status messages.
    pub(super) fn stderr(self) -> AutoStream<io::Stderr> {
        AutoStream::new(io::stderr(), self.color)
    }

    /// Returns whether interactive widgets should draw in color.
    pub(super) fn stderr_has_color(self) -> bool {
        match self.color {
            ColorChoice::Auto => AutoStream::choice(&io::stderr()) != ColorChoice::Never,
            color => color != ColorChoice::Never,
        }
    }

    /// Checks whether stderr can host cursor-based terminal output.
    pub(super) fn supports_interaction() -> bool {
        io::stderr().is_terminal()
            && std::env::var_os("TERM").as_deref() != Some(std::ffi::OsStr::new("dumb"))
    }
}

/// Adds a section heading with whitespace to separate it from previous output.
pub(super) fn section(out: &mut impl Write, title: &str) -> io::Result<()> {
    writeln!(out, "\n{ACCENT}◆{ACCENT:#} {HEADING}{title}{HEADING:#}")
}

/// Writes a consistent two-column detail row.
pub(super) fn field(
    out: &mut impl Write,
    label: &str,
    value: impl std::fmt::Display,
) -> io::Result<()> {
    writeln!(out, "  {MUTED}{label:<13}{MUTED:#} {value}")
}

/// Formats a half-open coordinate range as a compact interval.
fn range(bounds: IntRange) -> String {
    format!("[{}, {})", bounds.start, bounds.end)
}

/// Shows resolved metadata, bounds, observations, and config warnings.
pub(super) fn search(out: &mut impl Write, search: &Search) -> io::Result<()> {
    let config = search.settings();
    let info = search.info();
    let format = match info.format {
        InputFormat::Legacy => "Legacy .conf",
        InputFormat::Toml => "Schema v2 TOML",
        InputFormat::Json => "Schema v2 JSON",
    };
    let order = match config.order {
        ScanOrder::Linear => "linear",
        ScanOrder::Spiral => "spiral",
        ScanOrder::ReverseSpiral => "reverse spiral",
    };
    let game = match &info.game_version {
        Some(version) => format!("Minecraft {} {version}", info.edition),
        None => format!("Minecraft {}", info.edition),
    };
    let y = if info.resolves_height {
        range(config.y_range)
    } else {
        "unknown".to_owned()
    };
    let headings = config
        .headings
        .iter()
        .map(|heading| format!("{heading}°"))
        .collect::<Vec<_>>()
        .join(", ");

    section(out, "Search configuration")?;
    field(
        out,
        "Config",
        format_args!("{}  ·  {format}", info.source.display()),
    )?;
    field(out, "Game", game)?;
    field(
        out,
        "Bounds",
        format_args!(
            "X {}  Y {y}  Z {}",
            range(config.x_range),
            range(config.z_range)
        ),
    )?;
    field(out, "Headings", headings)?;
    field(out, "Scan order", order)?;
    field(
        out,
        "Error budget",
        format_args!("{} blocks", config.max_errors),
    )?;

    section(out, "Observations")?;
    for (label, rule, count) in [
        ("Faces", &info.texture_rule, info.face_observations),
        ("Offsets", &info.offset_rule, info.offset_observations),
        ("Gradients", &info.gradient_rule, info.gradient_observations),
    ] {
        if let Some(rule) = rule.as_deref().filter(|_| count > 0) {
            field(out, label, format_args!("{count}  ·  {rule}"))?;
        }
    }
    if info.format == InputFormat::Legacy && info.offset_observations > 0 {
        writeln!(
            out,
            "  {MUTED}Legacy offsets require exact matches.{MUTED:#}"
        )?;
    }
    if let Some(warning) = search.warning() {
        writeln!(out, "\n{WARNING}Warning{WARNING:#}  {warning}")?;
    }
    Ok(())
}

/// Describes traversal and estimated candidate count for one backend.
pub(super) fn plan(out: &mut impl Write, label: &str, plan: PlanSummary) -> io::Result<()> {
    match plan {
        PlanSummary::Tiles {
            items,
            candidates,
            saturated,
        } => {
            let minimum = if saturated { "at least " } else { "" };
            field(
                out,
                label,
                format_args!("Tiles {items}  ·  Candidates {minimum}{candidates}"),
            )
        }
        PlanSummary::OffsetPrefixes { items } => field(
            out,
            label,
            format_args!("{items} low-16-bit X prefixes  ·  bit lifting ignores tile order"),
        ),
    }
}

/// Validates the configured traversal without initializing a compute device.
pub(super) fn inspect(
    search_config: &Search,
    backend: Backend,
    terminal: Terminal,
) -> Result<(), String> {
    let cpu = (backend != Backend::Gpu)
        .then(|| search_config.prepare_cpu().map(|plan| plan.summary()))
        .transpose()?;
    let gpu =
        (backend != Backend::Cpu).then(|| search_config.prepare_gpu().map(|plan| plan.summary()));
    if let (Backend::Gpu, Some(Err(reason))) = (backend, &gpu) {
        return Err(reason.clone());
    }

    let mut out = terminal.stdout().lock();
    search(&mut out, search_config).map_err(output_error)?;
    section(&mut out, "Execution plans").map_err(output_error)?;
    if let Some(cpu) = cpu {
        plan(&mut out, "CPU", cpu).map_err(output_error)?;
    }
    match gpu {
        Some(Ok(gpu)) => plan(&mut out, "GPU", gpu),
        Some(Err(reason)) => field(&mut out, "GPU", format_args!("Unavailable  ·  {reason}")),
        None => Ok(()),
    }
    .map_err(output_error)?;
    writeln!(out, "\n{SUCCESS}Configuration is valid.{SUCCESS:#}").map_err(output_error)
}

/// Lists rule IDs in sections by observation family.
pub(super) fn rules(terminal: Terminal) -> io::Result<()> {
    let mut out = terminal.stdout().lock();
    for (kind, title) in [
        ("texture", "Texture rules"),
        ("offset", "Offset rules"),
        ("gradient", "Gradient rules"),
    ] {
        section(&mut out, title)?;
        for (id, _) in Search::supported_rules().filter(|(_, family)| *family == kind) {
            writeln!(out, "  {ACCENT}{id}{ACCENT:#}")?;
        }
    }
    Ok(())
}

/// Adds context to an error while writing regular command output.
pub(super) fn output_error(error: io::Error) -> String {
    format!("could not write terminal output: {error}")
}
