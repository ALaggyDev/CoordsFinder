use std::fmt::{Display, Write};
use std::time::Duration;

use coordsfinder::config::{IntRange, ScanOrder};
use coordsfinder::search::plan::PlanSummary;
use coordsfinder::search::{InputFormat, Search};

use crate::format;
use crate::scan::{Backend, ScanStatus};

pub fn report(
    search: &Search,
    backend: Backend,
    status: &ScanStatus,
    phase: &str,
    error: Option<&str>,
) -> String {
    let info = search.info();
    let settings = search.settings();
    let mut text = format!(
        "CoordsFinder {}\n\nSearch configuration\n",
        coordsfinder::VERSION
    );
    field(&mut text, "Input", info.source.display());
    field(&mut text, "Format", input_format(info.format));
    field(&mut text, "Edition", info.edition);
    if let Some(version) = &info.game_version {
        field(&mut text, "Minecraft version", version);
    }
    let y = if info.resolves_height {
        interval(settings.y_range)
    } else {
        "unknown".into()
    };
    field(
        &mut text,
        "Bounds",
        format_args!(
            "X {}  Y {y}  Z {}",
            interval(settings.x_range),
            interval(settings.z_range)
        ),
    );
    let headings = settings
        .headings
        .iter()
        .map(|heading| format!("{heading}°"))
        .collect::<Vec<_>>()
        .join(", ");
    field(&mut text, "Headings", headings);
    field(&mut text, "Scan order", scan_order(settings.order));
    field(
        &mut text,
        "Error budget",
        format_args!("{} blocks", settings.max_errors),
    );
    for (label, size) in [
        ("CPU tile size", settings.cpu_tile_size),
        ("GPU tile size", settings.gpu_tile_size),
    ] {
        field(
            &mut text,
            label,
            format_args!("{} × {} (X × Z)", size.x, size.z),
        );
    }

    text.push_str("\nObservations\n");
    for (label, count, rule) in [
        ("Faces", info.face_observations, &info.texture_rule),
        ("Offsets", info.offset_observations, &info.offset_rule),
        ("Gradients", info.gradient_observations, &info.gradient_rule),
    ] {
        if count > 0
            && let Some(rule) = rule
        {
            field(
                &mut text,
                label,
                format_args!("{} / {rule}", format::count(count as u64)),
            );
        }
    }
    if info.format == InputFormat::Legacy && info.offset_observations > 0 {
        field(&mut text, "Note", "Legacy offsets require exact matches.");
    }
    if let Some(warning) = search.warning() {
        field(&mut text, "Warning", warning);
    }

    text.push_str("\nScan\n");
    field(&mut text, "Status", phase);
    field(&mut text, "Requested backend", backend.label());
    if let Some(device) = &status.device {
        field(&mut text, "Device", device);
    }
    if let Some(fallback) = &status.fallback {
        field(&mut text, "GPU fallback", fallback);
    }
    if let Some(progress) = status.progress {
        match progress.plan {
            PlanSummary::Tiles {
                items,
                candidates,
                saturated,
            } => {
                field(
                    &mut text,
                    "Work items",
                    format_args!("{} tiles", format::count(items as u64)),
                );
                if saturated {
                    field(
                        &mut text,
                        "Candidates",
                        format_args!("more than {}", format::count(candidates)),
                    );
                } else {
                    field(&mut text, "Candidates", format::count(candidates));
                }
            }
            PlanSummary::OffsetPrefixes { items } => {
                field(
                    &mut text,
                    "Work items",
                    format_args!(
                        "{} seed prefixes (CPU bit lifting)",
                        format::count(items as u64)
                    ),
                );
            }
        }
        field(
            &mut text,
            "Work completed",
            format_args!(
                "{} / {} {}",
                format::count(progress.done),
                format::count(progress.total),
                progress.unit()
            ),
        );
        if let Some(elapsed) = status.elapsed() {
            field(&mut text, "Elapsed", duration(elapsed));
            if let Some(rate) = progress.rate(elapsed) {
                field(
                    &mut text,
                    "Throughput",
                    format_args!("{} {}/s", format::rate(rate), progress.unit()),
                );
            }
            if status.finished.is_none()
                && let Some(eta) = progress.remaining(elapsed)
            {
                field(&mut text, "Estimated left", duration(eta));
            }
        }
    }
    field(&mut text, "Matches", format::count(status.count));
    if let Some(error) = error {
        field(&mut text, "Error", error);
    }
    text
}

/// Returns a short label for a configuration input format.
pub fn input_format(format: InputFormat) -> &'static str {
    match format {
        InputFormat::Legacy => "Legacy .conf",
        InputFormat::Toml => "Schema v2 TOML",
        InputFormat::Json => "Schema v2 JSON",
    }
}

/// Returns a short label for the tile traversal order.
pub fn scan_order(order: ScanOrder) -> &'static str {
    match order {
        ScanOrder::Linear => "linear",
        ScanOrder::Spiral => "spiral",
        ScanOrder::ReverseSpiral => "reverse spiral",
    }
}

pub fn duration(value: Duration) -> String {
    let seconds = value.as_secs();
    if seconds >= 3600 {
        format!("{}h {:02}m", seconds / 3600, seconds / 60 % 60)
    } else if seconds >= 60 {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{:.1}s", value.as_secs_f64())
    }
}

fn interval(range: IntRange) -> String {
    format!("[{}, {})", range.start, range.end)
}

fn field(text: &mut String, label: &str, value: impl Display) {
    writeln!(text, "  {label:<19} {value}").expect("writing to a String cannot fail");
}
