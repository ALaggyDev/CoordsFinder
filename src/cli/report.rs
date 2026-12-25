//! Search summaries, progress, and streamed results.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use coordsfinder::config::ScanOrder;
use coordsfinder::search::{InputFormat, Search, plan::PlanSummary};
use coordsfinder::types::Match;

pub(super) struct Reporter {
    pub(super) started: Instant,
    last_progress: Mutex<Instant>,
    pub(super) results: Mutex<Results>,
    total_items: usize,
    verbose: bool,
    resolves_height: bool,
}

pub(super) struct Results {
    pub(super) count: u64,
    file: Option<File>,
    pub(super) error: Option<String>,
}

impl Reporter {
    pub(super) fn new(
        total_items: usize,
        verbose: bool,
        resolves_height: bool,
        output_path: Option<&PathBuf>,
    ) -> Result<Self, String> {
        let started = Instant::now();
        let output = output_path
            .map(|path| {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|error| {
                        format!("could not open output file {}: {error}", path.display())
                    })
            })
            .transpose()?;
        Ok(Self {
            started,
            last_progress: Mutex::new(started),
            results: Mutex::new(Results {
                count: 0,
                file: output,
                error: None,
            }),
            total_items,
            verbose,
            resolves_height,
        })
    }

    pub(super) fn report_matches(&self, matches: &[Match], cancelled: &AtomicBool) {
        let mut results = self.results.lock().unwrap();
        if results.error.is_some() {
            return;
        }
        let write_matches = |output: &mut dyn Write| -> io::Result<()> {
            for m in matches {
                let y = if self.resolves_height {
                    m.y.to_string()
                } else {
                    "?".to_owned()
                };
                writeln!(
                    output,
                    "Found with {} mismatch(es)! ({}, {y}, {}), direction {}",
                    m.mismatches, m.x, m.z, m.direction
                )?;
            }
            output.flush()
        };
        let result = write_matches(&mut io::stdout().lock())
            .map_err(|error| format!("could not write matches to stdout: {error}"))
            .and_then(|()| {
                if let Some(file) = &mut results.file {
                    write_matches(file).map_err(|error| {
                        format!("could not write matches to output file: {error}")
                    })?;
                }
                Ok(())
            });
        match result {
            Ok(()) => results.count += matches.len() as u64,
            Err(error) => {
                results.error = Some(error);
                cancelled.store(true, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn report_progress(&self, candidates: u64, completed: usize, unit: &str) {
        let now = Instant::now();
        let mut last = self.last_progress.lock().unwrap();
        if !self.verbose && now.duration_since(*last) < Duration::from_secs(1) {
            return;
        }
        let elapsed = self.started.elapsed().as_secs_f64();
        let average_item_seconds = elapsed / completed.max(1) as f64;
        eprintln!(
            "Progress: {completed}/{} work items, {:.3} M {unit}/s, {:.3} s/work item, {} match(es).",
            self.total_items,
            candidates as f64 / elapsed / 1_000_000.0,
            average_item_seconds,
            self.results.lock().unwrap().count
        );
        *last = now;
    }
}

pub(super) fn describe_plan(label: &str, plan: PlanSummary) -> String {
    match plan {
        PlanSummary::Tiles {
            items,
            candidates,
            saturated,
        } => {
            let candidates = if saturated {
                format!(">= {candidates} (display saturated)")
            } else {
                candidates.to_string()
            };
            format!("{label} plan has {items} work items and {candidates} candidates.")
        }
        PlanSummary::OffsetPrefixes { items } => format!(
            "CPU bit lifting uses {items} low-16-bit X work items. Tile order does not apply."
        ),
    }
}

pub(super) fn describe_search(search: &Search) -> String {
    let config = search.settings();
    let info = search.info();
    let format = match info.format {
        InputFormat::Legacy => "legacy config",
        InputFormat::Toml => "schema v2 TOML",
        InputFormat::Json => "schema v2 JSON",
    };
    let order = match config.order {
        ScanOrder::Linear => "linear",
        ScanOrder::Spiral => "spiral",
        ScanOrder::ReverseSpiral => "reverse-spiral",
    };
    let version = info
        .game_version
        .as_ref()
        .map(|version| format!(" {version}"))
        .unwrap_or_default();
    let mut summary = format!(
        "Loaded {} ({format}) for Minecraft {}{version}.",
        info.source.display(),
        info.edition
    );
    for (label, rule, count) in [
        ("Faces", &info.texture_rule, info.face_observations),
        ("Offsets", &info.offset_rule, info.offset_observations),
        ("Gradients", &info.gradient_rule, info.gradient_observations),
    ] {
        if count > 0 {
            let rule = rule.as_deref().unwrap_or_default();
            summary.push_str(&format!("\n{label}   {count} observation(s) using {rule}"));
        }
    }
    let y = if info.resolves_height {
        format!("[{}, {})", config.y_range.start, config.y_range.end)
    } else {
        "unknown".to_owned()
    };
    summary.push_str(&format!(
        "\nOrigin bounds   X [{}, {})  Y {y}  Z [{}, {})\nHeadings {:?}   Error budget {} block(s)   Tile order {order}",
        config.x_range.start, config.x_range.end, config.z_range.start, config.z_range.end,
        config.headings, config.max_errors,
    ));
    if info.format == InputFormat::Legacy && info.offset_observations > 0 {
        summary.push_str("\nLegacy offsets must match exactly.");
    }
    summary
}
