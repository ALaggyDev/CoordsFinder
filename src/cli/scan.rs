//! Backend selection, scan lifecycle, and progress display.

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use coordsfinder::backend::{cpu::CpuScanner, gpu::GpuScanner};
use coordsfinder::search::plan::PlanSummary;
use coordsfinder::search::{CpuPlan, GpuPlan, Search};
use coordsfinder::types::Match;
use indicatif::{FormattedDuration, ProgressBar, ProgressDrawTarget, ProgressStyle};

use super::report::{self, ACCENT, SUCCESS, Terminal, WARNING};
use super::results::Results;
use super::{Backend, ProgressMode, ScanOptions};

enum Scanner<'a> {
    Cpu(CpuPlan<'a>, CpuScanner),
    Gpu(GpuPlan<'a>, Box<GpuScanner>),
}

impl Scanner<'_> {
    /// Displays the selected device and returns the work totals for progress.
    fn report(&self, terminal: Terminal, output: Option<&Path>) -> io::Result<PlanSummary> {
        let mut out = terminal.stderr().lock();
        let (device, plan) = match self {
            Self::Cpu(plan, scanner) => (
                format!("CPU  ·  up to {} workers", scanner.threads()),
                plan.summary(),
            ),
            Self::Gpu(plan, scanner) => (
                format!(
                    "{}  ·  wgpu/{:?}",
                    scanner.adapter_name(),
                    scanner.adapter_backend()
                ),
                plan.summary(),
            ),
        };
        report::field(&mut out, "Device", device)?;
        if let Some(path) = output {
            report::field(&mut out, "Append to", path.display())?;
        }
        report::plan(&mut out, "Work", plan)?;
        Ok(plan)
    }
}

/// Selects the requested scanner and explains automatic CPU fallback.
fn select<'a>(
    search: &'a Search,
    options: &ScanOptions,
    terminal: Terminal,
) -> Result<Scanner<'a>, String> {
    if options.backend != Backend::Cpu {
        let gpu = match search.prepare_gpu() {
            Ok(plan) => {
                let startup =
                    show_gpu_startup(options.progress, terminal).map_err(report::output_error)?;
                let scanner = plan.open();
                if let Some(startup) = startup {
                    startup.finish_and_clear();
                }
                scanner.map(|scanner| Scanner::Gpu(plan, Box::new(scanner)))
            }
            Err(reason) => Err(reason),
        };
        match gpu {
            Ok(scanner) => return Ok(scanner),
            Err(reason) if options.backend == Backend::Gpu => return Err(reason),
            Err(reason) => {
                writeln!(
                    terminal.stderr(),
                    "  {WARNING}GPU unavailable{WARNING:#}  {reason}. Using CPU."
                )
                .map_err(report::output_error)?;
            }
        }
    }
    let threads = options
        .threads
        .or_else(|| std::thread::available_parallelism().ok());
    Ok(Scanner::Cpu(
        search.prepare_cpu()?,
        CpuScanner::new(threads.map_or(1, std::num::NonZeroUsize::get))?,
    ))
}

/// Shows GPU startup status before opening the device can block.
fn show_gpu_startup(mode: ProgressMode, terminal: Terminal) -> io::Result<Option<ProgressBar>> {
    const MESSAGE: &str = "Initializing GPU…";
    if mode != ProgressMode::Auto || !Terminal::supports_interaction() {
        let mut out = terminal.stderr().lock();
        report::field(&mut out, "Device", MESSAGE)?;
        out.flush()?;
        return Ok(None);
    }

    let template = if terminal.stderr_has_color() {
        "  {prefix:13.dim} {spinner:.cyan} {msg}"
    } else {
        "  {prefix:13} {spinner} {msg}"
    };
    let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr())
        .with_style(ProgressStyle::with_template(template).expect("valid startup template"))
        .with_prefix("Device")
        .with_message(MESSAGE);
    bar.tick();
    bar.enable_steady_tick(Duration::from_millis(100));
    Ok(Some(bar))
}

/// Runs a prepared search, streaming matches and honoring Ctrl+C.
pub(super) fn run(
    search: &Search,
    options: &ScanOptions,
    terminal: Terminal,
) -> Result<ExitCode, String> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&cancelled);
    ctrlc::set_handler(move || signal.store(true, Ordering::Relaxed))
        .map_err(|error| format!("could not install interrupt handler: {error}"))?;
    let is_cancelled = || cancelled.load(Ordering::Relaxed);

    report::section(&mut terminal.stderr(), "Scan").map_err(report::output_error)?;
    let scanner = select(search, options, terminal)?;
    if is_cancelled() {
        writeln!(terminal.stderr(), "{WARNING}Scan cancelled{WARNING:#}")
            .map_err(report::output_error)?;
        return Ok(ExitCode::from(130));
    }
    let mut results = Results::new(
        terminal,
        options.output.as_deref(),
        options.format,
        search.info().resolves_height,
    )?;
    let plan = scanner
        .report(terminal, options.output.as_deref())
        .map_err(report::output_error)?;
    let mut progress = Progress::new(options.progress, search.settings().verbose, plan, terminal);
    let shared_bar = if io::stdout().is_terminal() {
        progress.bar().cloned()
    } else {
        None
    };
    let count = AtomicU64::new(0);
    let mut write_error = None;
    let sink = |batch: &[Match]| {
        if batch.is_empty() || write_error.is_some() {
            return;
        }
        let written = match &shared_bar {
            Some(bar) => {
                if results.count() == 0 {
                    // Keep the gap in the redraw so later result rows stay together.
                    bar.set_prefix("\n");
                }
                bar.suspend(|| results.write(batch))
            }
            None => results.write(batch),
        };
        if let Err(error) = written {
            write_error = Some(error);
            cancelled.store(true, Ordering::Relaxed);
        } else {
            count.store(results.count(), Ordering::Relaxed);
        }
    };
    let update = |candidates, completed| {
        progress.update(candidates, completed, count.load(Ordering::Relaxed));
    };
    let scan_result = match scanner {
        Scanner::Cpu(plan, scanner) => {
            plan.scan(&scanner, sink, update, is_cancelled);
            Ok(())
        }
        Scanner::Gpu(plan, scanner) => plan.scan(&scanner, sink, update, is_cancelled),
    };
    progress.clear();
    if let Some(error) = write_error {
        return Err(error);
    }
    scan_result?;

    let elapsed = progress.started.elapsed().as_secs_f64();
    let count = results.count();
    let matches = if count == 1 { "match" } else { "matches" };
    if is_cancelled() {
        writeln!(
            terminal.stderr(),
            "\n{WARNING}Scan cancelled{WARNING:#}  {count} {matches} in {elapsed:.2}s"
        )
        .map_err(report::output_error)?;
        Ok(ExitCode::from(130))
    } else {
        writeln!(
            terminal.stderr(),
            "\n{SUCCESS}Scan complete{SUCCESS:#}  {count} {matches} in {elapsed:.2}s"
        )
        .map_err(report::output_error)?;
        Ok(ExitCode::SUCCESS)
    }
}

enum Display {
    Live(ProgressBar),
    Log(Duration),
    Off,
}

struct Progress {
    display: Display,
    plan: PlanSummary,
    started: Instant,
    last_update: Instant,
    terminal: Terminal,
}

impl Progress {
    /// Chooses an animated terminal bar, periodic log output, or silence.
    fn new(mode: ProgressMode, verbose: bool, plan: PlanSummary, terminal: Terminal) -> Self {
        let started = Instant::now();
        let display = match mode {
            ProgressMode::Off => Display::Off,
            ProgressMode::Auto if Terminal::supports_interaction() && !verbose => {
                let template = if terminal.stderr_has_color() {
                    "{prefix}  {spinner:.cyan} {elapsed_precise:.dim} elapsed · {msg}  \n  {wide_bar:.cyan/dim} {percent:>3}%  "
                } else {
                    "{prefix}  {spinner} {elapsed_precise} elapsed · {msg}  \n  {wide_bar} {percent:>3}%  "
                };
                let style = ProgressStyle::with_template(template)
                    .expect("valid progress template")
                    .progress_chars("━╸┄")
                    .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏✓");
                let bar = ProgressBar::with_draw_target(
                    Some(work_progress(plan, 0, 0).1),
                    ProgressDrawTarget::stderr(),
                )
                .with_style(style)
                .with_message("ETA --:--:-- · 0 matches · Ctrl+C to stop");
                bar.enable_steady_tick(Duration::from_millis(100));
                Display::Live(bar)
            }
            ProgressMode::Auto | ProgressMode::Log if verbose => Display::Log(Duration::ZERO),
            ProgressMode::Auto | ProgressMode::Log => Display::Log(Duration::from_secs(1)),
        };
        Self {
            display,
            plan,
            started,
            last_update: started,
            terminal,
        }
    }

    /// Provides the live bar so result writes can briefly suspend its redraw.
    fn bar(&self) -> Option<&ProgressBar> {
        match &self.display {
            Display::Live(bar) => Some(bar),
            _ => None,
        }
    }

    /// Advances the display using cumulative values reported by the backend.
    fn update(&mut self, candidates: u64, completed: usize, matches: u64) {
        let interval = match &self.display {
            Display::Live(_) => Duration::from_millis(100),
            Display::Log(interval) => *interval,
            Display::Off => return,
        };
        let now = Instant::now();
        if now.duration_since(self.last_update) < interval {
            return;
        }
        self.last_update = now;
        let elapsed = now.duration_since(self.started);
        let rate = candidates as f64 / elapsed.as_secs_f64().max(f64::EPSILON) / 1_000_000.0;
        let unit = self.plan.progress_unit();
        let (done, total) = work_progress(self.plan, candidates, completed);
        let eta = remaining_time(elapsed, done, total).map_or_else(
            || "--:--:--".to_owned(),
            |eta| FormattedDuration(eta).to_string(),
        );
        let label = if matches == 1 { "match" } else { "matches" };
        let stats = format_args!("ETA {eta} · {rate:.2}M {unit}/s · {matches} {label}");
        match &self.display {
            Display::Live(bar) => {
                bar.set_position(done);
                bar.set_message(stats.to_string());
            }
            Display::Log(_) => {
                // Keep a log line from interrupting coordinates on the same terminal.
                let _stdout = io::stdout().lock();
                let _ = writeln!(
                    self.terminal.stderr(),
                    "{ACCENT}Progress{ACCENT:#}  {completed}/{} work items  ·  {} elapsed  ·  {stats}",
                    self.plan.total_items(),
                    FormattedDuration(elapsed),
                );
            }
            Display::Off => {}
        }
    }

    /// Removes the transient bar before printing the outcome.
    fn clear(&self) {
        if let Some(bar) = self.bar() {
            bar.finish_and_clear();
        }
    }
}

/// Uses candidate counts for tiled scans and completed work items when a candidate total is unavailable.
fn work_progress(plan: PlanSummary, candidates: u64, completed: usize) -> (u64, u64) {
    match plan {
        PlanSummary::Tiles {
            candidates: total,
            saturated: false,
            ..
        } => (candidates.min(total), total),
        _ => (completed as u64, plan.total_items() as u64),
    }
}

/// Projects the observed average throughput over the remaining work.
fn remaining_time(elapsed: Duration, done: u64, total: u64) -> Option<Duration> {
    if done == 0 {
        return None;
    }
    let seconds = elapsed.as_secs_f64() * (total.saturating_sub(done) as f64 / done as f64);
    Duration::try_from_secs_f64(seconds).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that partial tiles contribute according to their candidate count.
    #[test]
    fn estimates_tiled_progress_by_candidates() {
        let plan = PlanSummary::Tiles {
            items: 2,
            candidates: 200,
            saturated: false,
        };
        let (done, total) = work_progress(plan, 50, 1);
        assert_eq!((done, total), (50, 200));
        assert_eq!(
            remaining_time(Duration::from_secs(4), done, total),
            Some(Duration::from_secs(12))
        );
    }

    /// Checks that a saturated candidate total still has a meaningful ETA.
    #[test]
    fn estimates_saturated_progress_by_work_items() {
        let plan = PlanSummary::Tiles {
            items: 100,
            candidates: u64::MAX,
            saturated: true,
        };
        let (done, total) = work_progress(plan, u64::MAX, 50);
        assert_eq!((done, total), (50, 100));
        assert_eq!(
            remaining_time(Duration::from_secs(4), done, total),
            Some(Duration::from_secs(4))
        );
    }

    /// Checks that no estimate is shown before the first completed work.
    #[test]
    fn waits_for_work_before_estimating() {
        assert_eq!(remaining_time(Duration::from_secs(4), 0, 200), None);
    }
}
