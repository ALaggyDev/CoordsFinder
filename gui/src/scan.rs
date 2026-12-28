use std::fs::File;
use std::io::{self, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use coordsfinder::backend::cpu::CpuScanner;
use coordsfinder::search::Search;
use coordsfinder::search::plan::PlanSummary;
use coordsfinder::types::Match;

use crate::task::Task;

pub const PREVIEW_LIMIT: usize = 10_000;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

impl Backend {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Cpu, Self::Gpu];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPU",
            Self::Gpu => "GPU",
        }
    }
}

#[derive(Clone, Copy)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub plan: PlanSummary,
    pub started: Instant,
}

impl Progress {
    pub fn unit(self) -> &'static str {
        match self.plan {
            PlanSummary::Tiles {
                saturated: true, ..
            } => "tiles",
            _ => self.plan.progress_unit(),
        }
    }

    pub fn rate(self, elapsed: Duration) -> Option<f64> {
        (!elapsed.is_zero() && self.done > 0).then(|| self.done as f64 / elapsed.as_secs_f64())
    }

    pub fn remaining(self, elapsed: Duration) -> Option<Duration> {
        Duration::try_from_secs_f64(
            self.total.saturating_sub(self.done) as f64 / self.rate(elapsed)?,
        )
        .ok()
    }
}

#[derive(Clone, Default)]
pub struct ScanStatus {
    pub device: Option<String>,
    pub fallback: Option<String>,
    pub progress: Option<Progress>,
    pub count: u64,
    pub finished: Option<Instant>,
}

impl ScanStatus {
    pub fn elapsed(&self) -> Option<Duration> {
        let progress = self.progress?;
        Some(
            self.finished
                .unwrap_or_else(Instant::now)
                .duration_since(progress.started),
        )
    }
}

#[derive(Default)]
struct Updates {
    status: ScanStatus,
    rows: Vec<Match>,
}

pub struct ScanJob {
    updates: Arc<Mutex<Updates>>,
    cancelled: Arc<AtomicBool>,
    task: Task<ScanResult>,
}

pub struct ScanResult {
    pub cancelled: bool,
    csv: File,
}

impl ScanJob {
    pub fn start(search: Arc<Search>, backend: Backend) -> Result<Self, String> {
        let updates = Arc::new(Mutex::new(Updates::default()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_updates = Arc::clone(&updates);
        let worker_cancelled = Arc::clone(&cancelled);
        let task = Task::start("scan", move || {
            run(&search, backend, &worker_updates, &worker_cancelled)
        })?;
        Ok(Self {
            updates,
            cancelled,
            task,
        })
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn cancelling(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn poll(
        &self,
        preview: &mut Vec<Match>,
    ) -> (ScanStatus, Option<Result<ScanResult, String>>) {
        let result = self.task.poll();
        let mut updates = self
            .updates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        preview.append(&mut updates.rows);
        (updates.status.clone(), result)
    }
}

impl Drop for ScanJob {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl ScanResult {
    pub fn export(&self, path: PathBuf) -> Result<Task<PathBuf>, String> {
        let mut csv = self.csv.try_clone().map_err(spool_error)?;
        Task::start("CSV export", move || {
            export_csv(&mut csv, &path)
                .map_err(|error| format!("Could not save {}: {error}", path.display()))?;
            Ok(path)
        })
    }
}

fn export_csv(csv: &mut File, path: &Path) -> io::Result<()> {
    let directory = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut output = tempfile::NamedTempFile::new_in(directory)?;
    csv.rewind()?;
    io::copy(csv, &mut output)?;
    output.persist(path)?;
    Ok(())
}

fn spool_error(error: io::Error) -> String {
    format!("Could not store scan results: {error}")
}

fn run(
    search: &Search,
    backend: Backend,
    updates: &Mutex<Updates>,
    cancelled: &AtomicBool,
) -> Result<ScanResult, String> {
    let mut csv = BufWriter::new(tempfile::tempfile().map_err(spool_error)?);
    writeln!(csv, "x,y,z,heading,mismatches").map_err(spool_error)?;
    let resolves_height = search.info().resolves_height;
    let is_cancelled = || cancelled.load(Ordering::Relaxed);
    let mut write_error = None;
    let sink = |batch: &[Match]| {
        if batch.is_empty() || write_error.is_some() {
            return;
        }
        if let Err(error) = write_matches(&mut csv, batch, resolves_height) {
            write_error = Some(error);
            cancelled.store(true, Ordering::Relaxed);
            return;
        }
        let mut updates = updates.lock().unwrap();
        let remaining = (PREVIEW_LIMIT as u64).saturating_sub(updates.status.count) as usize;
        updates
            .rows
            .extend_from_slice(&batch[..batch.len().min(remaining)]);
        updates.status.count += batch.len() as u64;
    };
    let scan = execute(search, backend, updates, sink, is_cancelled);
    updates.lock().unwrap().status.finished = Some(Instant::now());
    if let Some(error) = write_error {
        return Err(spool_error(error));
    }
    scan?;
    let csv = csv
        .into_inner()
        .map_err(|error| spool_error(error.into_error()))?;
    Ok(ScanResult {
        cancelled: is_cancelled(),
        csv,
    })
}

fn write_matches(out: &mut impl Write, matches: &[Match], resolves_height: bool) -> io::Result<()> {
    for m in matches {
        write!(out, "{},", m.x)?;
        if resolves_height {
            write!(out, "{}", m.y)?;
        }
        writeln!(out, ",{},{},{}", m.z, m.direction, m.mismatches)?;
    }
    Ok(())
}

fn execute(
    search: &Search,
    backend: Backend,
    updates: &Mutex<Updates>,
    sink: impl FnMut(&[Match]) + Send,
    cancelled: impl Fn() -> bool + Sync,
) -> Result<(), String> {
    if cancelled() {
        return Ok(());
    }
    if backend != Backend::Cpu {
        let gpu = search.prepare_gpu().and_then(|plan| {
            let scanner = plan.open()?;
            Ok((plan, scanner))
        });
        if cancelled() {
            return Ok(());
        }
        match gpu {
            Ok((plan, scanner)) => {
                let device = format!(
                    "{} ({:?})",
                    scanner.adapter_name(),
                    scanner.adapter_backend()
                );
                let progress = report_progress(updates, plan.summary(), device);
                return plan.scan(&scanner, sink, progress, cancelled);
            }
            Err(error) if backend == Backend::Gpu => return Err(error),
            Err(error) => {
                updates.lock().unwrap().status.fallback =
                    Some(format!("GPU unavailable. Using CPU. {error}"))
            }
        }
    }
    let threads = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let scanner = CpuScanner::new(threads)?;
    let plan = search.prepare_cpu()?;
    let device = format!("CPU (up to {threads} workers)");
    let progress = report_progress(updates, plan.summary(), device);
    plan.scan(&scanner, sink, progress, cancelled);
    Ok(())
}

fn report_progress(
    updates: &Mutex<Updates>,
    plan: PlanSummary,
    device: String,
) -> impl FnMut(u64, usize) + '_ {
    let candidate_total = match plan {
        PlanSummary::Tiles {
            candidates,
            saturated: false,
            ..
        } => Some(candidates),
        _ => None,
    };
    let total = candidate_total.unwrap_or(plan.total_items() as u64);
    let started = Instant::now();
    let mut state = updates.lock().unwrap();
    state.status.device = Some(device);
    state.status.progress = Some(Progress {
        done: 0,
        total,
        plan,
        started,
    });
    drop(state);

    move |candidates, completed| {
        let done = candidate_total
            .map_or(completed as u64, |_| candidates)
            .min(total);
        updates.lock().unwrap().status.progress = Some(Progress {
            done,
            total,
            plan,
            started,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn cpu_scan_exports_matches_beyond_the_preview() {
        let search = Search::parse(
            r#"
schema = 2
[game]
edition = "java"
game_version = "1.21.11"
texture_rule = "java/vanilla-v3"
[search]
x_range = [0, 10100]
y_range = 0
z_range = [0, 1]
max_errors = 1
[[faces]]
pos = [0, 0, 0]
block = "minecraft:dirt"
face = "up"
turn = 0
"#,
            "preview.toml",
        )
        .unwrap();
        let updates = Mutex::new(Updates::default());
        let mut result = run(&search, Backend::Cpu, &updates, &AtomicBool::new(false)).unwrap();
        assert!(!result.cancelled);
        let updates = updates.into_inner().unwrap();
        assert_eq!(updates.rows.len(), PREVIEW_LIMIT);
        assert_eq!(updates.status.count, 10_100);
        let progress = updates.status.progress.unwrap();
        assert_eq!((progress.done, progress.total), (10_100, 10_100));

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("matches.csv");
        export_csv(&mut result.csv, &path).unwrap();
        let csv = fs::read_to_string(path).unwrap();
        assert_eq!(csv.lines().next(), Some("x,y,z,heading,mismatches"));
        assert_eq!(csv.lines().count(), 10_101);
    }

    #[test]
    fn offset_scan_leaves_unknown_height_blank_in_csv() {
        let search =
            Search::parse(include_str!("../../tests/offsets.conf"), "offsets.conf").unwrap();
        let updates = Mutex::new(Updates::default());
        let mut result = run(&search, Backend::Cpu, &updates, &AtomicBool::new(false)).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("matches.csv");
        export_csv(&mut result.csv, &path).unwrap();
        let csv = fs::read_to_string(path).unwrap();
        assert!(csv.lines().any(|row| row == "12541022,,10457150,0,0"));
    }
}
