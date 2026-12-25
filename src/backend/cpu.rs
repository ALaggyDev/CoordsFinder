//! Multithreaded scheduling for CPU work items.

use std::cmp;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::search::plan::{ScanPlan, WorkItem, candidate_count};
use crate::types::Match;

/// A reusable CPU scanner with a fixed number of worker threads.
pub struct CpuScanner {
    threads: usize,
}

impl CpuScanner {
    /// Creates a scanner that may run up to `threads` workers concurrently.
    pub fn new(threads: usize) -> Result<Self, String> {
        if threads == 0 {
            return Err("CPU thread count must be positive".to_owned());
        }
        Ok(Self { threads })
    }

    /// Returns the configured maximum worker count.
    pub fn threads(&self) -> usize {
        self.threads
    }

    pub(crate) fn scan_tiles(
        &self,
        plan: &ScanPlan<'_>,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: &(impl Fn() -> bool + Sync),
        scan_item: impl Fn(&WorkItem, &mut dyn FnMut(Match)) + Sync,
    ) {
        self.scan_items(
            plan.total_items(),
            sink,
            progress,
            cancelled,
            |index, emit| {
                let item = plan
                    .work_item(index)
                    .expect("index is within the tile plan");
                scan_item(&item, emit);
                candidate_count(&item).0
            },
        );
    }

    /// Each completed item returns how many candidates or prefixes it covered.
    pub(crate) fn scan_items(
        &self,
        total_items: usize,
        sink: impl FnMut(&[Match]) + Send,
        progress: impl FnMut(u64, usize) + Send,
        cancelled: &(impl Fn() -> bool + Sync),
        scan_item: impl Fn(usize, &mut dyn FnMut(Match)) -> u64 + Sync,
    ) {
        let next_item = AtomicUsize::new(0);

        // Callbacks are serialized so callers can use ordinary FnMut state and
        // batches from different workers never interleave on stdout.
        let sink = Mutex::new(sink);
        let progress = Mutex::new((progress, 0_u64, 0_usize));
        let worker_count = cmp::min(self.threads, total_items);

        thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let mut emit = |found| sink.lock().unwrap()(&[found]);
                    while !cancelled() {
                        let work_num = next_item.fetch_add(1, Ordering::Relaxed);
                        if work_num >= total_items {
                            break;
                        }

                        let covered = scan_item(work_num, &mut emit);

                        // A cancelled partial item is not counted as complete.
                        if cancelled() {
                            break;
                        }
                        let mut state = progress.lock().unwrap();
                        let (report, total_covered, completed) = &mut *state;
                        *total_covered = total_covered.saturating_add(covered);
                        *completed += 1;
                        report(*total_covered, *completed);
                    }
                });
            }
        });
    }
}
