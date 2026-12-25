//! Multithreaded scheduling for CPU scan tiles.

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
        let next_item = AtomicUsize::new(0);

        // Callbacks are serialized so callers can use ordinary FnMut state and
        // batches from different workers never interleave on stdout.
        let sink = Mutex::new(sink);
        let progress = Mutex::new((progress, 0_u64, 0_usize));
        let worker_count = cmp::min(self.threads, plan.total_items());

        thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let mut emit = |found| sink.lock().unwrap()(&[found]);
                    while !cancelled() {
                        let work_num = next_item.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = plan.work_item(work_num) else {
                            break;
                        };

                        scan_item(&item, &mut emit);

                        // A cancelled partial tile is not counted as complete.
                        if cancelled() {
                            break;
                        }
                        let mut state = progress.lock().unwrap();
                        let (report, candidates, completed) = &mut *state;
                        *candidates = candidates.saturating_add(candidate_count(&item).0);
                        *completed += 1;
                        report(*candidates, *completed);
                    }
                });
            }
        });
    }
}
