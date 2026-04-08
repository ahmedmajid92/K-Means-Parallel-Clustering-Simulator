// =============================================================================
// worker.rs — Background Computation Thread
// =============================================================================
//
// This module implements the producer-consumer pattern for offloading heavy
// K-Means computation to a background thread, keeping the UI responsive.
//
// Architecture:
//   UI Thread ──[WorkerCommand]──► mpsc channel ──► Worker Thread
//   UI Thread ◄──[WorkerResult]──◄ mpsc channel ◄── Worker Thread
//
// When the user clicks "Run Comparison":
//   1. UI sends a WorkerCommand::RunComparison with all parameters.
//   2. Worker generates shared K-Means++ centroids (ensures fair comparison).
//   3. Worker runs sequential K-Means → sends SequentialDone result.
//   4. Worker runs parallel K-Means → computes Parhami metrics → sends ParallelDone.
//   5. UI polls results each frame via non-blocking try_recv().
//
// Why channels instead of Arc<Mutex<>>?
//   - The UI thread never blocks waiting for a lock.
//   - The worker thread exclusively owns computation data — no contention.
//   - Message passing naturally serializes sequential-then-parallel order.
// =============================================================================

use std::sync::mpsc;
use std::thread;

use crate::data::{ClusterResult, Point, kmeans_plus_plus_init};
use crate::kmeans::{kmeans_parallel, kmeans_sequential};
use crate::metrics::RunMetrics;

// =============================================================================
// Message Types
// =============================================================================

/// Command sent from the UI thread to the background worker.
///
/// Contains all parameters needed to run a full sequential + parallel comparison.
/// The points are cloned from the UI state so the worker owns them exclusively.
pub enum WorkerCommand {
    RunComparison {
        points: Vec<Point>,    // Data points to cluster
        k: usize,             // Number of clusters
        iterations: usize,    // Fixed iteration count
        num_threads: usize,   // Thread count for parallel run (p)
        overlap_pct: f64,     // Overlap fraction for redundancy injection (0.0–0.5)
    },
}

/// Result sent from the background worker back to the UI thread.
///
/// Two messages are sent per comparison: SequentialDone first, then ParallelDone.
/// The UI uses these to update the display progressively.
pub enum WorkerResult {
    /// Sequential run completed — provides timing and work count.
    SequentialDone {
        #[allow(dead_code)]
        result: ClusterResult,       // Final cluster assignments (kept for potential future use)
        time: std::time::Duration,   // T(1): sequential wall-clock time
        work: u64,                   // W(1): total distance calculations
    },
    /// Parallel run completed — provides results, timing, work count, and all metrics.
    ParallelDone {
        result: ClusterResult,       // Final cluster assignments (displayed in scatter plot)
        time: std::time::Duration,   // T(p): parallel wall-clock time
        work: u64,                   // W(p): total distance calculations (includes redundancy)
        metrics: RunMetrics,         // All five Parhami metrics computed from the comparison
    },
}

// =============================================================================
// Worker Handle
// =============================================================================

/// A handle to the background worker thread, holding both channel endpoints.
///
/// The UI uses `cmd_sender` to dispatch commands and `result_receiver` to
/// poll for results each frame.
pub struct WorkerHandle {
    pub cmd_sender: mpsc::Sender<WorkerCommand>,
    pub result_receiver: mpsc::Receiver<WorkerResult>,
}

impl WorkerHandle {
    /// Spawn the background worker thread.
    ///
    /// The worker runs in an infinite loop, waiting for commands on the channel.
    /// For each RunComparison command, it:
    ///   1. Generates shared initial centroids via K-Means++ (ensures both runs
    ///      start from the same state for a fair timing comparison).
    ///   2. Runs sequential K-Means and sends the result.
    ///   3. Runs parallel K-Means and sends the result with computed metrics.
    ///   4. Calls `ctx.request_repaint()` to wake the UI thread after each result.
    ///
    /// # Arguments
    /// - `ctx`: egui Context clone, used to request UI repaints from the worker thread.
    pub fn spawn(ctx: egui::Context) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (res_tx, res_rx) = mpsc::channel::<WorkerResult>();

        thread::spawn(move || {
            // Block until a command arrives; loop exits when the sender is dropped
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCommand::RunComparison {
                        points,
                        k,
                        iterations,
                        num_threads,
                        overlap_pct,
                    } => {
                        // Generate shared initial centroids for BOTH runs.
                        // This is critical: if each run used different initial centroids,
                        // the timing comparison would be unfair.
                        let init_centroids = kmeans_plus_plus_init(&points, k);

                        // ---- Phase 1: Sequential Run ----
                        let (seq_result, t1, w1) =
                            kmeans_sequential(&points, k, iterations, Some(&init_centroids));

                        // Send sequential results to UI immediately
                        let _ = res_tx.send(WorkerResult::SequentialDone {
                            result: seq_result,
                            time: t1,
                            work: w1,
                        });
                        ctx.request_repaint(); // Wake UI to show "Sequential done"

                        // ---- Phase 2: Parallel Run ----
                        let (par_result, tp, wp) = kmeans_parallel(
                            &points,
                            k,
                            iterations,
                            num_threads,
                            overlap_pct,
                            Some(&init_centroids),
                        );

                        // Compute all Parhami metrics from the raw measurements
                        let metrics = RunMetrics::calculate(num_threads, w1, wp, t1, tp);

                        // Send parallel results + metrics to UI
                        let _ = res_tx.send(WorkerResult::ParallelDone {
                            result: par_result,
                            time: tp,
                            work: wp,
                            metrics,
                        });
                        ctx.request_repaint(); // Wake UI to show final results
                    }
                }
            }
        });

        WorkerHandle {
            cmd_sender: cmd_tx,
            result_receiver: res_rx,
        }
    }
}
