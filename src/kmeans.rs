// =============================================================================
// kmeans.rs — K-Means Algorithm Engine (Sequential + Parallel)
// =============================================================================
//
// This module implements the K-Means clustering algorithm in two modes:
//
// 1. **Sequential** (`kmeans_sequential`):
//    Uses standard Rust iterators (.iter_mut()) on a single thread.
//    Produces the baseline measurements T(1) and W(1).
//
// 2. **Parallel** (`kmeans_parallel`):
//    Uses Rayon's parallel iterators (.par_iter_mut()) with a custom thread pool.
//    The user controls the number of threads (p) and an optional overlap percentage
//    for redundancy injection.
//    Produces the parallel measurements T(p) and W(p).
//
// Both functions accept optional pre-computed initial centroids so that
// sequential and parallel runs start from identical state (fair comparison).
//
// The redundancy injection mechanism creates overlapping data chunks between
// threads, causing some distance calculations to be performed by multiple
// threads simultaneously — demonstrating Parhami's R(p) > 1 metric.
// =============================================================================

use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::data::{Centroid, ClusterResult, Point, kmeans_plus_plus_init};

// =============================================================================
// Core Helper Functions
// =============================================================================

/// Compute the squared Euclidean distance between a point and a centroid.
///
/// We use squared distance (omitting the square root) because:
/// - It preserves ordering: if d(a,c1)^2 < d(a,c2)^2, then d(a,c1) < d(a,c2).
/// - It avoids the costly sqrt() call in the innermost loop (N * K * I invocations).
///
/// This function is marked #[inline(always)] because it is the hot path of the
/// entire application — every microsecond saved here is multiplied millions of times.
#[inline(always)]
fn distance_sq(p: &Point, c: &Centroid) -> f64 {
    let dx = p.x - c.x;
    let dy = p.y - c.y;
    dx * dx + dy * dy
}

// =============================================================================
// Assignment Step — Sequential
// =============================================================================

/// Assign each point to the nearest centroid using sequential iteration.
///
/// For each point, computes the distance to ALL K centroids and assigns
/// the point to the cluster with the smallest distance.
///
/// **Returns:** The number of distance calculations performed (N * K).
/// This is tracked as "work" for Parhami's W(1) metric.
fn assign_clusters_sequential(points: &mut [Point], centroids: &[Centroid]) -> u64 {
    let k = centroids.len();

    // Standard sequential iteration — single-threaded
    for p in points.iter_mut() {
        let mut best_dist = f64::MAX;
        let mut best_cluster = 0;

        // Compare this point against every centroid
        for (j, c) in centroids.iter().enumerate() {
            let d = distance_sq(p, c);
            if d < best_dist {
                best_dist = d;
                best_cluster = j;
            }
        }
        p.cluster = best_cluster;
    }

    // Total distance calculations: one per (point, centroid) pair
    points.len() as u64 * k as u64
}

// =============================================================================
// Update Step (shared by both sequential and parallel)
// =============================================================================

/// Recompute each centroid as the mean (average) of all points assigned to it.
///
/// This is the "M-step" of K-Means. After points have been reassigned in the
/// assignment step, centroids must move to the center of their new clusters.
///
/// **Note:** This step runs sequentially in both modes because it is a single
/// O(N) pass with simple additions — too lightweight to benefit from parallelization.
fn update_centroids(points: &[Point], k: usize) -> Vec<Centroid> {
    // Accumulators for each cluster's coordinate sum and point count
    let mut sum_x = vec![0.0_f64; k];
    let mut sum_y = vec![0.0_f64; k];
    let mut counts = vec![0_u64; k];

    // Single pass: accumulate sums grouped by cluster assignment
    for p in points.iter() {
        sum_x[p.cluster] += p.x;
        sum_y[p.cluster] += p.y;
        counts[p.cluster] += 1;
    }

    // Compute the mean position for each cluster
    (0..k)
        .map(|i| {
            if counts[i] > 0 {
                Centroid {
                    x: sum_x[i] / counts[i] as f64,
                    y: sum_y[i] / counts[i] as f64,
                }
            } else {
                // Edge case: empty cluster (no points assigned).
                // Rare with K-Means++ initialization, but handled defensively.
                Centroid { x: 0.0, y: 0.0 }
            }
        })
        .collect()
}

// =============================================================================
// Assignment Step — Parallel (Rayon)
// =============================================================================

/// Assign each point to the nearest centroid using Rayon's parallel iteration.
///
/// Identical logic to `assign_clusters_sequential`, but uses `.par_iter_mut()`
/// which automatically splits the work across the Rayon thread pool using
/// work-stealing scheduling.
///
/// **Why this is embarrassingly parallel:**
/// Each point's nearest-centroid computation is completely independent of
/// all other points — no shared mutable state, no synchronization needed.
///
/// **Returns:** The number of distance calculations performed (N * K).
fn assign_clusters_parallel(points: &mut [Point], centroids: &[Centroid]) -> u64 {
    let k = centroids.len();

    // Rayon's par_iter_mut splits the slice into chunks and distributes
    // them across threads. If a thread finishes early, it steals work
    // from other threads' queues (work-stealing scheduler).
    points.par_iter_mut().for_each(|p| {
        let mut best_dist = f64::MAX;
        let mut best_cluster = 0;

        for (j, c) in centroids.iter().enumerate() {
            let d = distance_sq(p, c);
            if d < best_dist {
                best_dist = d;
                best_cluster = j;
            }
        }
        p.cluster = best_cluster;
    });

    points.len() as u64 * k as u64
}

// =============================================================================
// Public API — Sequential K-Means
// =============================================================================

/// Run the complete K-Means algorithm sequentially (single-threaded).
///
/// # Arguments
/// - `points`: Input data points (not modified; a clone is used internally).
/// - `k`: Number of clusters.
/// - `max_iterations`: Fixed number of iterations to run.
/// - `initial_centroids`: Optional pre-computed centroids for fair comparison.
///   If None, K-Means++ initialization is used.
///
/// # Returns
/// A tuple of:
/// - `ClusterResult`: Final point assignments and centroid positions.
/// - `Duration`: Wall-clock execution time T(1).
/// - `u64`: Total distance calculations W(1) = N * K * iterations.
pub fn kmeans_sequential(
    points: &[Point],
    k: usize,
    max_iterations: usize,
    initial_centroids: Option<&[Centroid]>,
) -> (ClusterResult, Duration, u64) {
    // Clone points so we don't modify the caller's data
    let mut points = points.to_vec();

    // Use provided centroids or generate new ones via K-Means++
    let mut centroids = match initial_centroids {
        Some(c) => c.to_vec(),
        None => kmeans_plus_plus_init(&points, k),
    };

    let mut total_work: u64 = 0;

    // ---- Begin timing ----
    let start = Instant::now();

    for _ in 0..max_iterations {
        // Step 1: Assign each point to its nearest centroid (sequential)
        let work = assign_clusters_sequential(&mut points, &centroids);
        total_work += work;

        // Step 2: Recompute centroids as the mean of their assigned points
        centroids = update_centroids(&points, k);
    }

    let elapsed = start.elapsed();
    // ---- End timing ----

    let result = ClusterResult {
        points,
        centroids,
        iterations: max_iterations,
    };

    (result, elapsed, total_work)
}

// =============================================================================
// Public API — Parallel K-Means
// =============================================================================

/// Run the complete K-Means algorithm in parallel using Rayon.
///
/// # Arguments
/// - `points`: Input data points (not modified; a clone is used internally).
/// - `k`: Number of clusters.
/// - `max_iterations`: Fixed number of iterations to run.
/// - `num_threads`: Number of Rayon worker threads (p).
/// - `overlap_pct`: Fraction of overlap for redundancy injection (0.0 to 0.5).
///   When > 0, each thread processes extra points from neighboring chunks,
///   causing W(p) > W(1) to demonstrate Parhami's redundancy metric.
/// - `initial_centroids`: Optional pre-computed centroids for fair comparison.
///
/// # Returns
/// A tuple of:
/// - `ClusterResult`: Final point assignments and centroid positions.
/// - `Duration`: Wall-clock execution time T(p).
/// - `u64`: Total distance calculations W(p), including any redundant work.
pub fn kmeans_parallel(
    points: &[Point],
    k: usize,
    max_iterations: usize,
    num_threads: usize,
    overlap_pct: f64,
    initial_centroids: Option<&[Centroid]>,
) -> (ClusterResult, Duration, u64) {
    let mut points = points.to_vec();

    let centroids_init = match initial_centroids {
        Some(c) => c.to_vec(),
        None => kmeans_plus_plus_init(&points, k),
    };
    let mut centroids = centroids_init;
    let mut total_work: u64 = 0;

    // Build a custom Rayon thread pool with exactly `num_threads` workers.
    // This is created outside the timing loop because pool construction is a
    // one-time cost, not part of the algorithm's computation.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("Failed to build rayon thread pool");

    // ---- Begin timing ----
    let start = Instant::now();

    for _ in 0..max_iterations {
        if overlap_pct > 0.0 {
            // Redundancy mode: use overlapping chunks (see assign_with_overlap)
            let work = assign_with_overlap(&pool, &mut points, &centroids, num_threads, overlap_pct);
            total_work += work;
        } else {
            // Standard parallel mode: rayon auto-splits the work evenly
            let work = pool.install(|| assign_clusters_parallel(&mut points, &centroids));
            total_work += work;
        }

        // Update step runs sequentially (too lightweight to parallelize)
        centroids = update_centroids(&points, k);
    }

    let elapsed = start.elapsed();
    // ---- End timing ----

    let result = ClusterResult {
        points,
        centroids,
        iterations: max_iterations,
    };

    (result, elapsed, total_work)
}

// =============================================================================
// Redundancy Injection — Overlapping Chunks
// =============================================================================

/// Perform the assignment step with overlapping chunks to inject redundant work.
///
/// This function simulates the boundary-sharing overhead found in real distributed
/// systems, where neighboring processors must share data at partition boundaries.
///
/// **How it works:**
/// 1. Divide N points into `p` base chunks of size N/p.
/// 2. Extend each chunk by `overlap_pct * (N/p)` points from the next chunk.
/// 3. Each thread computes nearest-centroid for its ENTIRE extended chunk
///    (including the overlap region).
/// 4. Only the "owned" portion of each chunk's results is applied to the points.
///    The overlap computations are discarded — they represent redundant work.
///
/// **Effect on metrics:**
/// - W(p) increases proportionally to the overlap percentage.
/// - R(p) = W(p) / W(1) > 1.0, directly controlled by the overlap slider.
/// - Quality Q(p) decreases because redundancy increases the denominator.
///
/// **Example with 20% overlap, p=4, N=10000:**
/// ```text
/// Thread 0: owns [0..2500),    computes [0..3000)      → 500 redundant
/// Thread 1: owns [2500..5000), computes [2500..5500)   → 500 redundant
/// Thread 2: owns [5000..7500), computes [5000..8000)   → 500 redundant
/// Thread 3: owns [7500..10000), computes [7500..10000) → at boundary, no extra
/// ```
///
/// **Returns:** Total distance calculations including all redundant ones.
fn assign_with_overlap(
    pool: &rayon::ThreadPool,
    points: &mut [Point],
    centroids: &[Centroid],
    num_threads: usize,
    overlap_pct: f64,
) -> u64 {
    let n = points.len();
    let k = centroids.len();
    let chunk_size = n / num_threads;

    if chunk_size == 0 {
        // Edge case: fewer points than threads — fall back to standard parallel
        return pool.install(|| assign_clusters_parallel(points, centroids));
    }

    // Calculate how many extra points each chunk extends into the next chunk
    let overlap_size = ((chunk_size as f64) * overlap_pct).ceil() as usize;

    // Build index ranges: (start, end, overlap_end) for each thread
    //   - [start..end): the "owned" portion whose assignments we keep
    //   - [end..overlap_end): the overlap region computed but discarded
    let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(num_threads);
    for t in 0..num_threads {
        let start = t * chunk_size;
        let end = if t == num_threads - 1 { n } else { (t + 1) * chunk_size };
        let overlap_end = (end + overlap_size).min(n); // Clamp to array bounds
        ranges.push((start, end, overlap_end));
    }

    // Phase 1: Each thread computes assignments for its full extended range in parallel.
    // We collect results into local vectors to avoid mutable aliasing across threads.
    let assignments: Vec<Vec<(usize, usize)>> = pool.install(|| {
        ranges.par_iter().map(|&(start, _end, overlap_end)| {
            let mut local_assignments = Vec::with_capacity(overlap_end - start);

            // Process every point in [start..overlap_end), including overlap
            for i in start..overlap_end {
                let p = &points[i];
                let mut best_dist = f64::MAX;
                let mut best_cluster = 0;

                for (j, c) in centroids.iter().enumerate() {
                    let d = distance_sq(p, c);
                    if d < best_dist {
                        best_dist = d;
                        best_cluster = j;
                    }
                }
                local_assignments.push((i, best_cluster));
            }
            local_assignments
        }).collect()
    });

    // Phase 2: Apply only the OWNED assignments (discard overlap results).
    // This ensures correctness while still counting the overlap as redundant work.
    for (t, chunk_assignments) in assignments.iter().enumerate() {
        let (_start, end, _overlap_end) = ranges[t];
        let owned_count = if t == num_threads - 1 {
            chunk_assignments.len() // Last chunk owns everything including remainder
        } else {
            end - ranges[t].0 // Only the base chunk_size elements
        };
        for &(idx, cluster) in &chunk_assignments[..owned_count] {
            points[idx].cluster = cluster;
        }
    }

    // W(p): count ALL distance calculations, including redundant overlap ones.
    // This is the key metric that makes R(p) > 1.0 when overlap > 0.
    let total_calcs: u64 = ranges.iter()
        .map(|&(start, _end, overlap_end)| (overlap_end - start) as u64 * k as u64)
        .sum();
    total_calcs
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::generate_gaussian_blobs;

    /// Verify sequential K-Means produces correct output dimensions and work count.
    #[test]
    fn test_sequential_kmeans_runs() {
        let points = generate_gaussian_blobs(500, 3, 10.0);
        let (result, duration, work) = kmeans_sequential(&points, 3, 10, None);

        assert_eq!(result.points.len(), 500);
        assert_eq!(result.centroids.len(), 3);
        assert_eq!(result.iterations, 10);
        assert!(duration.as_nanos() > 0, "Should take nonzero time");
        // W(1) = N * K * iterations = 500 * 3 * 10 = 15,000
        assert_eq!(work, 500 * 3 * 10);
    }

    /// Verify all points are assigned to valid cluster indices.
    #[test]
    fn test_sequential_kmeans_assigns_all_points() {
        let points = generate_gaussian_blobs(1000, 4, 10.0);
        let (result, _, _) = kmeans_sequential(&points, 4, 20, None);

        for p in &result.points {
            assert!(p.cluster < 4, "Cluster {} out of range", p.cluster);
        }
    }

    /// Verify centroids remain within a reasonable coordinate range after convergence.
    #[test]
    fn test_sequential_kmeans_centroids_converge() {
        let points = generate_gaussian_blobs(3000, 3, 2.0);
        let (result, _, _) = kmeans_sequential(&points, 3, 50, None);

        for c in &result.centroids {
            assert!(c.x > -120.0 && c.x < 120.0, "Centroid x={} out of range", c.x);
            assert!(c.y > -120.0 && c.y < 120.0, "Centroid y={} out of range", c.y);
        }
    }

    /// Verify parallel K-Means produces correct output dimensions and work count.
    #[test]
    fn test_parallel_kmeans_runs() {
        let points = generate_gaussian_blobs(500, 3, 10.0);
        let (result, duration, work) = kmeans_parallel(&points, 3, 10, 4, 0.0, None);

        assert_eq!(result.points.len(), 500);
        assert_eq!(result.centroids.len(), 3);
        assert!(duration.as_nanos() > 0);
        // No overlap → W(p) = W(1) = 15,000
        assert_eq!(work, 500 * 3 * 10);
    }

    /// Verify all parallel assignments are valid cluster indices.
    #[test]
    fn test_parallel_kmeans_assigns_all_points() {
        let points = generate_gaussian_blobs(1000, 4, 10.0);
        let (result, _, _) = kmeans_parallel(&points, 4, 20, 4, 0.0, None);

        for p in &result.points {
            assert!(p.cluster < 4, "Cluster {} out of range", p.cluster);
        }
    }

    /// **Critical test:** Verify that overlap injection causes W(p) > W(1).
    /// This is the fundamental requirement for demonstrating Parhami's redundancy metric.
    #[test]
    fn test_parallel_with_overlap_increases_work() {
        let points = generate_gaussian_blobs(1000, 3, 10.0);
        let (_, _, w1) = kmeans_sequential(&points, 3, 10, None);
        let (_, _, wp) = kmeans_parallel(&points, 3, 10, 4, 0.2, None);

        assert!(wp > w1, "W(p)={} should be > W(1)={} with 20% overlap", wp, w1);
    }

    /// **Critical test:** Verify that sequential and parallel produce identical results
    /// when given the same initial centroids and no overlap.
    /// This proves the parallelization is correct (not introducing race conditions).
    #[test]
    fn test_same_centroids_same_results() {
        use crate::data::kmeans_plus_plus_init;

        let points = generate_gaussian_blobs(500, 3, 10.0);
        let init_centroids = kmeans_plus_plus_init(&points, 3);

        let (seq_result, _, _) = kmeans_sequential(&points, 3, 10, Some(&init_centroids));
        let (par_result, _, _) = kmeans_parallel(&points, 3, 10, 4, 0.0, Some(&init_centroids));

        // Every point should have the same cluster assignment in both runs
        for (sp, pp) in seq_result.points.iter().zip(par_result.points.iter()) {
            assert_eq!(sp.cluster, pp.cluster, "Mismatch at ({}, {})", sp.x, sp.y);
        }
    }
}
