// =============================================================================
// data.rs — Data Structures and Synthetic Data Generation
// =============================================================================
//
// This module defines the core data types used throughout the application
// and provides functions for generating synthetic clustered datasets.
//
// Key components:
//   - Point:         A 2D data point with a cluster assignment.
//   - Centroid:      A 2D position representing the mean of a cluster.
//   - ClusterResult: The output of a complete K-Means run.
//   - generate_gaussian_blobs(): Creates N points arranged as K Gaussian blobs.
//   - kmeans_plus_plus_init():   Smart centroid initialization (K-Means++).
// =============================================================================

use rand::Rng;
use rand_distr::{Distribution, Normal};

// ---- Data Structures --------------------------------------------------------

/// A 2D data point with a mutable cluster assignment.
///
/// During K-Means, the `cluster` field is updated each iteration to reflect
/// which centroid this point is currently nearest to.
#[derive(Clone, Debug)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub cluster: usize, // Index of the assigned cluster (0-based)
}

/// A 2D centroid representing the center (mean) of a cluster.
///
/// Centroids are recalculated after each assignment step as the average
/// position of all points assigned to that cluster.
#[derive(Clone, Debug)]
pub struct Centroid {
    pub x: f64,
    pub y: f64,
}

/// The complete result of a K-Means run.
///
/// Contains the final point-to-cluster assignments and the converged
/// centroid positions after all iterations are complete.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ClusterResult {
    pub points: Vec<Point>,      // Points with final cluster assignments
    pub centroids: Vec<Centroid>, // Final centroid positions
    pub iterations: usize,       // Number of iterations performed
}

// ---- Data Generation --------------------------------------------------------

/// Generate `n` data points arranged as `k` Gaussian blobs in 2D space.
///
/// **How it works:**
/// 1. Randomly place K blob centers in the range [-100, 100] x [-100, 100].
/// 2. For each point, pick a blob center (round-robin) and offset both x and y
///    by a random value drawn from Normal(0, spread).
/// 3. All points start with `cluster: 0` (unassigned).
///
/// **Parameters:**
/// - `n`: Total number of points to generate.
/// - `k`: Number of Gaussian blobs (clusters).
/// - `spread`: Standard deviation of the normal distribution (controls blob tightness).
///
/// **Returns:** A Vec of N unassigned Points.
pub fn generate_gaussian_blobs(n: usize, k: usize, spread: f64) -> Vec<Point> {
    let mut rng = rand::thread_rng();

    // Step 1: Generate k random blob centers in [-100, 100] x [-100, 100]
    let centers: Vec<(f64, f64)> = (0..k)
        .map(|_| {
            let cx = rng.gen_range(-100.0..100.0);
            let cy = rng.gen_range(-100.0..100.0);
            (cx, cy)
        })
        .collect();

    // Create the normal distribution for offsetting points from their blob center
    let normal = Normal::new(0.0, spread).expect("Invalid spread for Normal distribution");

    // Step 2: Generate n points, distributing them evenly across k blobs
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        // Round-robin assignment ensures roughly equal blob sizes
        let cluster_idx = i % k;
        let (cx, cy) = centers[cluster_idx];

        // Offset from blob center using Gaussian noise
        let x = cx + normal.sample(&mut rng);
        let y = cy + normal.sample(&mut rng);

        points.push(Point {
            x,
            y,
            cluster: 0, // Unassigned — will be set during K-Means iterations
        });
    }

    points
}

// ---- Centroid Initialization ------------------------------------------------

/// Initialize centroids using the K-Means++ algorithm.
///
/// K-Means++ selects initial centroids that are spread across the data space,
/// avoiding the poor convergence that random initialization can cause.
///
/// **Algorithm:**
/// 1. Pick the first centroid uniformly at random from the data points.
/// 2. For each remaining centroid to choose:
///    a. Compute the squared distance from every point to its nearest existing centroid.
///    b. Select the next centroid with probability proportional to that squared distance.
/// 3. Repeat until K centroids are selected.
///
/// **Why K-Means++?**
/// Points far from existing centroids are more likely to be chosen, ensuring good
/// spatial coverage and significantly faster convergence than random initialization.
pub fn kmeans_plus_plus_init(points: &[Point], k: usize) -> Vec<Centroid> {
    let mut rng = rand::thread_rng();
    let mut centroids: Vec<Centroid> = Vec::with_capacity(k);

    // Step 1: Pick the first centroid uniformly at random
    let first_idx = rng.gen_range(0..points.len());
    centroids.push(Centroid {
        x: points[first_idx].x,
        y: points[first_idx].y,
    });

    // Step 2: Pick each remaining centroid using weighted probability
    for _ in 1..k {
        // For each point, compute its squared distance to the nearest existing centroid
        let distances: Vec<f64> = points
            .iter()
            .map(|p| {
                centroids
                    .iter()
                    .map(|c| {
                        let dx = p.x - c.x;
                        let dy = p.y - c.y;
                        dx * dx + dy * dy
                    })
                    .fold(f64::MAX, f64::min) // Take the minimum distance to any centroid
            })
            .collect();

        // Weighted random selection: probability proportional to squared distance
        let total: f64 = distances.iter().sum();
        if total <= 0.0 {
            // Edge case: all points coincide with existing centroids; pick randomly
            let idx = rng.gen_range(0..points.len());
            centroids.push(Centroid {
                x: points[idx].x,
                y: points[idx].y,
            });
            continue;
        }

        // Roulette wheel selection: walk the cumulative distribution until threshold
        let threshold = rng.gen_range(0.0..total);
        let mut cumulative = 0.0;
        let mut chosen_idx = 0;
        for (i, &d) in distances.iter().enumerate() {
            cumulative += d;
            if cumulative >= threshold {
                chosen_idx = i;
                break;
            }
        }

        centroids.push(Centroid {
            x: points[chosen_idx].x,
            y: points[chosen_idx].y,
        });
    }

    centroids
}

// ---- Unit Tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify that the generator produces exactly N points.
    #[test]
    fn test_generate_gaussian_blobs_count() {
        let points = generate_gaussian_blobs(1000, 3, 10.0);
        assert_eq!(points.len(), 1000);
    }

    /// Verify that generated points fall within a reasonable coordinate range.
    /// With centers in [-100, 100] and spread=5, virtually all points should
    /// be within [-200, 200] (many standard deviations away).
    #[test]
    fn test_generate_gaussian_blobs_spread() {
        let points = generate_gaussian_blobs(3000, 3, 5.0);
        for p in &points {
            assert!(p.x > -200.0 && p.x < 200.0, "x={} out of expected range", p.x);
            assert!(p.y > -200.0 && p.y < 200.0, "y={} out of expected range", p.y);
        }
    }

    /// Verify that K-Means++ produces K distinct centroids.
    #[test]
    fn test_kmeans_plus_plus_init() {
        let points = generate_gaussian_blobs(500, 4, 10.0);
        let centroids = kmeans_plus_plus_init(&points, 4);
        assert_eq!(centroids.len(), 4);

        // Centroids should be spatially distinct (extremely unlikely to overlap with random data)
        for i in 0..centroids.len() {
            for j in (i + 1)..centroids.len() {
                let dx = centroids[i].x - centroids[j].x;
                let dy = centroids[i].y - centroids[j].y;
                assert!(dx * dx + dy * dy > 0.001, "Centroids {} and {} are too close", i, j);
            }
        }
    }
}
