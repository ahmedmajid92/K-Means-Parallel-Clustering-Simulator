// =============================================================================
// metrics.rs — Parhami's Parallel Performance Metrics
// =============================================================================
//
// Implements the five key parallel performance metrics from Behrooz Parhami's
// "Introduction to Parallel Processing" textbook.
//
// Given raw measurements from sequential and parallel K-Means runs:
//   - p:  number of threads
//   - W(1), W(p): work (distance calculations) for sequential and parallel
//   - T(1), T(p): wall-clock execution time for sequential and parallel
//
// This module computes:
//   - S(p):  Speedup        = T(1) / T(p)
//   - E(p):  Efficiency     = S(p) / p
//   - R(p):  Redundancy     = W(p) / W(1)
//   - U(p):  Utilization    = normalized processor usage fraction
//   - Q(p):  Quality        = (E(p) * S(p)) / R(p)
// =============================================================================

use std::time::Duration;

/// All Parhami parallel processing metrics for a single comparison run.
///
/// Stores both the raw measurements (p, W, T) and the five derived metrics.
/// The `calculate()` constructor computes everything from the raw inputs.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct RunMetrics {
    // --- Raw measurements ---
    pub p: usize,          // Number of parallel threads used
    pub w1: u64,           // W(1): total distance calculations in the sequential run
    pub wp: u64,           // W(p): total distance calculations in the parallel run
    pub t1: Duration,      // T(1): wall-clock time for the sequential run
    pub tp: Duration,      // T(p): wall-clock time for the parallel run

    // --- Derived metrics ---
    pub speedup: f64,      // S(p) = T(1) / T(p) — how many times faster
    pub efficiency: f64,   // E(p) = S(p) / p   — speedup per processor (ideal = 1.0)
    pub redundancy: f64,   // R(p) = W(p) / W(1) — extra work ratio (ideal = 1.0)
    pub utilization: f64,  // U(p) = normalized processor usage (0.0 to 1.0)
    pub quality: f64,      // Q(p) = (E * S) / R — composite quality score
}

impl RunMetrics {
    /// Calculate all Parhami metrics from raw measurements.
    ///
    /// # Arguments
    /// - `p`:  Number of parallel threads used in the parallel run
    /// - `w1`: Total distance calculations performed by the sequential run
    /// - `wp`: Total distance calculations performed by the parallel run
    ///         (may be larger than w1 if redundancy/overlap is enabled)
    /// - `t1`: Wall-clock duration of the sequential run
    /// - `tp`: Wall-clock duration of the parallel run
    ///
    /// # Returns
    /// A fully populated `RunMetrics` struct with all five derived metrics.
    pub fn calculate(p: usize, w1: u64, wp: u64, t1: Duration, tp: Duration) -> Self {
        let t1_secs = t1.as_secs_f64();
        let tp_secs = tp.as_secs_f64();

        // Speedup: how many times faster the parallel run is vs sequential.
        // S(p) = T(1) / T(p)
        // Ideal (linear) speedup would be S(p) = p.
        let speedup = if tp_secs > 0.0 { t1_secs / tp_secs } else { 0.0 };

        // Efficiency: fraction of ideal speedup achieved per processor.
        // E(p) = S(p) / p
        // Ideal efficiency is 1.0 (every processor fully contributing).
        let efficiency = if p > 0 { speedup / p as f64 } else { 0.0 };

        // Redundancy: ratio of parallel work to sequential work.
        // R(p) = W(p) / W(1)
        // R(p) = 1.0 means no extra work; R(p) > 1.0 means some work was duplicated.
        let redundancy = if w1 > 0 { wp as f64 / w1 as f64 } else { 1.0 };

        // Utilization: what fraction of total processor capacity was used.
        // Raw formula: U(p) = W(p) / (p * T(p))  — operations per processor-second.
        // Normalized by the sequential rate: W(1) / T(1).
        //
        // Final formula:
        //   U(p) = [W(p) / (p * T(p))] / [W(1) / T(1)]
        //        = (W(p) * T(1)) / (p * T(p) * W(1))
        //
        // This simplifies to: U(p) = R(p) * E(p)
        // A value of 1.0 means all processors were busy for the entire duration.
        let utilization = if p > 0 && tp_secs > 0.0 && w1 > 0 {
            (wp as f64 * t1_secs) / (p as f64 * tp_secs * w1 as f64)
        } else {
            0.0
        };

        // Quality: composite metric balancing speedup against cost and redundancy.
        // Q(p) = (E(p) * S(p)) / R(p) = S(p)^2 / (p * R(p))
        // Higher is better. Penalizes poor speedup, low efficiency, and high redundancy.
        let quality = if redundancy > 0.0 {
            (efficiency * speedup) / redundancy
        } else {
            0.0
        };

        Self {
            p,
            w1,
            wp,
            t1,
            tp,
            speedup,
            efficiency,
            redundancy,
            utilization,
            quality,
        }
    }
}

// ---- Unit Tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// With p=1, everything should be 1.0: no speedup, no redundancy, perfect efficiency.
    #[test]
    fn test_metrics_single_thread() {
        let m = RunMetrics::calculate(
            1,
            10000,
            10000,
            Duration::from_millis(100),
            Duration::from_millis(100),
        );
        assert_eq!(m.p, 1);
        assert!((m.speedup - 1.0).abs() < 0.001);
        assert!((m.efficiency - 1.0).abs() < 0.001);
        assert!((m.redundancy - 1.0).abs() < 0.001);
        assert!((m.utilization - 1.0).abs() < 0.001);
        assert!((m.quality - 1.0).abs() < 0.001);
    }

    /// Perfect linear speedup: p=4, same work, 4x faster.
    /// Expected: S=4, E=1, R=1, Q=4.
    #[test]
    fn test_metrics_perfect_speedup() {
        let m = RunMetrics::calculate(
            4,
            10000,
            10000,
            Duration::from_millis(400),
            Duration::from_millis(100),
        );
        assert!((m.speedup - 4.0).abs() < 0.001);
        assert!((m.efficiency - 1.0).abs() < 0.001);
        assert!((m.redundancy - 1.0).abs() < 0.001);
        assert!((m.quality - 4.0).abs() < 0.001);
    }

    /// With redundancy: W(p)=12000 > W(1)=10000, so R=1.2.
    /// This tests the interplay between redundancy and the other metrics.
    #[test]
    fn test_metrics_with_redundancy() {
        let m = RunMetrics::calculate(
            4,
            10000,
            12000,
            Duration::from_millis(400),
            Duration::from_millis(120),
        );
        assert!((m.redundancy - 1.2).abs() < 0.001);
        // S = 400/120 = 3.333
        assert!((m.speedup - 3.333).abs() < 0.01);
        // E = 3.333 / 4 = 0.833
        assert!((m.efficiency - 0.833).abs() < 0.01);
        // Q = (E * S) / R = (0.833 * 3.333) / 1.2 = 2.314
        assert!((m.quality - 2.314).abs() < 0.01);
    }

    /// Verify utilization normalization: with S=4 but p=8, U should be 0.5.
    /// Half the processors are idle on average.
    #[test]
    fn test_metrics_utilization_normalized() {
        let m = RunMetrics::calculate(
            8,
            10000,
            10000,
            Duration::from_millis(800),
            Duration::from_millis(200),
        );
        // S=4, E=0.5, R=1.0 → U = R*E = 0.5
        assert!((m.utilization - 0.5).abs() < 0.001);
    }
}
