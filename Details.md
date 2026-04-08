# K-Means Parallel Clustering Simulator — Project Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Theoretical Background](#2-theoretical-background)
   - 2.1 [K-Means Clustering Algorithm](#21-k-means-clustering-algorithm)
   - 2.2 [Parallel Processing with Rayon](#22-parallel-processing-with-rayon)
   - 2.3 [Parhami's Parallel Performance Metrics](#23-parhamis-parallel-performance-metrics)
   - 2.4 [Redundancy Injection via Overlapping Chunks](#24-redundancy-injection-via-overlapping-chunks)
3. [System Architecture](#3-system-architecture)
   - 3.1 [Module Overview](#31-module-overview)
   - 3.2 [Data Flow Diagram](#32-data-flow-diagram)
   - 3.3 [Thread Architecture](#33-thread-architecture)
4. [Code Walkthrough](#4-code-walkthrough)
   - 4.1 [Data Layer (data.rs)](#41-data-layer-datars)
   - 4.2 [Algorithm Engine (kmeans.rs)](#42-algorithm-engine-kmeansrs)
   - 4.3 [Metrics Computation (metrics.rs)](#43-metrics-computation-metricsrs)
   - 4.4 [Background Worker (worker.rs)](#44-background-worker-workerrs)
   - 4.5 [GUI Application (app.rs)](#45-gui-application-apprs)
   - 4.6 [Entry Point (main.rs)](#46-entry-point-mainrs)
5. [Key Design Decisions](#5-key-design-decisions)
6. [Testing Strategy](#6-testing-strategy)

---

## 1. Project Overview

This project is a **local desktop application** that demonstrates the effectiveness of parallel
processing by implementing the K-Means clustering algorithm in two modes:

- **Sequential mode:** Uses standard Rust iterators (`.iter()`) on a single thread.
- **Parallel mode:** Uses the Rayon library's parallel iterators (`.par_iter()`) across
  a configurable number of threads.

The application measures execution time and computational work for both modes, then calculates
**Parhami's parallel performance metrics** to quantify how well the parallelization performs.
All results are visualized in real-time through an interactive GUI built with the egui library.

### Technology Stack

| Component         | Technology          | Role                                          |
|-------------------|---------------------|-----------------------------------------------|
| Language          | Rust 2021 Edition   | Memory-safe systems language with zero-cost abstractions |
| Parallelism       | Rayon 1.10          | Work-stealing thread pool with parallel iterators |
| GUI Framework     | eframe/egui 0.29    | Immediate-mode native GUI                     |
| Plotting          | egui_plot 0.29      | 2D scatter plots and line charts              |
| Randomness        | rand 0.8 + rand_distr 0.4 | Data generation with Gaussian distributions |

---

## 2. Theoretical Background

### 2.1 K-Means Clustering Algorithm

K-Means is an unsupervised machine learning algorithm that partitions N data points into
K clusters, where each point belongs to the cluster with the nearest centroid (mean).

#### Algorithm Steps (Lloyd's Algorithm)

Given N points in 2D space and K desired clusters:

1. **Initialization:** Select K initial centroid positions (we use K-Means++).
2. **Assignment Step:** For each point, compute the Euclidean distance to all K centroids
   and assign the point to the cluster of the nearest centroid.
3. **Update Step:** Recalculate each centroid as the arithmetic mean of all points
   assigned to that cluster.
4. **Repeat** steps 2-3 for a fixed number of iterations.

#### Distance Metric

We use the **squared Euclidean distance** to avoid the costly square root operation
(the ordering is preserved without it):

```
d(p, c) = (p.x - c.x)^2 + (p.y - c.y)^2
```

#### K-Means++ Initialization

Standard random initialization can lead to poor convergence. K-Means++ improves this by
choosing initial centroids that are well-spread across the data:

1. Pick the first centroid uniformly at random from the data points.
2. For each subsequent centroid, compute the squared distance D(x) from each point x
   to the nearest already-chosen centroid.
3. Pick the next centroid from the data points with probability proportional to D(x)^2.
4. Repeat until K centroids are selected.

This ensures that initial centroids are spread across different regions of the data space,
leading to faster and more reliable convergence.

#### Computational Complexity

Each iteration performs:
- **Assignment:** N points x K centroids = N*K distance calculations
- **Update:** One pass through N points to compute K means

For `I` iterations, total work = `N * K * I` distance calculations.
This is the value we track as **W(1)** for the sequential run.

### 2.2 Parallel Processing with Rayon

**Rayon** is a Rust library for data parallelism. It provides parallel iterators that
automatically distribute work across a thread pool using a **work-stealing** scheduler.

#### How Rayon Parallelizes K-Means

The **assignment step** is embarrassingly parallel: each point's nearest-centroid
computation is independent of all other points. We replace:

```rust
// Sequential: one thread processes all points
points.iter_mut().for_each(|p| { /* find nearest centroid */ });
```

with:

```rust
// Parallel: rayon splits work across p threads automatically
points.par_iter_mut().for_each(|p| { /* find nearest centroid */ });
```

Rayon divides the slice into chunks, distributes them across threads, and uses
**work-stealing** to balance load: idle threads steal work from busy threads' queues.

#### Custom Thread Pool

To control the exact number of threads (p), we build a custom Rayon thread pool:

```rust
let pool = rayon::ThreadPoolBuilder::new()
    .num_threads(p)
    .build()
    .unwrap();

pool.install(|| {
    // All par_iter calls inside here use exactly p threads
    points.par_iter_mut().for_each(|p| { ... });
});
```

This allows the user to vary p from 1 to the system's logical processor count and
observe how each metric changes.

#### Why the Update Step Remains Sequential

The centroid update step requires summing coordinates across all points per cluster.
While this can be parallelized using `par_iter` + `reduce`, it involves very little
computation compared to the assignment step (a single pass with additions vs. N*K
distance calculations). Parallelizing it would add synchronization overhead that
outweighs the benefit for typical dataset sizes.

### 2.3 Parhami's Parallel Performance Metrics

Based on **Behrooz Parhami's** textbook "Introduction to Parallel Processing," we compute
five metrics that characterize the quality of a parallel computation:

#### Definitions

| Symbol | Name         | Formula                           | Description |
|--------|--------------|-----------------------------------|-------------|
| p      | Processors   | (user input)                      | Number of parallel threads used |
| W(1)   | Seq. Work    | N * K * I                         | Total distance calculations in sequential run |
| W(p)   | Par. Work    | N * K * I * (1 + overlap%)        | Total distance calculations in parallel run (includes redundancy) |
| T(1)   | Seq. Time    | (measured)                        | Wall-clock time for sequential execution |
| T(p)   | Par. Time    | (measured)                        | Wall-clock time for parallel execution |

#### Derived Metrics

**Speedup S(p) = T(1) / T(p)**

Measures how many times faster the parallel version is compared to sequential.
- Ideal (linear) speedup: S(p) = p
- In practice: S(p) < p due to overhead (thread creation, synchronization, memory contention)
- Super-linear speedup S(p) > p can occur due to cache effects but is rare

**Efficiency E(p) = S(p) / p**

Measures the fraction of ideal speedup achieved, i.e., how effectively each processor
is being utilized for useful computation.
- Ideal: E(p) = 1.0 (every processor is fully utilized)
- Typical: E(p) decreases as p increases due to Amdahl's Law and communication overhead

**Redundancy R(p) = W(p) / W(1)**

Measures the ratio of total work done in parallel vs. sequential.
- Without redundancy: R(p) = 1.0 (same amount of work)
- With overlapping chunks: R(p) > 1.0 (some work is duplicated across threads)
- This metric captures the overhead of parallel coordination

**Utilization U(p)**

Measures the fraction of total processor capacity that is actually used for computation:

```
U(p) = [W(p) / (p * T(p))] / [W(1) / T(1)]
```

This normalizes the parallel computation rate against the sequential rate.
- Ideal: U(p) = 1.0 (all processors busy all the time)
- U(p) = R(p) * E(p) (mathematically equivalent)

**Quality Q(p) = [E(p) * S(p)] / R(p) = S(p)^2 / [p * R(p)]**

A composite metric that balances speedup against both the number of processors used
and any redundant work introduced. Quality penalizes:
- Poor speedup (low S)
- Wasteful use of processors (low E)
- Redundant computation (high R)

### 2.4 Redundancy Injection via Overlapping Chunks

In real-world parallel systems, processors often need to share data at boundaries,
leading to redundant computation. This simulator models this through **overlapping chunks**.

#### How It Works

When the overlap percentage is set to X% (0% to 50%):

1. Divide N points into p equal chunks of size N/p.
2. Extend each chunk by X% * (N/p) additional points from the neighboring chunk.
3. Each thread processes its extended chunk independently (including the overlap region).
4. Only the "owned" portion of each chunk's results is kept; overlap results are discarded.

#### Example

With N = 10,000 points, p = 4 threads, and 20% overlap:

```
Thread 0: owns [0..2500),    computes [0..3000)      ← 500 extra points
Thread 1: owns [2500..5000), computes [2500..5500)   ← 500 extra points
Thread 2: owns [5000..7500), computes [5000..8000)   ← 500 extra points
Thread 3: owns [7500..10000), computes [7500..10000) ← no room to extend
```

Total sequential work: W(1) = 10,000 * K * I
Total parallel work:   W(p) = (3000 + 3000 + 3000 + 2500) * K * I = 11,500 * K * I
Redundancy: R(p) = 11,500 / 10,000 = 1.15

This directly demonstrates that W(p) > W(1) and R(p) > 1, and shows how redundancy
degrades the Quality metric Q(p).

---

## 3. System Architecture

### 3.1 Module Overview

```
src/
├── main.rs         Application entry point
│                   - Detects CPU core count at runtime
│                   - Configures and launches the eframe window
│
├── data.rs         Data structures and generation
│                   - Point, Centroid, ClusterResult structs
│                   - Gaussian blob data generator
│                   - K-Means++ centroid initialization
│
├── kmeans.rs       K-Means algorithm engine
│                   - Sequential implementation using .iter()
│                   - Parallel implementation using rayon .par_iter()
│                   - Overlapping-chunk redundancy injection
│                   - Custom thread pool management
│
├── metrics.rs      Parhami metric calculations
│                   - RunMetrics struct with all 5 derived metrics
│                   - Calculation from raw timing/work measurements
│
├── worker.rs       Background computation thread
│                   - Channel-based command/result communication
│                   - Runs sequential then parallel with shared initial centroids
│                   - Non-blocking: never freezes the UI
│
└── app.rs          GUI application (egui)
                    - KMeansApp state struct
                    - 2D scatter plot with adaptive downsampling
                    - Control panel with sliders and buttons
                    - Metrics dashboard with descriptions
                    - Line charts showing metrics vs thread count
```

### 3.2 Data Flow Diagram

```
User adjusts sliders
        │
        ▼
  [Generate Data] ──► generate_gaussian_blobs(N, K, spread) ──► Vec<Point>
        │
        ▼
  [Run Comparison] ──► WorkerCommand ──► (mpsc channel) ──► Background Thread
                                                                │
                                              ┌─────────────────┤
                                              ▼                 ▼
                                    kmeans_sequential()   kmeans_parallel()
                                    using .iter()         using .par_iter()
                                              │                 │
                                              ▼                 ▼
                                        (T(1), W(1))      (T(p), W(p))
                                              │                 │
                                              └────────┬────────┘
                                                       ▼
                                              RunMetrics::calculate()
                                                       │
                                                       ▼
                                              WorkerResult ──► (mpsc channel)
                                                       │
                                                       ▼
                                              UI polls try_recv() each frame
                                                       │
                                    ┌──────────────────┼──────────────────┐
                                    ▼                  ▼                  ▼
                              Scatter Plot      Metrics Table      Line Charts
                              (colored          (S, E, R, U, Q     (accumulated
                               clusters)         with formulas)     over p)
```

### 3.3 Thread Architecture

The application uses three thread contexts:

1. **Main/UI Thread (egui):** Runs the eframe event loop. Renders the GUI at 60fps.
   Polls the result channel each frame using `try_recv()` (non-blocking).

2. **Worker Thread (std::thread):** A long-lived background thread that listens for
   `WorkerCommand` messages. Executes sequential and parallel K-Means runs.
   Sends results back via a separate channel. Calls `ctx.request_repaint()` to
   wake the UI thread when results are ready.

3. **Rayon Thread Pool (rayon):** Created inside the worker thread with a configurable
   number of threads. Used exclusively for the parallel K-Means assignment step.
   The pool is built fresh for each comparison run with the user's chosen thread count.

**Why channels instead of Arc<Mutex<>>?**

Channels provide cleaner separation of concerns:
- The UI thread never blocks waiting for a lock.
- The worker thread owns all computation data exclusively — no contention.
- Message passing naturally serializes the sequential-then-parallel execution order.

---

## 4. Code Walkthrough

### 4.1 Data Layer (data.rs)

#### Structs

- **`Point`**: A 2D coordinate (x, y) with a `cluster` field indicating which cluster
  this point is currently assigned to.
- **`Centroid`**: A 2D coordinate representing the center (mean) of a cluster.
- **`ClusterResult`**: The output of a complete K-Means run — final point assignments,
  final centroid positions, and the number of iterations performed.

#### Gaussian Blob Generation

`generate_gaussian_blobs(n, k, spread)` creates synthetic data with clear cluster structure:

1. Generates K random center positions uniformly in [-100, 100] x [-100, 100].
2. For each of the N points, selects a cluster center (round-robin) and offsets
   x and y by sampling from a Normal(0, spread) distribution.
3. All points start with `cluster: 0` (unassigned).

The `spread` parameter controls how tight or dispersed each blob is. A smaller spread
produces well-separated clusters; a larger spread creates more overlap between clusters.

#### K-Means++ Initialization

`kmeans_plus_plus_init(points, k)` selects K initial centroids using the K-Means++
strategy. This avoids the poor convergence that can result from purely random initialization
by ensuring centroids are spread across the data space.

### 4.2 Algorithm Engine (kmeans.rs)

This is the core computational module. It contains:

#### Distance Calculation

```rust
fn distance_sq(p: &Point, c: &Centroid) -> f64
```

Computes squared Euclidean distance. Marked `#[inline(always)]` because it is called
N * K * I times and is the innermost hot loop.

#### Sequential Assignment

```rust
fn assign_clusters_sequential(points: &mut [Point], centroids: &[Centroid]) -> u64
```

Iterates through all points with `.iter_mut()`, finds the nearest centroid for each,
and updates the point's cluster assignment. Returns the count of distance calculations
performed (N * K) for one iteration.

#### Parallel Assignment

```rust
fn assign_clusters_parallel(points: &mut [Point], centroids: &[Centroid]) -> u64
```

Identical logic but uses `.par_iter_mut()`. Rayon automatically splits the slice across
available threads using work-stealing. Each point's computation is independent, making
this embarrassingly parallel.

#### Redundancy Injection

```rust
fn assign_with_overlap(pool, points, centroids, num_threads, overlap_pct) -> u64
```

When overlap is enabled, this function:
1. Manually divides points into p chunks.
2. Extends each chunk by `overlap_pct * chunk_size` points from the next chunk.
3. Processes all extended chunks in parallel.
4. Keeps only the "owned" portion of each chunk's results.
5. Returns the total distance calculations including redundant ones.

#### Entry Points

- `kmeans_sequential(points, k, iterations, initial_centroids)` — runs the full
  algorithm sequentially, measures T(1) and W(1).
- `kmeans_parallel(points, k, iterations, num_threads, overlap_pct, initial_centroids)`
  — runs with a custom rayon thread pool, measures T(p) and W(p).

Both accept optional `initial_centroids` to ensure fair comparison (same starting state).

### 4.3 Metrics Computation (metrics.rs)

The `RunMetrics` struct stores all raw measurements and derived metrics.
`RunMetrics::calculate(p, w1, wp, t1, tp)` computes all five Parhami metrics from
the raw inputs.

**Utilization normalization:** U(p) is computed as:

```
U(p) = (W(p) * T(1)) / (p * T(p) * W(1))
```

This normalizes the parallel computation rate against the sequential computation rate,
producing a value between 0 and 1 that represents the fraction of total processor
capacity being effectively used.

### 4.4 Background Worker (worker.rs)

Implements the **producer-consumer pattern** using `std::sync::mpsc` channels:

- `WorkerCommand::RunComparison` — sent from UI when user clicks "Run Comparison".
  Contains a clone of the current data points and all parameters.
- `WorkerResult::SequentialDone` — sent back after the sequential run completes.
- `WorkerResult::ParallelDone` — sent back after the parallel run completes,
  includes the computed RunMetrics.

The worker thread generates shared K-Means++ initial centroids before running either
version, ensuring both sequential and parallel runs start from identical state.

### 4.5 GUI Application (app.rs)

The egui application is structured as:

#### State (`KMeansApp`)

Holds all UI control values, current data points, computed metrics, metrics history
(for line charts), worker communication channels, and running state.

#### Layout (Top-Bottom Split)

- **Top panel (55% height):** 2D scatter plot showing colored data points grouped by
  cluster assignment, with white diamond markers for centroids.
- **Bottom-left panel:** Control sliders, action buttons, and status messages.
- **Bottom-right panel (scrollable):** Metrics table with descriptions and line charts.

#### Adaptive Downsampling

When the dataset exceeds 50,000 points, the scatter plot randomly samples 50,000
for display while the algorithm operates on the full dataset. This prevents UI lag
at large N.

#### Line Charts

Each "Run Comparison" adds a data point to `metrics_history`. The line charts plot
each metric (S, E, R, U, Q) against thread count p, allowing the user to visualize
trends by running comparisons at different p values.

### 4.6 Entry Point (main.rs)

The `main()` function:
1. Detects the CPU's logical processor count using `std::thread::available_parallelism()`.
2. Configures the eframe native window (1280x800, titled).
3. Creates and runs the `KMeansApp` with the detected max thread count.

The CPU detection is portable across Windows, Linux, and macOS.

---

## 5. Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Data generation | Gaussian Blobs | Produces visually distinct clusters for clear demonstration |
| Convergence | Fixed iteration count | Fair comparison — both modes perform identical work |
| K-Means init | K-Means++ | Better convergence than random init, avoids poor cluster quality |
| Parallelism scope | Assignment step only | Update step is too lightweight to benefit from parallelization |
| Thread control | Custom rayon pool per run | Allows precise control over p for metric collection |
| Redundancy model | Overlapping chunks | Realistic simulation of boundary-sharing overhead in distributed systems |
| UI communication | mpsc channels | Non-blocking, no contention, clean producer-consumer separation |
| Scatter rendering | Adaptive downsampling | Prevents UI lag at N > 50K while maintaining visual quality |
| Shared initial centroids | Both runs use same K-Means++ output | Ensures T(1) vs T(p) comparison is fair |
| CPU detection | `std::thread::available_parallelism()` | Portable, auto-adapts thread slider to any machine |

---

## 6. Testing Strategy

The project includes **14 unit tests** organized by module:

### data.rs (3 tests)
- **test_generate_gaussian_blobs_count:** Verifies correct number of points generated.
- **test_generate_gaussian_blobs_spread:** Verifies points are within expected coordinate range.
- **test_kmeans_plus_plus_init:** Verifies K distinct centroids are produced.

### kmeans.rs (7 tests)
- **test_sequential_kmeans_runs:** Verifies correct output shape, timing, and work count (W = N*K*I).
- **test_sequential_kmeans_assigns_all_points:** All points assigned to valid clusters [0, K).
- **test_sequential_kmeans_centroids_converge:** Centroids remain in valid coordinate range.
- **test_parallel_kmeans_runs:** Same checks as sequential for the parallel version.
- **test_parallel_kmeans_assigns_all_points:** All parallel assignments are valid.
- **test_parallel_with_overlap_increases_work:** Confirms W(p) > W(1) when overlap > 0%.
- **test_same_centroids_same_results:** With shared initial centroids and 0% overlap,
  sequential and parallel produce identical cluster assignments.

### metrics.rs (4 tests)
- **test_metrics_single_thread:** p=1 yields S=1, E=1, R=1, U=1, Q=1.
- **test_metrics_perfect_speedup:** p=4 with 4x faster time yields S=4, E=1.
- **test_metrics_with_redundancy:** Verifies R=1.2 when W(p)/W(1)=1.2.
- **test_metrics_utilization_normalized:** U(p)=0.5 when S=4 but p=8.

Run all tests with:

```
cargo test
```
