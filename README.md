# K-Means Parallel Clustering Simulator

A local desktop application built in **Rust** that demonstrates parallel processing effectiveness
by comparing sequential vs. parallel K-Means clustering. It calculates and visualizes
Parhami's parallel computing metrics (Speedup, Efficiency, Redundancy, Utilization, Quality)
in real-time using an interactive GUI.

Built for a **Master's Degree assignment** on Parallel Processing.

---

## Prerequisites

### 1. Install Rust

Download and install Rust from the official website:

**https://rust-lang.org/tools/install/**

- On **Windows**, download and run `rustup-init.exe`.
- During installation, choose the default options (stable toolchain, MSVC target).
- **Important:** You also need the **Microsoft C++ Build Tools**. If you don't have them,
  the Rust installer will prompt you. Download "Build Tools for Visual Studio 2022" and
  select the **"Desktop development with C++"** workload.

After installation, **close and reopen** your terminal, then verify:

```
rustc --version
cargo --version
```

> **Note:** If `cargo` is not recognized in PowerShell, add it to your PATH:
> ```powershell
> $env:Path += ";$env:USERPROFILE\.cargo\bin"
> ```
> To make it permanent:
> ```powershell
> [Environment]::SetEnvironmentVariable("Path", $env:Path + ";$env:USERPROFILE\.cargo\bin", "User")
> ```
> Then restart your terminal.

### 2. Editor (Optional)

If using **VS Code**, install the **rust-analyzer** extension for autocomplete,
inline errors, and go-to-definition.

---

## How to Build and Run

### Clone or navigate to the project directory

```
cd C:\Users\Ahmed\Desktop\Sarah_Parallel
```

### Build and run (optimized release mode)

```
cargo run --release
```

> **Always use `--release`** for meaningful performance measurements. In debug mode,
> compiler optimizations are disabled and parallel speedup will be masked by overhead.

The first build will download and compile all dependencies (~130 crates). This takes
about 30-60 seconds. Subsequent builds are near-instant.

### Run tests

```
cargo test
```

This runs the full suite of 14 unit tests covering data generation, K-Means correctness,
parallel equivalence, redundancy injection, and metric calculations.

---

## How to Use the Application

1. **Adjust parameters** using the control panel sliders:
   - **Threads (p):** Number of parallel threads (auto-detected max from your CPU)
   - **Clusters (K):** Number of clusters (2-10)
   - **Points (N):** Dataset size (1,000 to 500,000, logarithmic slider)
   - **Iterations:** Fixed K-Means iteration count (5-200)
   - **Overlap %:** Redundancy injection (0%-50%)

2. **Click "Generate Data"** to create a new set of Gaussian blob clusters.

3. **Click "Run Comparison"** to execute:
   - First, a **sequential** K-Means run using `.iter()` (measures T(1) and W(1))
   - Then, a **parallel** K-Means run using rayon `.par_iter()` (measures T(p) and W(p))
   - Both runs use identical initial centroids for a fair comparison

4. **View results:**
   - The **scatter plot** (top) shows colored data points per cluster and white diamond centroids
   - The **metrics table** (right) displays all raw measurements and derived Parhami metrics
   - The **line charts** (right, scrollable) accumulate results across multiple runs

5. **Build metric curves:** Run comparisons at different thread counts (e.g., p = 1, 2, 4, 8, 16)
   to see how Speedup, Efficiency, and Quality change with increasing parallelism.

6. **Demonstrate redundancy:** Increase the Overlap % slider and re-run to show R(p) > 1
   and observe its impact on Quality Q(p).

---

## Project Structure

```
Sarah_Parallel/
├── Cargo.toml          # Project configuration and dependencies
├── README.md           # This file
├── Details.md          # Theoretical documentation and code guide
└── src/
    ├── main.rs         # Entry point: CPU detection, window launch
    ├── data.rs         # Data structures + Gaussian blob generation + K-Means++ init
    ├── kmeans.rs       # Sequential and parallel K-Means algorithm + redundancy injection
    ├── metrics.rs      # Parhami metric calculations (S, E, R, U, Q)
    ├── worker.rs       # Background thread orchestration via channels
    └── app.rs          # egui GUI: scatter plot, controls, metrics dashboard, line charts
```

## Dependencies

| Crate       | Version | Purpose                                      |
|-------------|---------|----------------------------------------------|
| `rayon`     | 1.10    | Data parallelism via `par_iter` + thread pools |
| `eframe`    | 0.29    | Native windowed application framework (egui)  |
| `egui`      | 0.29    | Immediate-mode GUI library                    |
| `egui_plot` | 0.29    | 2D scatter plots and line charts              |
| `rand`      | 0.8     | Random number generation                      |
| `rand_distr`| 0.4     | Normal (Gaussian) distribution                |
