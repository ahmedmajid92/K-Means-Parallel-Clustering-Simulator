// =============================================================================
// main.rs — Application Entry Point
// =============================================================================
//
// Responsibilities:
//   1. Detect the number of logical CPU cores at runtime (portable across OS).
//   2. Configure the native window size and title via eframe.
//   3. Launch the egui application (KMeansApp) with the detected core count.
//
// The detected core count is passed to KMeansApp so the thread slider
// dynamically adapts to whatever machine the application runs on.
// =============================================================================

mod app;
mod data;
mod kmeans;
mod metrics;
mod worker;

use app::KMeansApp;

fn main() -> eframe::Result<()> {
    // Detect the number of logical processors available on this machine.
    // This uses the Rust stdlib's portable API which works on Windows, Linux, and macOS.
    // Falls back to 4 if detection fails (e.g., in a restricted sandbox environment).
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!("Detected {} logical processors", max_threads);

    // Configure the native window properties.
    // We use a 1280x800 window to comfortably fit the scatter plot, controls, and metrics.
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("K-Means Parallel Clustering Simulator"),
        ..Default::default()
    };

    // Launch the eframe native application.
    // The `move` closure captures `max_threads` so it can be passed to KMeansApp::new().
    eframe::run_native(
        "kmeans_parallel",
        options,
        Box::new(move |cc| Ok(Box::new(KMeansApp::new(cc, max_threads)))),
    )
}
