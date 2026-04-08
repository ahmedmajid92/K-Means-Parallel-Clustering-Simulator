use eframe::egui;
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points};
use rand::seq::SliceRandom;

use crate::data::{generate_gaussian_blobs, Centroid, Point};
use crate::metrics::RunMetrics;
use crate::worker::{WorkerCommand, WorkerHandle, WorkerResult};

/// Predefined cluster colors (up to 10 clusters).
const CLUSTER_COLORS: [egui::Color32; 10] = [
    egui::Color32::from_rgb(31, 119, 180),   // blue
    egui::Color32::from_rgb(255, 127, 14),    // orange
    egui::Color32::from_rgb(44, 160, 44),     // green
    egui::Color32::from_rgb(214, 39, 40),     // red
    egui::Color32::from_rgb(148, 103, 189),   // purple
    egui::Color32::from_rgb(140, 86, 75),     // brown
    egui::Color32::from_rgb(227, 119, 194),   // pink
    egui::Color32::from_rgb(127, 127, 127),   // gray
    egui::Color32::from_rgb(188, 189, 34),    // olive
    egui::Color32::from_rgb(23, 190, 207),    // cyan
];

pub struct KMeansApp {
    // System info
    max_threads: usize,

    // Controls
    num_threads: usize,
    num_clusters: usize,
    num_points: usize,
    max_iterations: usize,
    overlap_pct: f64,

    // Data
    points: Vec<Point>,
    centroids: Vec<Centroid>,

    // Results
    current_metrics: Option<RunMetrics>,
    metrics_history: Vec<RunMetrics>,
    seq_time_display: Option<String>,
    par_time_display: Option<String>,

    // Worker
    worker: WorkerHandle,
    is_running: bool,
    status_msg: String,
}

impl KMeansApp {
    pub fn new(cc: &eframe::CreationContext<'_>, max_threads: usize) -> Self {
        let default_k = 4;
        let default_n = 50_000;
        let points = generate_gaussian_blobs(default_n, default_k, 15.0);
        let worker = WorkerHandle::spawn(cc.egui_ctx.clone());

        Self {
            max_threads,
            num_threads: (max_threads / 2).max(2),
            num_clusters: default_k,
            num_points: default_n,
            max_iterations: 30,
            overlap_pct: 0.0,
            points,
            centroids: Vec::new(),
            current_metrics: None,
            metrics_history: Vec::new(),
            seq_time_display: None,
            par_time_display: None,
            worker,
            is_running: false,
            status_msg: "Ready. Generate data and run comparison.".to_string(),
        }
    }

    /// Poll the worker result channel (non-blocking).
    fn poll_results(&mut self) {
        while let Ok(result) = self.worker.result_receiver.try_recv() {
            match result {
                WorkerResult::SequentialDone { time, work, .. } => {
                    self.seq_time_display =
                        Some(format!("T(1) = {:.4}s  |  W(1) = {}", time.as_secs_f64(), work));
                    self.status_msg = "Sequential done. Running parallel...".to_string();
                }
                WorkerResult::ParallelDone {
                    result,
                    time,
                    work,
                    metrics,
                } => {
                    self.par_time_display =
                        Some(format!("T(p) = {:.4}s  |  W(p) = {}", time.as_secs_f64(), work));
                    self.points = result.points;
                    self.centroids = result.centroids;
                    self.current_metrics = Some(metrics.clone());
                    self.metrics_history.push(metrics);
                    self.is_running = false;
                    self.status_msg = "Comparison complete.".to_string();
                }
            }
        }
    }

    /// Get points to display (adaptive downsampling).
    fn display_points(&self) -> Vec<&Point> {
        const MAX_DISPLAY: usize = 50_000;
        if self.points.len() <= MAX_DISPLAY {
            self.points.iter().collect()
        } else {
            let mut rng = rand::thread_rng();
            let mut indices: Vec<usize> = (0..self.points.len()).collect();
            indices.shuffle(&mut rng);
            indices.truncate(MAX_DISPLAY);
            indices.iter().map(|&i| &self.points[i]).collect()
        }
    }

    /// Render the controls panel.
    fn ui_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Controls");
        ui.separator();

        ui.label(format!(
            "Detected CPU: {} logical processors",
            self.max_threads
        ));
        ui.add_space(4.0);

        // Thread count slider
        let mut p = self.num_threads as f64;
        ui.add(
            egui::Slider::new(&mut p, 1.0..=self.max_threads as f64)
                .step_by(1.0)
                .text("Threads (p)"),
        );
        self.num_threads = p as usize;

        // Cluster count slider
        let mut k = self.num_clusters as f64;
        ui.add(
            egui::Slider::new(&mut k, 2.0..=10.0)
                .step_by(1.0)
                .text("Clusters (K)"),
        );
        self.num_clusters = k as usize;

        // Point count slider (logarithmic for better UX across wide range)
        let mut n_log = (self.num_points as f64).log10();
        ui.add(
            egui::Slider::new(&mut n_log, 3.0..=5.7) // 1,000 to ~500,000
                .text("Points (N)")
                .custom_formatter(|v, _| format!("{}", 10.0_f64.powf(v) as usize))
                .custom_parser(|s| s.parse::<f64>().ok().map(|v| v.log10())),
        );
        self.num_points = 10.0_f64.powf(n_log) as usize;

        // Iterations slider
        let mut iters = self.max_iterations as f64;
        ui.add(
            egui::Slider::new(&mut iters, 5.0..=200.0)
                .step_by(5.0)
                .text("Iterations"),
        );
        self.max_iterations = iters as usize;

        // Overlap percentage slider
        ui.add(
            egui::Slider::new(&mut self.overlap_pct, 0.0..=0.5)
                .text("Overlap % (Redundancy)")
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
        );

        ui.add_space(8.0);

        // Buttons
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!self.is_running, egui::Button::new("Generate Data"))
                .clicked()
            {
                self.points =
                    generate_gaussian_blobs(self.num_points, self.num_clusters, 15.0);
                self.centroids.clear();
                self.current_metrics = None;
                self.seq_time_display = None;
                self.par_time_display = None;
                self.status_msg = "New data generated.".to_string();
            }

            if ui
                .add_enabled(!self.is_running, egui::Button::new("Run Comparison"))
                .clicked()
            {
                self.is_running = true;
                self.status_msg = "Running sequential...".to_string();
                self.seq_time_display = None;
                self.par_time_display = None;

                let _ = self.worker.cmd_sender.send(WorkerCommand::RunComparison {
                    points: self.points.clone(),
                    k: self.num_clusters,
                    iterations: self.max_iterations,
                    num_threads: self.num_threads,
                    overlap_pct: self.overlap_pct,
                });
            }

            if ui
                .add_enabled(!self.metrics_history.is_empty(), egui::Button::new("Clear History"))
                .clicked()
            {
                self.metrics_history.clear();
            }
        });

        ui.add_space(4.0);

        // Status
        if self.is_running {
            ui.spinner();
        }
        ui.label(&self.status_msg);

        // Timing displays
        if let Some(ref s) = self.seq_time_display {
            ui.monospace(s);
        }
        if let Some(ref s) = self.par_time_display {
            ui.monospace(s);
        }
    }

    /// Render the scatter plot.
    fn ui_scatter_plot(&self, ui: &mut egui::Ui) {
        let display_pts = self.display_points();

        let available_height = ui.available_height().max(200.0);

        Plot::new("scatter_plot")
            .legend(Legend::default())
            .height(available_height)
            .width(ui.available_width())
            .allow_boxed_zoom(false)
            .show(ui, |plot_ui| {
                // Plot data points grouped by cluster
                for cluster_idx in 0..self.num_clusters {
                    let color = CLUSTER_COLORS[cluster_idx % CLUSTER_COLORS.len()];
                    let cluster_pts: Vec<[f64; 2]> = display_pts
                        .iter()
                        .filter(|p| p.cluster == cluster_idx)
                        .map(|p| [p.x, p.y])
                        .collect();

                    if !cluster_pts.is_empty() {
                        plot_ui.points(
                            Points::new(PlotPoints::new(cluster_pts))
                                .name(format!("Cluster {}", cluster_idx))
                                .color(color)
                                .radius(1.5),
                        );
                    }
                }

                // Plot centroids as large diamond markers
                if !self.centroids.is_empty() {
                    let centroid_pts: Vec<[f64; 2]> =
                        self.centroids.iter().map(|c| [c.x, c.y]).collect();
                    plot_ui.points(
                        Points::new(PlotPoints::new(centroid_pts))
                            .name("Centroids")
                            .color(egui::Color32::WHITE)
                            .radius(6.0)
                            .shape(MarkerShape::Diamond),
                    );
                }
            });
    }

    /// Render a single metric row: name, value, and a tooltip description.
    fn metric_row(ui: &mut egui::Ui, name: &str, value: String, formula: &str, description: &str) {
        ui.label(name).on_hover_text(format!("{}\n\n{}", formula, description));
        ui.monospace(value);
        ui.label(
            egui::RichText::new(description)
                .small()
                .color(egui::Color32::GRAY),
        );
        ui.end_row();
    }

    /// Render the metrics text table.
    fn ui_metrics_table(&self, ui: &mut egui::Ui) {
        ui.heading("Metrics (Parhami)");
        ui.separator();

        if let Some(ref m) = self.current_metrics {
            // Raw timing and work counts
            ui.label(
                egui::RichText::new("Raw Measurements")
                    .strong()
                    .size(13.0),
            );
            ui.add_space(2.0);

            egui::Grid::new("raw_metrics_grid")
                .num_columns(3)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    ui.label("p (threads):");
                    ui.monospace(format!("{}", m.p));
                    ui.label(
                        egui::RichText::new("Number of parallel processors/threads used")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.end_row();

                    ui.label("T(1):");
                    ui.monospace(format!("{:.4}s", m.t1.as_secs_f64()));
                    ui.label(
                        egui::RichText::new("Sequential execution wall-clock time")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.end_row();

                    ui.label("T(p):");
                    ui.monospace(format!("{:.4}s", m.tp.as_secs_f64()));
                    ui.label(
                        egui::RichText::new("Parallel execution wall-clock time")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.end_row();

                    ui.label("W(1):");
                    ui.monospace(format!("{}", m.w1));
                    ui.label(
                        egui::RichText::new("Sequential work (total distance calculations)")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.end_row();

                    ui.label("W(p):");
                    ui.monospace(format!("{}", m.wp));
                    ui.label(
                        egui::RichText::new("Parallel work (includes redundant calculations)")
                            .small()
                            .color(egui::Color32::GRAY),
                    );
                    ui.end_row();
                });

            ui.add_space(8.0);
            ui.label(
                egui::RichText::new("Derived Metrics")
                    .strong()
                    .size(13.0),
            );
            ui.add_space(2.0);

            egui::Grid::new("derived_metrics_grid")
                .num_columns(3)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    Self::metric_row(
                        ui,
                        "S(p) Speedup:",
                        format!("{:.3}", m.speedup),
                        "S(p) = T(1) / T(p)",
                        "How many times faster the parallel version is",
                    );

                    Self::metric_row(
                        ui,
                        "E(p) Efficiency:",
                        format!("{:.3}", m.efficiency),
                        "E(p) = S(p) / p",
                        "Speedup per processor (ideal = 1.0)",
                    );

                    Self::metric_row(
                        ui,
                        "R(p) Redundancy:",
                        format!("{:.3}", m.redundancy),
                        "R(p) = W(p) / W(1)",
                        "Extra work ratio due to overlap (ideal = 1.0)",
                    );

                    Self::metric_row(
                        ui,
                        "U(p) Utilization:",
                        format!("{:.3}", m.utilization),
                        "U(p) = W(p) / (p * T(p)) normalized",
                        "Fraction of processor capacity used (0 to 1)",
                    );

                    Self::metric_row(
                        ui,
                        "Q(p) Quality:",
                        format!("{:.3}", m.quality),
                        "Q(p) = (E(p) * S(p)) / R(p)",
                        "Overall parallel quality (higher is better)",
                    );
                });
        } else {
            ui.label("Run a comparison to see metrics.");
        }
    }

    /// Render the line charts showing metrics history over p.
    fn ui_line_charts(&self, ui: &mut egui::Ui) {
        if self.metrics_history.is_empty() {
            ui.label("Run comparisons at different thread counts to build charts.");
            return;
        }

        ui.heading("Metrics vs Threads");
        ui.separator();

        // Sort history by p for clean line rendering
        let mut sorted: Vec<&RunMetrics> = self.metrics_history.iter().collect();
        sorted.sort_by_key(|m| m.p);

        let speedup_pts: PlotPoints =
            PlotPoints::new(sorted.iter().map(|m| [m.p as f64, m.speedup]).collect());
        let efficiency_pts: PlotPoints =
            PlotPoints::new(sorted.iter().map(|m| [m.p as f64, m.efficiency]).collect());
        let redundancy_pts: PlotPoints =
            PlotPoints::new(sorted.iter().map(|m| [m.p as f64, m.redundancy]).collect());
        let quality_pts: PlotPoints =
            PlotPoints::new(sorted.iter().map(|m| [m.p as f64, m.quality]).collect());
        let utilization_pts: PlotPoints =
            PlotPoints::new(sorted.iter().map(|m| [m.p as f64, m.utilization]).collect());

        let chart_height = 120.0;

        Plot::new("speedup_chart")
            .legend(Legend::default())
            .height(chart_height)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(speedup_pts)
                        .name("S(p) Speedup")
                        .color(egui::Color32::from_rgb(31, 119, 180)),
                );
            });

        Plot::new("efficiency_chart")
            .legend(Legend::default())
            .height(chart_height)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(efficiency_pts)
                        .name("E(p) Efficiency")
                        .color(egui::Color32::from_rgb(44, 160, 44)),
                );
            });

        Plot::new("redundancy_chart")
            .legend(Legend::default())
            .height(chart_height)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(redundancy_pts)
                        .name("R(p) Redundancy")
                        .color(egui::Color32::from_rgb(214, 39, 40)),
                );
            });

        Plot::new("utilization_chart")
            .legend(Legend::default())
            .height(chart_height)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(utilization_pts)
                        .name("U(p) Utilization")
                        .color(egui::Color32::from_rgb(255, 127, 14)),
                );
            });

        Plot::new("quality_chart")
            .legend(Legend::default())
            .height(chart_height)
            .allow_drag(false)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(quality_pts)
                        .name("Q(p) Quality")
                        .color(egui::Color32::from_rgb(148, 103, 189)),
                );
            });
    }
}

impl eframe::App for KMeansApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Poll worker results each frame (non-blocking)
        self.poll_results();

        // Top panel: scatter plot (fixed height to prevent layout oscillation)
        egui::TopBottomPanel::top("scatter_panel")
            .exact_height(ctx.screen_rect().height() * 0.55)
            .show(ctx, |ui| {
                ui.heading("K-Means Clustering \u{2014} 2D Scatter Plot");
                self.ui_scatter_plot(ui);
            });

        // Bottom area: controls on left, metrics on right
        egui::SidePanel::left("controls_panel")
            .resizable(true)
            .default_width(320.0)
            .min_width(280.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.ui_controls(ui);
                });
            });

        // Remaining central area: metrics table + line charts
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.ui_metrics_table(ui);
                ui.add_space(12.0);
                self.ui_line_charts(ui);
            });
        });

        // Request repaint while running to show spinner
        if self.is_running {
            ctx.request_repaint();
        }
    }
}
