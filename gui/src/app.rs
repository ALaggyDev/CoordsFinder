use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use coordsfinder::config::IntRange;
use coordsfinder::search::Search;
use coordsfinder::search::plan::PlanSummary;
use coordsfinder::types::Match;
use eframe::egui::{self, Align, Layout, RichText, Ui};

use crate::details;
use crate::format;
use crate::scan::{Backend, PREVIEW_LIMIT, ScanJob, ScanResult, ScanStatus};
use crate::task::Task;

/// Polling interval for short background jobs such as config loading and export.
const TASK_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// Visible scan progress updates balance smoothness with readability.
const SCAN_POLL_INTERVAL: Duration = Duration::from_millis(250);

struct Config {
    search: Arc<Search>,
    warning: Option<String>,
    cpu_plan: Result<PlanSummary, String>,
    gpu_plan: Result<PlanSummary, String>,
}

impl Config {
    /// Returns the plan for the selected backend without opening a device.
    fn plan(&self, backend: Backend) -> Result<PlanSummary, &str> {
        let plan = match backend {
            Backend::Cpu => &self.cpu_plan,
            Backend::Gpu => &self.gpu_plan,
            Backend::Auto if self.gpu_plan.is_ok() => &self.gpu_plan,
            Backend::Auto => &self.cpu_plan,
        };
        plan.as_ref().copied().map_err(String::as_str)
    }
}

enum ConfigInput {
    File(PathBuf),
    Pasted(String),
}

#[derive(Default)]
pub struct App {
    config: Option<Config>,
    loading: Option<Task<Config>>,
    config_error: Option<String>,
    paste_open: bool,
    paste_focus: bool,
    pasted_config: String,
    backend: Backend,
    scan_backend: Option<Backend>,
    details_open: bool,
    scan: Option<ScanJob>,
    last_scan_poll: Option<Instant>,
    scan_status: ScanStatus,
    scan_result: Option<Result<ScanResult, String>>,
    matches: Vec<Match>,
    scan_id: u64,
    export: Option<Task<PathBuf>>,
    export_result: Option<Result<PathBuf, String>>,
}

impl App {
    pub fn new(path: Option<PathBuf>) -> Self {
        let mut app = Self::default();
        if let Some(path) = path {
            app.load(ConfigInput::File(path));
        }
        app
    }

    fn load(&mut self, input: ConfigInput) {
        self.config_error = None;
        match Task::start("config loading", move || {
            let search = match input {
                ConfigInput::File(path) => Search::load(path)?,
                ConfigInput::Pasted(text) => Search::parse(&text, "Pasted config")?,
            };
            let warning = search.warning();
            let cpu_plan = search.prepare_cpu().map(|plan| plan.summary());
            let gpu_plan = search.prepare_gpu().map(|plan| plan.summary());
            Ok(Config {
                search: Arc::new(search),
                warning,
                cpu_plan,
                gpu_plan,
            })
        }) {
            Ok(task) => self.loading = Some(task),
            Err(error) => self.config_error = Some(error),
        }
    }

    fn clear_results(&mut self) {
        self.scan_backend = None;
        self.last_scan_poll = None;
        self.scan_status = ScanStatus::default();
        self.scan_result = None;
        self.matches.clear();
        self.scan_id += 1;
        self.export_result = None;
    }

    fn start_scan(&mut self) {
        let Some(config) = &self.config else { return };
        let job = ScanJob::start(Arc::clone(&config.search), self.backend);
        self.clear_results();
        self.scan_backend = Some(self.backend);
        match job {
            Ok(job) => self.scan = Some(job),
            Err(error) => self.scan_result = Some(Err(error)),
        }
    }

    fn busy(&self) -> bool {
        self.loading.is_some() || self.scan.is_some() || self.export.is_some()
    }

    fn open_dialog(&mut self, frame: &eframe::Frame) {
        let dialog = rfd::FileDialog::new()
            .set_parent(frame)
            .add_filter("Search configs", &["toml", "json", "conf"]);
        let dialog = if let Some(directory) = self
            .config
            .as_ref()
            .and_then(|c| c.search.info().source.parent())
            .filter(|path| !path.as_os_str().is_empty())
        {
            dialog.set_directory(directory)
        } else {
            dialog
        };
        if let Some(path) = dialog.pick_file() {
            self.load(ConfigInput::File(path));
        }
    }

    fn export_dialog(&mut self, frame: &eframe::Frame) {
        let Some(Ok(result)) = &self.scan_result else {
            return;
        };
        let Some(path) = rfd::FileDialog::new()
            .set_parent(frame)
            .add_filter("CSV", &["csv"])
            .set_file_name("matches.csv")
            .save_file()
        else {
            return;
        };
        self.export_result = None;
        match result.export(path) {
            Ok(task) => self.export = Some(task),
            Err(error) => self.export_result = Some(Err(error)),
        }
    }

    fn config_panel(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal(|ui| {
            ui.strong("Search config");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.busy(), egui::Button::new("Open config…"))
                    .clicked()
                {
                    self.open_dialog(frame);
                }
                if ui
                    .add_enabled(!self.busy(), egui::Button::new("Enter config…"))
                    .clicked()
                {
                    self.paste_open = true;
                    self.paste_focus = true;
                    self.config_error = None;
                }
            });
        });
        if self.loading.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading config…");
            });
        } else if let Some(config) = &self.config {
            config_summary(ui, config);
        } else {
            ui.weak("Open, drop, or paste a TOML, JSON, or legacy .conf config.");
        }
        if !self.paste_open
            && let Some(error) = &self.config_error
        {
            show_error(ui, "config error", error);
        }
    }

    fn paste_dialog(&mut self, ctx: &egui::Context) {
        let validating = self.loading.is_some();
        let modal = egui::Modal::new(egui::Id::unique("paste config")).show(ctx, |ui| {
            ui.set_width(500.0);
            ui.heading("Enter a search config");
            let hint = ui.label("Paste or type TOML, JSON, or legacy .conf");
            let editor = egui::ScrollArea::vertical()
                .max_height(260.0)
                .show(ui, |ui| {
                    ui.add_enabled(
                        !validating,
                        egui::TextEdit::multiline(&mut self.pasted_config)
                            .font(egui::TextStyle::Monospace)
                            .desired_rows(12)
                            .desired_width(f32::INFINITY),
                    )
                })
                .inner
                .labelled_by(hint.id);
            if self.paste_focus {
                editor.request_focus();
                self.paste_focus = false;
            }
            if let Some(error) = &self.config_error {
                show_error(ui, "pasted config error", error);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let can_load = !validating && !self.pasted_config.trim().is_empty();
                let load = if validating {
                    "Validating…"
                } else {
                    "Load config"
                };
                if ui.add_enabled(can_load, egui::Button::new(load)).clicked() {
                    self.load(ConfigInput::Pasted(self.pasted_config.clone()));
                }
                ui.add_enabled(!validating, egui::Button::new("Close"))
                    .clicked()
            })
            .inner
        });
        if !validating && (modal.inner || modal.should_close()) {
            self.paste_open = false;
            self.config_error = None;
        }
    }

    fn details_window(&mut self, ctx: &egui::Context) {
        let Some(config) = &self.config else { return };
        let report = details::report(
            &config.search,
            self.scan_backend.unwrap_or(self.backend),
            &self.scan_status,
            self.scan_phase(),
            self.scan_result
                .as_ref()
                .and_then(|result| result.as_ref().err().map(String::as_str)),
        );
        egui::Window::new("Technical details")
            .open(&mut self.details_open)
            .default_size([580.0, 420.0])
            .show(ctx, |ui| {
                if ui.button("Copy details").clicked() {
                    ctx.copy_text(report.clone());
                }
                egui::ScrollArea::both()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(RichText::new(report).monospace())
                                .extend()
                                .selectable(true),
                        );
                    });
            });
    }

    /// Returns the active scan plan or the selected backend's planned work.
    fn current_plan(&self) -> Option<PlanSummary> {
        if let Some(progress) = self.scan_status.progress {
            return Some(progress.plan);
        }
        if self.scan_result.is_some() {
            return None;
        }
        let backend = if self.scan_status.fallback.is_some() {
            Backend::Cpu
        } else {
            self.backend
        };
        self.config.as_ref()?.plan(backend).ok()
    }

    fn scan_phase(&self) -> &'static str {
        if let Some(scan) = &self.scan {
            if scan.cancelling() {
                "Waiting for scan to stop…"
            } else if self.scan_status.progress.is_some() {
                "Scanning…"
            } else if self.backend != Backend::Cpu && self.scan_status.fallback.is_none() {
                "Initializing GPU…"
            } else {
                "Preparing scan…"
            }
        } else {
            match &self.scan_result {
                Some(Ok(result)) if result.cancelled => "Scan cancelled",
                Some(Ok(_)) => "Scan complete",
                Some(Err(_)) => "Scan failed",
                None => "Ready",
            }
        }
    }

    fn scan_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.strong("Scan");
            ui.add_space(10.0);
            ui.add_enabled_ui(!self.busy(), |ui| {
                let label = ui.label("Backend");
                let combo = egui::ComboBox::from_id_salt("scan backend")
                    .selected_text(self.backend.label())
                    .width(78.0)
                    .show_ui(ui, |ui| {
                        for backend in Backend::ALL {
                            ui.selectable_value(&mut self.backend, backend, backend.label());
                        }
                    });
                combo
                    .response
                    .labelled_by(label.id)
                    .on_hover_text("Compute backend. Auto tries GPU, then CPU.");
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(scan) = &self.scan {
                    let button = egui::Button::new(if scan.cancelling() {
                        "Cancelling…"
                    } else {
                        "Cancel"
                    });
                    if ui.add_enabled(!scan.cancelling(), button).clicked() {
                        scan.cancel();
                    }
                } else if ui
                    .add_enabled(
                        !self.busy() && self.config.is_some(),
                        egui::Button::new("Start scan"),
                    )
                    .clicked()
                {
                    self.start_scan();
                }
                if ui
                    .add_enabled(
                        self.config.is_some() && self.loading.is_none(),
                        egui::Button::new("Details…"),
                    )
                    .clicked()
                {
                    self.details_open = true;
                }
            });
        });

        ui.horizontal_wrapped(|ui| {
            if self.scan.is_some() && self.scan_status.progress.is_none() {
                ui.spinner();
            }
            ui.label(self.scan_phase());
            if let Some(device) = &self.scan_status.device {
                ui.weak(device);
            }
            if let Some(fallback) = &self.scan_status.fallback {
                ui.weak("GPU unavailable — using CPU")
                    .on_hover_text(fallback);
            }
        });
        if let Some(plan) = self.current_plan() {
            ui.weak(format!("Work plan: {}", plan_label(plan)));
        }
        if let Some(progress) = self.scan_status.progress {
            let completed = matches!(&self.scan_result, Some(Ok(result)) if !result.cancelled);
            let fraction = if completed {
                1.0
            } else if progress.total == 0 {
                0.0
            } else {
                (progress.done as f64 / progress.total as f64) as f32
            };
            ui.add(egui::ProgressBar::new(fraction).show_percentage());
            if let Some(elapsed) = self.scan_status.elapsed() {
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format!(
                        "{} / {} {}",
                        format::count(progress.done),
                        format::count(progress.total),
                        progress.unit()
                    ));
                    ui.weak(format!("{} elapsed", details::duration(elapsed)));
                    if let Some(rate) = progress.rate(elapsed) {
                        ui.weak(format!("{} {}/s", format::rate(rate), progress.unit()));
                    }
                    if self.scan.is_some()
                        && self.scan_status.finished.is_none()
                        && let Some(eta) = progress.remaining(elapsed)
                    {
                        ui.weak(format!("{} left", details::duration(eta)));
                    }
                });
            }
        }
        if let Some(Err(error)) = &self.scan_result {
            show_error(ui, "scan error", error);
        }
    }

    fn results_panel(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        ui.horizontal(|ui| {
            ui.strong("Matches");
            ui.label(format::count(self.scan_status.count));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let can_export = !self.busy()
                    && self.scan_status.count > 0
                    && matches!(&self.scan_result, Some(Ok(_)));
                let label = if self.export.is_some() {
                    "Saving…"
                } else {
                    "Export CSV…"
                };
                if ui
                    .add_enabled(can_export, egui::Button::new(label))
                    .clicked()
                {
                    self.export_dialog(frame);
                }
            });
        });
        match &self.export_result {
            Some(Ok(path)) => {
                let message = format!("Saved {}", path.display());
                ui.add(egui::Label::new(&message).truncate())
                    .on_hover_text(message);
            }
            Some(Err(error)) => show_error(ui, "export error", error),
            None => {}
        }

        if self.matches.is_empty() {
            if matches!(&self.scan_result, Some(Ok(result)) if !result.cancelled) {
                ui.weak("No coordinates matched this search.");
            }
            return;
        }
        if self.scan_status.count > PREVIEW_LIMIT as u64 {
            ui.weak(format!(
                "Showing the first {} matches. CSV export includes every match.",
                format::count(PREVIEW_LIMIT as u64)
            ));
        }
        let resolves_height = self
            .config
            .as_ref()
            .is_some_and(|config| config.search.info().resolves_height);
        matches_table(ui, &self.matches, resolves_height, self.scan_id);
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        if let Some(result) = self.loading.as_ref().and_then(Task::poll) {
            self.loading = None;
            match result {
                Ok(config) => {
                    self.paste_open = false;
                    self.config = Some(config);
                    self.clear_results();
                }
                Err(error) => self.config_error = Some(error),
            }
        }
        let poll_scan = self.scan.is_some()
            && self
                .last_scan_poll
                .is_none_or(|last| last.elapsed() >= SCAN_POLL_INTERVAL);
        if poll_scan {
            self.last_scan_poll = Some(Instant::now());
            if let Some(scan) = &self.scan {
                let (status, result) = scan.poll(&mut self.matches);
                self.scan_status = status;
                if let Some(result) = result {
                    self.scan = None;
                    self.last_scan_poll = None;
                    self.scan_result = Some(result);
                }
            }
        }
        if let Some(result) = self.export.as_ref().and_then(Task::poll) {
            self.export = None;
            self.export_result = Some(result);
        }
        if !self.busy() && !self.paste_open {
            let dropped = ctx.input(|input| {
                input.raw.dropped_files.iter().find_map(|file| {
                    (!file.path().as_os_str().is_empty()).then(|| file.path().to_owned())
                })
            });
            if let Some(path) = dropped {
                self.load(ConfigInput::File(path));
            }
        }
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(ui.style()).inner_margin(egui::Margin::same(18)))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                ui.heading(RichText::new("CoordsFinder").size(26.0).strong());
                panel(ui, |ui| self.config_panel(ui, frame));
                panel(ui, |ui| self.scan_panel(ui));
                ui.add_space(4.0);
                self.results_panel(ui, frame);
            });
        if self.details_open {
            self.details_window(ui.ctx());
        }
        if self.paste_open {
            self.paste_dialog(ui.ctx());
        }
        // Button clicks can start work after the logic pass has run.
        if self.busy() {
            let interval = if self.scan.is_some() {
                match self.last_scan_poll {
                    Some(last) => SCAN_POLL_INTERVAL.saturating_sub(last.elapsed()),
                    None => Duration::from_millis(50),
                }
            } else {
                TASK_POLL_INTERVAL
            };
            ui.ctx().request_repaint_after(interval);
        }
    }
}

fn panel(ui: &mut Ui, content: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .stroke(ui.visuals().widgets.noninteractive.bg_stroke)
        .corner_radius(8)
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            content(ui);
        });
}

fn config_summary(ui: &mut Ui, config: &Config) {
    let info = config.search.info();
    let settings = config.search.settings();
    let name = info
        .source
        .file_name()
        .unwrap_or(info.source.as_os_str())
        .to_string_lossy();
    ui.add(egui::Label::new(RichText::new(name).strong()).truncate())
        .on_hover_text(info.source.display().to_string());

    let game = match &info.game_version {
        Some(version) => format!("{} {version}", info.edition),
        None => info.edition.to_string(),
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(game);
        ui.weak(details::input_format(info.format));
        for (label, count, rule) in [
            (
                "Faces",
                info.face_observations,
                info.texture_rule.as_deref(),
            ),
            (
                "Offsets",
                info.offset_observations,
                info.offset_rule.as_deref(),
            ),
            (
                "Gradients",
                info.gradient_observations,
                info.gradient_rule.as_deref(),
            ),
        ] {
            if count > 0 {
                let rule = rule.map(|rule| format!(" ({rule})")).unwrap_or_default();
                ui.weak(format!("{label}: {}{rule}", format::count(count as u64)));
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("X {}", range(settings.x_range)));
        if info.resolves_height {
            ui.label(format!("Y {}", range(settings.y_range)));
        } else {
            ui.label("Y unknown");
        }
        ui.label(format!("Z {}", range(settings.z_range)));
    });
    let headings = settings
        .headings
        .iter()
        .map(|heading| format!("{heading}°"))
        .collect::<Vec<_>>()
        .join(", ");
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Headings: {headings}"));
        ui.weak(format!(
            "Scan order: {}",
            details::scan_order(settings.order)
        ));
        ui.weak(format!("Error budget: {} blocks", settings.max_errors));
    });
    if let Some(warning) = &config.warning {
        ui.add(
            egui::Label::new(RichText::new(warning).color(ui.visuals().warn_fg_color)).truncate(),
        )
        .on_hover_text(warning);
    }
}

fn range(bounds: IntRange) -> String {
    format!("{} to {}", bounds.start, bounds.end - 1)
}

/// Describes a prepared work plan for the scan panel.
fn plan_label(plan: PlanSummary) -> String {
    match plan {
        PlanSummary::Tiles {
            items,
            candidates,
            saturated,
        } => {
            let candidates = if saturated {
                format!("more than {} candidates", format::count(candidates))
            } else {
                format!("{} candidates", format::count(candidates))
            };
            format!("{} tiles · {candidates}", format::count(items as u64))
        }
        PlanSummary::OffsetPrefixes { items } => format!(
            "{} seed prefixes (CPU bit lifting)",
            format::count(items as u64)
        ),
    }
}

fn show_error(ui: &mut Ui, id: &str, error: &str) {
    egui::ScrollArea::vertical()
        .id_salt(id)
        .max_height(64.0)
        .show(ui, |ui| {
            ui.colored_label(ui.visuals().error_fg_color, error);
        });
}

fn matches_table(ui: &mut Ui, matches: &[Match], resolves_height: bool, scan_id: u64) {
    ui.columns(6, |columns| {
        for (column, label) in columns
            .iter_mut()
            .zip(["X", "Y", "Z", "Heading", "Mismatches"])
        {
            column.strong(label);
        }
    });
    ui.separator();

    let row_height = ui.spacing().interact_size.y;
    egui::ScrollArea::vertical()
        .id_salt(("match rows", scan_id))
        .auto_shrink([false, false])
        .show_rows(ui, row_height, matches.len(), |ui, visible| {
            for row in visible {
                let m = matches[row];
                let y = if resolves_height {
                    m.y.to_string()
                } else {
                    "?".into()
                };
                ui.push_id(row, |ui| {
                    ui.columns(6, |columns| {
                        columns[0].monospace(m.x.to_string());
                        columns[1].monospace(&y);
                        columns[2].monospace(m.z.to_string());
                        columns[3].monospace(format!("{}°", m.direction));
                        columns[4].monospace(m.mismatches.to_string());
                        if columns[5]
                            .button("Copy")
                            .on_hover_text("Copy X Y Z")
                            .clicked()
                        {
                            columns[5].ctx().copy_text(format!("{} {y} {}", m.x, m.z));
                        }
                    });
                });
            }
        });
}
