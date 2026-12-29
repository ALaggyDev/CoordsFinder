#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod details;
mod format;
mod scan;
mod task;

fn main() {
    let config = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([800.0, 660.0])
            .with_min_inner_size([620.0, 560.0])
            .with_app_id("io.github.ALaggyDev.CoordsFinder"),
        ..Default::default()
    };
    if let Err(error) = eframe::run_native(
        "CoordsFinder",
        options,
        Box::new(move |_| Ok(Box::new(app::App::new(config)))),
    ) {
        eprintln!("Could not open CoordsFinder: {error}");
        rfd::MessageDialog::new()
            .set_title("CoordsFinder")
            .set_level(rfd::MessageLevel::Error)
            .set_description(format!("Could not open CoordsFinder: {error}"))
            .show();
        std::process::exit(1);
    }
}
