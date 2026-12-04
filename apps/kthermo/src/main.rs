#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::Path;

fn main() -> anyhow::Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--headless-showcase") {
        let dir = args.get(1).map(String::as_str).unwrap_or("screenshots");
        // Deterministic renders: ignore the user's persisted UI preferences.
        std::env::set_var("KTHERMO_NO_PREFS", "1");
        kthermo::render_headless_showcase(Path::new(dir))?;
        println!("Rendered KThermo showcase screenshots to {dir}");
        return Ok(());
    }

    let event_loop = winit::event_loop::EventLoop::new()?;
    kthermo::run_event_loop(event_loop)
}
