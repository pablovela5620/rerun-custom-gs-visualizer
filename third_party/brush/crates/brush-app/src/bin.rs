#![recursion_limit = "256"]

mod shared;

use brush_cli::Cli;
use brush_process::create_process;
use brush_ui::app::{App, StartupCameraPreset};
use clap::Parser;
use glam::Vec3;
use serde::Deserialize;
use std::path::Path;

use crate::shared::startup;

#[cfg(target_family = "windows")]
fn is_console() -> bool {
    let mut buffer = [0u32; 1];

    // SAFETY: FFI, buffer is large enough.
    unsafe {
        use winapi::um::wincon::GetConsoleProcessList;
        let count = GetConsoleProcessList(buffer.as_mut_ptr(), 1);
        count != 1
    }
}

#[allow(clippy::unnecessary_wraps)] // Error isn't need on wasm but that's ok.
fn main() -> Result<(), anyhow::Error> {
    let args = Cli::parse().validate()?;
    let startup_camera = args
        .camera_preset
        .as_deref()
        .map(load_camera_preset)
        .transpose()?;

    startup();

    #[cfg(target_family = "windows")]
    if args.with_viewer && !is_console() {
        // Hide the console window on windows when running as a GUI.
        // SAFETY: FFI.
        unsafe {
            winapi::um::wincon::FreeConsole();
        };
    }

    #[cfg(feature = "tracy")]
    {
        use tracing_subscriber::layer::SubscriberExt;

        tracing::subscriber::set_global_default(
            tracing_subscriber::registry().with(tracing_tracy::TracyLayer::default()),
        )
        .expect("Failed to set tracing subscriber");
    }

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to initialize tokio runtime")
        .block_on(async move {
            // Create initial process if source is provided
            let init_process = args.source.map(|source| {
                create_process(
                    source,
                    #[cfg(feature = "training")]
                    {
                        let cli_config = args.train_stream.clone();
                        async move |init| {
                            brush_process::args_file::merge_configs(&init, &cli_config)
                        }
                    },
                )
            });

            if args.with_viewer {
                env_logger::builder()
                    .target(env_logger::Target::Stdout)
                    .init();

                let icon = eframe::icon_data::from_png_bytes(
                    &include_bytes!("../assets/icon-256.png")[..],
                )
                .expect("Failed to load icon");

                let native_options = eframe::NativeOptions {
                    // Build app display.
                    viewport: egui::ViewportBuilder::default()
                        .with_inner_size(egui::Vec2::new(1450.0, 1200.0))
                        .with_active(true)
                        .with_icon(std::sync::Arc::new(icon)),
                    wgpu_options: brush_ui::create_egui_options(),
                    persist_window: true,
                    ..Default::default()
                };

                let title = if cfg!(debug_assertions) {
                    "Brush  -  Debug"
                } else {
                    "Brush"
                };

                // UI will init the burn device.
                eframe::run_native(
                    title,
                    native_options,
                    Box::new(move |cc| {
                        Ok(Box::new(App::new(
                            cc,
                            init_process,
                            startup_camera.clone(),
                            args.show_fps_overlay,
                        )))
                    }),
                )?;
            } else {
                // Manually init the device.
                brush_process::burn_init_setup().await;
                brush_cli::run_cli_ui(
                    init_process.expect("Must provide a source"),
                    args.train_stream,
                )
                .await?;
            }

            anyhow::Result::<(), anyhow::Error>::Ok(())
        })?;

    Ok(())
}

#[derive(Deserialize)]
struct CameraPresetFile {
    position: [f32; 3],
    look_target: [f32; 3],
    up: [f32; 3],
    fov_y_degrees: f64,
}

fn load_camera_preset(path: &Path) -> Result<StartupCameraPreset, anyhow::Error> {
    let contents = std::fs::read_to_string(path)
        .map_err(anyhow::Error::from)
        .map_err(|err| anyhow::anyhow!("failed to read camera preset {}: {err}", path.display()))?;
    let preset: CameraPresetFile = serde_json::from_str(&contents)
        .map_err(anyhow::Error::from)
        .map_err(|err| {
            anyhow::anyhow!("failed to parse camera preset {}: {err}", path.display())
        })?;

    let position = Vec3::from_array(preset.position);
    let look_target = Vec3::from_array(preset.look_target);
    let up = Vec3::from_array(preset.up);

    anyhow::ensure!(
        position.is_finite() && look_target.is_finite() && up.is_finite(),
        "camera preset {} contains non-finite values",
        path.display()
    );
    anyhow::ensure!(
        position.distance_squared(look_target) > 1e-6,
        "camera preset {} has identical position and look_target",
        path.display()
    );
    anyhow::ensure!(
        up.length_squared() > 1e-6,
        "camera preset {} has a zero up vector",
        path.display()
    );
    anyhow::ensure!(
        preset.fov_y_degrees > 1.0 && preset.fov_y_degrees < 179.0,
        "camera preset {} has an invalid fov_y_degrees",
        path.display()
    );

    Ok(StartupCameraPreset {
        position,
        look_target,
        up,
        fov_y_radians: preset.fov_y_degrees.to_radians(),
    })
}
