//! Native app glue: embeds Rerun, owns egui controls, and delegates loading/benchmark work.

mod benchmark;
mod blueprint;
mod cli;
mod loading;

use std::sync::Arc;
use std::time::Instant;

use camino::Utf8PathBuf;
use re_data_source::LogDataSource;
use re_log_channel::{LogReceiver, LogSender};
use re_log_types::FileSource;
use re_renderer::external::wgpu;
use re_sdk::sink::CallbackSink;
use re_sdk_types::View as _;
use re_viewer::SystemCommandSender as _;
use re_viewer::external::{eframe, egui};

pub use cli::CliArgs;

use self::benchmark::BenchmarkRun;
use self::blueprint::{send_startup_blueprint, startup_view_id};
use self::cli::{APP_ID, RECORDING_NAME, SceneSources};
use self::loading::synthetic_scene;
use crate::camera_preset::CameraPreset;
use crate::io::colmap::ColmapScene;
use crate::render_state::{
    REQUESTED_RENDERER_PREFERENCE, RenderMode, RendererPath, SHARED_RENDER_STATE,
};
use crate::scene::GaussianSet;

pub struct GsplatApp {
    viewer: re_viewer::App,
    recording: rerun::RecordingStream,
    sources: SceneSources,
    gaussians: Option<GaussianSet>,
    colmap: Option<ColmapScene>,
    status_line: String,
    last_error: Option<String>,
    benchmark: Option<BenchmarkRun>,
    show_controls: bool,
    capture_screenshot: Option<CaptureScreenshotRun>,
}

struct CaptureScreenshotRun {
    started_at: Instant,
    delay_seconds: f32,
    output_path: Utf8PathBuf,
    view_id: re_viewer_context::ViewId,
    requested: bool,
    completed: bool,
}

impl GsplatApp {
    pub fn new(
        mut viewer: re_viewer::App,
        recording: rerun::RecordingStream,
        receiver: LogReceiver,
        args: CliArgs,
    ) -> anyhow::Result<Self> {
        viewer.add_log_receiver(receiver);
        let startup_camera_preset = args
            .camera_preset
            .as_deref()
            .map(CameraPreset::load)
            .transpose()?;
        send_startup_blueprint(&recording, startup_camera_preset.as_ref())?;

        if let Some(max_splats) = args.max_splats {
            SHARED_RENDER_STATE
                .lock()
                .unwrap()
                .controls
                .max_splats_rendered = max_splats;
        }

        let mut app = Self {
            viewer,
            recording,
            sources: SceneSources {
                ply_path: args.ply,
                rrd_path: args.rrd,
                colmap_path: args.colmap,
                image_root: args.images,
                camera_preset_path: args.camera_preset,
            },
            gaussians: None,
            colmap: None,
            status_line: "No scene loaded yet".to_owned(),
            last_error: None,
            benchmark: args.benchmark_seconds.map(|seconds| {
                BenchmarkRun::new(seconds, args.benchmark_warmup_seconds, args.benchmark_json)
            }),
            show_controls: !args.hide_controls && args.benchmark_seconds.is_none(),
            capture_screenshot: args
                .capture_view_screenshot
                .map(|path| CaptureScreenshotRun {
                    started_at: Instant::now(),
                    delay_seconds: args.capture_delay_seconds.max(0.0),
                    output_path: Utf8PathBuf::from_path_buf(path)
                        .expect("capture_view_screenshot path must be valid UTF-8"),
                    view_id: startup_view_id(),
                    requested: false,
                    completed: false,
                }),
        };

        if let Some(rrd_path) = app.sources.rrd_path.clone() {
            app.load_external_recording(rrd_path);
        } else if let Err(err) = app.reload_from_sources() {
            app.last_error = Some(err.to_string());
            app.gaussians = Some(synthetic_scene());
            app.colmap = None;
            app.relog_scene()?;
        }

        Ok(app)
    }

    pub fn setup_recording(log_tx: LogSender) -> anyhow::Result<rerun::RecordingStream> {
        let recording = rerun::RecordingStreamBuilder::new(APP_ID)
            .recording_name(RECORDING_NAME)
            .buffered()?;

        recording.set_sink(Box::new(CallbackSink::new(move |msgs| {
            for msg in msgs {
                let _ = log_tx.send(msg.clone().into());
            }
        })));

        Ok(recording)
    }

    fn update_capture_screenshot(&mut self, ctx: &egui::Context) {
        // The regression tooling drives the live viewer through this path and waits for a real
        // per-view screenshot rather than scraping the window contents.
        let Some(capture) = self.capture_screenshot.as_mut() else {
            return;
        };
        if capture.completed {
            return;
        }

        ctx.request_repaint();

        if !capture.requested && capture.started_at.elapsed().as_secs_f32() >= capture.delay_seconds
        {
            let _ = std::fs::remove_file(capture.output_path.as_std_path());
            self.viewer
                .command_sender
                .send_system(re_viewer::SystemCommand::SaveScreenshot {
                    target: re_viewer_context::ScreenshotTarget::SaveToPath(
                        capture.output_path.clone(),
                    ),
                    view_id: Some(capture.view_id),
                });
            capture.requested = true;
        }

        if capture.requested && capture.output_path.as_std_path().exists() {
            println!("CAPTURE_SCREENSHOT {}", capture.output_path);
            capture.completed = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn load_external_recording(&mut self, path: std::path::PathBuf) {
        self.gaussians = None;
        self.colmap = None;
        self.last_error = None;
        self.status_line = format!("Loading external recording from {}", path.display());
        self.viewer
            .command_sender
            .send_system(re_viewer::SystemCommand::LoadDataSource(
                LogDataSource::FilePath {
                    file_source: FileSource::Cli,
                    path,
                    follow: false,
                },
            ));
        let mut shared = SHARED_RENDER_STATE.lock().unwrap();
        shared.stats.total_splats = 0;
        shared.scene_generation = shared.scene_generation.wrapping_add(1);
    }

    fn controls_ui(&mut self, ctx: &egui::Context) {
        // The panel only talks to `SHARED_RENDER_STATE`, so UI stays decoupled from the renderer.
        if !self.show_controls {
            return;
        }

        let (stats, renderer_diagnostics, mut controls) = {
            let shared_state = SHARED_RENDER_STATE.lock().unwrap();
            (
                shared_state.stats.clone(),
                shared_state.renderer.clone(),
                shared_state.controls.clone(),
            )
        };
        let mut relog_needed = false;

        egui::SidePanel::left("gsplat_controls")
            .resizable(true)
            .default_width(290.0)
            .show(ctx, |ui| {
                ui.heading("Gaussian Splats");
                ui.label(&self.status_line);
                if let Some(error) = &self.last_error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }

                ui.separator();
                ui.label(format!("Loaded splats: {}", stats.total_splats));
                ui.label(format!("Visible splats: {}", stats.visible_splats));
                ui.label(format!("Drawn splats: {}", stats.drawn_splats));
                if renderer_diagnostics.renderer_path == RendererPath::ComputeProjection {
                    ui.label(format!(
                        "Tile intersections: {}",
                        stats.tile_intersections
                    ));
                    ui.label(format!(
                        "Intersection capacity: {}{}",
                        stats.intersection_capacity,
                        if stats.intersection_capacity_saturated {
                            " (saturated)"
                        } else {
                            ""
                        }
                    ));
                }
                ui.label(format!(
                    "Batch cache hits/misses: {}/{}",
                    stats.cache_hits, stats.cache_misses
                ));
                ui.label(format!(
                    "Renderer path: {}",
                    renderer_diagnostics.renderer_path.label()
                ));
                ui.label(format!(
                    "Renderer tier/backend: {}/{}",
                    renderer_diagnostics.capability_tier,
                    renderer_diagnostics.backend_type
                ));
                ui.label(format!(
                    "Compute storage buffers/stage: {}",
                    renderer_diagnostics.storage_buffers_per_shader_stage
                ));
                if renderer_diagnostics.renderer_path == RendererPath::ComputeProjection {
                    ui.small(
                        "Visible/drawn counts are GPU-candidate counts until GPU stats plumbing lands.",
                    );
                }

                ui.separator();
                ui.label("Frame timings (CPU submit)");
                ui.label(format!("Query/decode: {:.2} ms", stats.timings.query_ms));
                ui.label(format!(
                    "{}: {:.2} ms",
                    if renderer_diagnostics.renderer_path == RendererPath::ComputeProjection {
                        "Candidate pass"
                    } else {
                        "Project/cull"
                    },
                    stats.timings.project_ms
                ));
                ui.label(format!("SH shading: {:.2} ms", stats.timings.sh_ms));
                ui.label(format!("Sort/select: {:.2} ms", stats.timings.sort_ms));
                ui.label(format!("GPU upload: {:.2} ms", stats.timings.upload_ms));
                ui.label(format!(
                    "Draw submit: {:.2} ms",
                    stats.timings.draw_submit_ms
                ));
                ui.label(format!("CPU total: {:.2} ms", stats.timings.cpu_total_ms));
                if stats.timings.cpu_total_ms > 0.0 {
                    ui.label(format!(
                        "Approx FPS: {:.1}",
                        1000.0 / stats.timings.cpu_total_ms.max(0.001)
                    ));
                }

                ui.separator();
                ui.label("Sources");
                ui.monospace(
                    if let Some(path) = &self.sources.rrd_path {
                        format!("recording: {}", path.display())
                    } else {
                        self.sources
                            .ply_path
                            .as_ref()
                            .map(|path| path.display().to_string())
                            .unwrap_or_else(|| "<synthetic>".to_owned())
                    },
                );
                if let Some(path) = &self.sources.colmap_path {
                    ui.monospace(path.display().to_string());
                }
                if let Some(path) = &self.sources.camera_preset_path {
                    ui.monospace(format!("camera preset: {}", path.display()));
                }

                if ui.button("Reload From Disk").clicked() {
                    if let Some(path) = self.sources.rrd_path.clone() {
                        self.load_external_recording(path);
                    } else if let Err(err) = self.reload_from_sources() {
                        self.last_error = Some(err.to_string());
                    }
                }

                ui.separator();
                ui.label("Render mode");
                relog_needed |= ui
                    .radio_value(&mut controls.render_mode, RenderMode::Splat, "Splat")
                    .changed();
                relog_needed |= ui
                    .radio_value(
                        &mut controls.render_mode,
                        RenderMode::DebugEllipsoids,
                        "Debug Ellipsoids",
                    )
                    .changed();
                relog_needed |= ui
                    .radio_value(
                        &mut controls.render_mode,
                        RenderMode::PointsFallback,
                        "Points Fallback",
                    )
                    .changed();

                ui.separator();
                ui.add(
                    egui::Slider::new(&mut controls.max_splats_rendered, 1_000..=1_000_000)
                        .text("Max splats"),
                );
                ui.add(
                    egui::Slider::new(&mut controls.radius_scale, 0.25..=4.0).text("Radius scale"),
                );
                ui.add(
                    egui::Slider::new(&mut controls.opacity_scale, 0.1..=4.0).text("Opacity scale"),
                );
                ui.add(
                    egui::Slider::new(&mut controls.alpha_discard_threshold, 0.0..=0.25)
                        .text("Alpha discard"),
                );
                ui.add(
                    egui::Slider::new(&mut controls.debug_ellipsoid_cap, 32..=20_000)
                        .text("Ellipsoid cap"),
                );

                ui.separator();
                relog_needed |= ui
                    .checkbox(&mut controls.show_debug_ellipsoids, "Show debug ellipsoids")
                    .changed();
                relog_needed |= ui
                    .checkbox(&mut controls.show_colmap_points, "Show COLMAP points")
                    .changed();
                relog_needed |= ui
                    .checkbox(&mut controls.show_cameras, "Show cameras")
                    .changed();
                relog_needed |= ui
                    .checkbox(&mut controls.show_images, "Show source images")
                    .changed();
            });

        {
            let mut shared = SHARED_RENDER_STATE.lock().unwrap();
            shared.controls = controls;
        }

        if relog_needed && let Err(err) = self.relog_scene() {
            self.last_error = Some(err.to_string());
        }
    }
}

impl eframe::App for GsplatApp {
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        eframe::App::clear_color(&self.viewer, visuals)
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::App::save(&mut self.viewer, storage);
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.controls_ui(ctx);
        eframe::App::update(&mut self.viewer, ctx, frame);
        self.update_capture_screenshot(ctx);
        self.update_benchmark(ctx);
    }
}

pub fn make_startup_receiver() -> (LogSender, LogReceiver) {
    re_log_channel::log_channel(re_log_channel::LogSource::Sdk)
}

pub fn launch_app(
    main_thread_token: re_viewer::MainThreadToken,
    args: CliArgs,
) -> anyhow::Result<()> {
    *REQUESTED_RENDERER_PREFERENCE.lock().unwrap() = args.renderer_path.into();

    let startup_options = re_viewer::StartupOptions {
        persist_state: false,
        ..Default::default()
    };
    let app_env = re_viewer::AppEnvironment::Custom(RECORDING_NAME.to_owned());
    let (tx, rx) = make_startup_receiver();
    let recording = GsplatApp::setup_recording(tx)?;
    let force_backend = args.wgpu_backend.clone();
    let native_options = native_options(force_backend.as_deref(), args.benchmark_seconds.is_some());

    eframe::run_native(
        "Rerun Viewer",
        native_options,
        Box::new(move |cc| {
            re_viewer::customize_eframe_and_setup_renderer(cc)?;

            let mut viewer = re_viewer::App::new(
                main_thread_token,
                re_viewer::build_info(),
                app_env,
                startup_options,
                cc,
                None,
                re_viewer::AsyncRuntimeHandle::from_current_tokio_runtime_or_wasmbindgen()
                    .expect("failed to create an async runtime handle"),
            );
            viewer.extend_view_class(
                re_sdk_types::blueprint::views::Spatial3DView::identifier(),
                |registrator| {
                    registrator
                        .register_visualizer::<crate::gaussian_visualizer::GaussianSplatVisualizer>(
                        )?;
                    Ok(())
                },
            )?;

            let app = GsplatApp::new(viewer, recording.clone(), rx, args.clone())?;
            Ok(Box::new(app))
        }),
    )
    .map_err(|err| anyhow::anyhow!(err))
}

fn native_options(force_backend: Option<&str>, benchmark_mode: bool) -> eframe::NativeOptions {
    let mut native_options = re_viewer::native::eframe_options(force_backend);
    native_options.wgpu_options = high_perf_wgpu_options(force_backend, benchmark_mode);
    if benchmark_mode {
        native_options.vsync = false;
    }
    native_options
}

fn high_perf_wgpu_options(
    force_backend: Option<&str>,
    benchmark_mode: bool,
) -> eframe::egui_wgpu::WgpuConfiguration {
    let instance_descriptor = re_renderer::device_caps::instance_descriptor(force_backend);
    let backends = instance_descriptor.backends;

    eframe::egui_wgpu::WgpuConfiguration {
        present_mode: if benchmark_mode {
            wgpu::PresentMode::AutoNoVsync
        } else {
            wgpu::PresentMode::AutoVsync
        },
        desired_maximum_frame_latency: benchmark_mode.then_some(2),
        on_surface_error: std::sync::Arc::new(|err| {
            if err == wgpu::SurfaceError::Outdated && !cfg!(target_os = "windows") {
                eframe::egui_wgpu::SurfaceErrorAction::RecreateSurface
            } else {
                eframe::egui_wgpu::SurfaceErrorAction::SkipFrame
            }
        }),
        wgpu_setup: eframe::egui_wgpu::WgpuSetup::CreateNew(
            eframe::egui_wgpu::WgpuSetupCreateNew {
                instance_descriptor,
                native_adapter_selector: Some(Arc::new(move |adapters, surface| {
                    re_renderer::device_caps::select_adapter(adapters, backends, surface)
                })),
                device_descriptor: Arc::new(|adapter| {
                    let info = adapter.get_info();
                    re_log::info!(
                        "Requesting high-performance device for adapter {} ({:?})",
                        info.name,
                        info.backend
                    );
                    wgpu::DeviceDescriptor {
                        label: Some("gsplat-rerun device"),
                        required_features: adapter
                            .features()
                            .difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
                        required_limits: adapter.limits(),
                        memory_hints: wgpu::MemoryHints::MemoryUsage,
                        trace: wgpu::Trace::Off,
                        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                    }
                }),
                ..Default::default()
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{high_perf_wgpu_options, native_options};
    use crate::app::benchmark::BenchmarkRun;
    use crate::render_state::{RendererDiagnostics, RendererPath};

    #[test]
    fn benchmark_report_computes_observed_and_cpu_submit_fps() {
        let mut benchmark = BenchmarkRun::new(6.0, 1.0, None);
        benchmark.samples = 300;
        benchmark.cpu_total_ms_sum = 600.0;
        benchmark.visible_splats_sum = 90_000;
        benchmark.drawn_splats_sum = 60_000;
        benchmark.tile_intersections_sum = 450_000;
        benchmark.intersection_capacity_sum = 600_000;
        benchmark.saturation_samples = 30;

        let report = benchmark.report(&RendererDiagnostics {
            renderer_path: RendererPath::ComputeProjection,
            capability_tier: "full_webgpu_support".to_owned(),
            backend_type: "WgpuCore".to_owned(),
            storage_buffers_per_shader_stage: 1_048_576,
        });

        assert_eq!(report.renderer_path, "compute");
        assert_eq!(report.samples, 300);
        assert!((report.sample_duration_seconds - 5.0).abs() < 1e-6);
        assert!((report.average_cpu_total_ms - 2.0).abs() < 1e-6);
        assert!((report.average_visible_splats - 300.0).abs() < 1e-6);
        assert!((report.average_drawn_splats - 200.0).abs() < 1e-6);
        assert!((report.average_tile_intersections - 1_500.0).abs() < 1e-6);
        assert!((report.average_intersection_capacity - 2_000.0).abs() < 1e-6);
        assert!((report.saturation_sample_ratio - 0.1).abs() < 1e-6);
        assert!((report.observed_fps - 60.0).abs() < 1e-6);
        assert!((report.cpu_submit_fps_estimate - 500.0).abs() < 1e-6);
    }

    #[test]
    fn benchmark_mode_disables_vsync_and_requests_no_vsync_present_mode() {
        let native_options = native_options(Some("vulkan"), true);
        let wgpu_options = high_perf_wgpu_options(Some("vulkan"), true);

        assert!(!native_options.vsync);
        assert_eq!(
            wgpu_options.present_mode,
            super::wgpu::PresentMode::AutoNoVsync
        );
        assert_eq!(wgpu_options.desired_maximum_frame_latency, Some(2));
    }
}
