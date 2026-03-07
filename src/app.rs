use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use camino::Utf8PathBuf;
use clap::{Parser, ValueEnum};
use glam::{Quat, Vec3};
use re_log_channel::{LogReceiver, LogSender};
use re_log_types::{BlueprintActivationCommand, LogMsg};
use re_renderer::external::wgpu;
use re_sdk::sink::CallbackSink;
use re_sdk_types::View as _;
use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::blueprint::archetypes::{
    Background, ContainerBlueprint, EyeControls3D, LineGrid3D, PanelBlueprint, SpatialInformation,
    TimePanelBlueprint, ViewBlueprint, ViewContents, ViewportBlueprint,
};
use re_sdk_types::blueprint::components::{
    ActiveTab, AutoLayout, AutoViews, BackgroundKind, ContainerKind, PanelState, RootContainer,
    ViewClass, ViewOrigin,
};
use re_sdk_types::components::PinholeProjection;
use re_sdk_types::components::{Color as BlueprintColor, Name, Position3D, Vector3D, Visible};
use re_sdk_types::datatypes::{
    Bool, EntityPath as BlueprintEntityPath, Rgba32, Uuid as BlueprintUuid,
};
use re_viewer::external::{eframe, egui};
use re_viewer::SystemCommandSender as _;
use serde::Serialize;

use crate::camera_preset::CameraPreset;
use crate::gaussian_archetype::GaussianSplats3D;
use crate::io::colmap::{cameras_by_id, intrinsics_from_camera, load_colmap_text};
use crate::io::ply::load_gaussian_ply;
use crate::math::rgb_to_sh_dc;
use crate::model::{
    APP_ID, COLMAP_CAMERAS_ROOT, COLMAP_POINTS_ENTITY_PATH, DEBUG_ELLIPSOIDS_ENTITY_PATH,
    GaussianSet, POINTS_FALLBACK_ENTITY_PATH, RECORDING_NAME, REQUESTED_RENDERER_PREFERENCE,
    RenderControls, RenderMode, RendererPath, RendererPreference, SHARED_RENDER_STATE,
    SPLAT_ENTITY_PATH, SceneSources, WORLD_ROOT,
};

#[derive(Clone, Debug, Parser)]
#[command(name = APP_ID, about = "Gaussian splat viewer on top of Rerun")]
pub struct CliArgs {
    #[arg(long)]
    pub ply: Option<PathBuf>,

    #[arg(long)]
    pub colmap: Option<PathBuf>,

    #[arg(long)]
    pub images: Option<PathBuf>,

    #[arg(long)]
    pub max_splats: Option<usize>,

    #[arg(long)]
    pub camera_preset: Option<PathBuf>,

    #[arg(long)]
    pub wgpu_backend: Option<String>,

    #[arg(long, value_enum, default_value_t = CliRendererPath::Auto)]
    pub renderer_path: CliRendererPath,

    #[arg(long)]
    pub benchmark_seconds: Option<f32>,

    #[arg(long, default_value_t = 1.0)]
    pub benchmark_warmup_seconds: f32,

    #[arg(long)]
    pub benchmark_json: Option<PathBuf>,

    #[arg(long, default_value_t = false)]
    pub hide_controls: bool,

    #[arg(long)]
    pub capture_view_rect_json: Option<PathBuf>,

    #[arg(long)]
    pub capture_view_screenshot: Option<PathBuf>,

    #[arg(long, default_value_t = 2.0)]
    pub capture_delay_seconds: f32,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum CliRendererPath {
    #[default]
    Auto,
    Cpu,
    Compute,
}

impl From<CliRendererPath> for RendererPreference {
    fn from(value: CliRendererPath) -> Self {
        match value {
            CliRendererPath::Auto => Self::Auto,
            CliRendererPath::Cpu => Self::Cpu,
            CliRendererPath::Compute => Self::Compute,
        }
    }
}

pub struct GsplatApp {
    viewer: re_viewer::App,
    recording: rerun::RecordingStream,
    sources: SceneSources,
    gaussians: Option<GaussianSet>,
    colmap: Option<crate::model::ColmapScene>,
    status_line: String,
    last_error: Option<String>,
    benchmark: Option<BenchmarkRun>,
    show_controls: bool,
    capture_view_rect_json: Option<PathBuf>,
    capture_screenshot: Option<CaptureScreenshotRun>,
}

struct BenchmarkRun {
    started_at: Instant,
    warmup_seconds: f32,
    total_seconds: f32,
    output_json: Option<PathBuf>,
    samples: u64,
    cpu_total_ms_sum: f64,
    visible_splats_sum: u64,
    drawn_splats_sum: u64,
    tile_intersections_sum: u64,
    finished: bool,
}

#[derive(Debug, Serialize)]
struct BenchmarkReport {
    renderer_path: String,
    capability_tier: String,
    backend_type: String,
    storage_buffers_per_shader_stage: u32,
    samples: u64,
    sample_duration_seconds: f32,
    average_cpu_total_ms: f32,
    average_visible_splats: f32,
    average_drawn_splats: f32,
    average_tile_intersections: f32,
    observed_fps: f32,
    cpu_submit_fps_estimate: f32,
}

struct CaptureScreenshotRun {
    started_at: Instant,
    delay_seconds: f32,
    output_path: Utf8PathBuf,
    view_id: re_viewer_context::ViewId,
    requested: bool,
    completed: bool,
}

#[derive(Debug, Serialize)]
struct CapturedViewRect {
    view_name: String,
    pixels_per_point: f32,
    rect_points_min: [f32; 2],
    rect_points_max: [f32; 2],
    rect_pixels: PixelRect,
}

#[derive(Debug, Serialize)]
struct PixelRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl BenchmarkRun {
    fn new(total_seconds: f32, warmup_seconds: f32, output_json: Option<PathBuf>) -> Self {
        Self {
            started_at: Instant::now(),
            warmup_seconds: warmup_seconds.clamp(0.0, total_seconds.max(0.0)),
            total_seconds: total_seconds.max(0.1),
            output_json,
            samples: 0,
            cpu_total_ms_sum: 0.0,
            visible_splats_sum: 0,
            drawn_splats_sum: 0,
            tile_intersections_sum: 0,
            finished: false,
        }
    }

    fn report(&self, renderer: &crate::model::RendererDiagnostics) -> BenchmarkReport {
        let sample_duration_seconds = (self.total_seconds - self.warmup_seconds).max(0.001);
        let average_cpu_total_ms = if self.samples == 0 {
            0.0
        } else {
            (self.cpu_total_ms_sum / self.samples as f64) as f32
        };
        let average_visible_splats = if self.samples == 0 {
            0.0
        } else {
            self.visible_splats_sum as f32 / self.samples as f32
        };
        let average_drawn_splats = if self.samples == 0 {
            0.0
        } else {
            self.drawn_splats_sum as f32 / self.samples as f32
        };
        let average_tile_intersections = if self.samples == 0 {
            0.0
        } else {
            self.tile_intersections_sum as f32 / self.samples as f32
        };

        BenchmarkReport {
            renderer_path: renderer.renderer_path.label().to_owned(),
            capability_tier: renderer.capability_tier.clone(),
            backend_type: renderer.backend_type.clone(),
            storage_buffers_per_shader_stage: renderer.storage_buffers_per_shader_stage,
            samples: self.samples,
            sample_duration_seconds,
            average_cpu_total_ms,
            average_visible_splats,
            average_drawn_splats,
            average_tile_intersections,
            observed_fps: self.samples as f32 / sample_duration_seconds,
            cpu_submit_fps_estimate: if average_cpu_total_ms > 0.0 {
                1000.0 / average_cpu_total_ms
            } else {
                0.0
            },
        }
    }
}

impl GsplatApp {
    pub fn new(
        mut viewer: re_viewer::App,
        recording: rerun::RecordingStream,
        receiver: LogReceiver,
        args: CliArgs,
    ) -> anyhow::Result<Self> {
        viewer.add_log_receiver(receiver);
        send_startup_blueprint(
            &recording,
            args.camera_preset
                .as_deref()
                .map(CameraPreset::load)
                .transpose()?
                .as_ref(),
        )?;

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
            capture_view_rect_json: args.capture_view_rect_json,
            capture_screenshot: args.capture_view_screenshot.map(|path| CaptureScreenshotRun {
                started_at: Instant::now(),
                delay_seconds: args.capture_delay_seconds.max(0.0),
                output_path: Utf8PathBuf::from_path_buf(path)
                    .expect("capture_view_screenshot path must be valid UTF-8"),
                view_id: re_viewer_context::ViewId::from_bytes(STARTUP_VIEW_ID_BYTES),
                requested: false,
                completed: false,
            }),
        };

        if let Err(err) = app.reload_from_sources() {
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

    fn update_benchmark(&mut self, ctx: &egui::Context) {
        let Some(benchmark) = self.benchmark.as_mut() else {
            return;
        };

        if benchmark.finished {
            return;
        }

        ctx.request_repaint();

        let elapsed_seconds = benchmark.started_at.elapsed().as_secs_f32();
        let (stats, renderer) = {
            let shared = SHARED_RENDER_STATE.lock().unwrap();
            (shared.stats.clone(), shared.renderer.clone())
        };

        if elapsed_seconds >= benchmark.warmup_seconds && stats.timings.cpu_total_ms > 0.0 {
            benchmark.samples += 1;
            benchmark.cpu_total_ms_sum += f64::from(stats.timings.cpu_total_ms);
            benchmark.visible_splats_sum += stats.visible_splats as u64;
            benchmark.drawn_splats_sum += stats.drawn_splats as u64;
            benchmark.tile_intersections_sum += stats.tile_intersections as u64;
        }

        if elapsed_seconds < benchmark.total_seconds {
            return;
        }

        benchmark.finished = true;
        let report = benchmark.report(&renderer);
        println!(
            "BENCHMARK renderer_path={} observed_fps={:.2} cpu_submit_fps={:.2} avg_cpu_ms={:.2} samples={} storage_buffers_per_shader_stage={}",
            report.renderer_path,
            report.observed_fps,
            report.cpu_submit_fps_estimate,
            report.average_cpu_total_ms,
            report.samples,
            report.storage_buffers_per_shader_stage,
        );
        if let Some(path) = &benchmark.output_json {
            if let Err(err) = write_benchmark_report(path, &report) {
                re_log::error!(
                    "failed to write benchmark report to {}: {err}",
                    path.display()
                );
            } else {
                println!("BENCHMARK_JSON {}", path.display());
            }
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    fn update_capture_screenshot(&mut self, ctx: &egui::Context) {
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

    fn reload_from_sources(&mut self) -> anyhow::Result<()> {
        let gaussians = if let Some(path) = &self.sources.ply_path {
            Some(load_gaussian_ply(path).map_err(anyhow::Error::from)?)
        } else if self.sources.colmap_path.is_none() {
            Some(synthetic_scene())
        } else {
            None
        };

        let colmap = if let Some(path) = &self.sources.colmap_path {
            Some(
                load_colmap_text(path, self.sources.image_root.clone())
                    .map_err(anyhow::Error::from)?,
            )
        } else {
            None
        };

        self.gaussians = gaussians;
        self.colmap = colmap;
        self.last_error = None;
        self.relog_scene()
    }

    fn relog_scene(&mut self) -> anyhow::Result<()> {
        self.recording
            .log_static(WORLD_ROOT, &rerun::Clear::recursive())?;

        let controls = SHARED_RENDER_STATE.lock().unwrap().controls.clone();

        if let Some(gaussians) = &self.gaussians {
            self.log_gaussian_set(gaussians, &controls)?;
        }
        if let Some(colmap) = &self.colmap {
            self.log_colmap_scene(colmap, &controls)?;
        }

        self.recording.flush_blocking()?;

        let total_splats = self.gaussians.as_ref().map_or(0, GaussianSet::len);
        {
            let mut shared = SHARED_RENDER_STATE.lock().unwrap();
            shared.stats.total_splats = total_splats;
            shared.scene_generation = shared.scene_generation.wrapping_add(1);
        }

        self.status_line = match (&self.sources.ply_path, &self.sources.colmap_path) {
            (Some(ply), Some(colmap)) => format!(
                "Loaded {} splats from {} with COLMAP overlay from {}",
                total_splats,
                ply.display(),
                colmap.display()
            ),
            (Some(ply), None) => format!("Loaded {} splats from {}", total_splats, ply.display()),
            (None, Some(colmap)) => format!("Loaded COLMAP overlay from {}", colmap.display()),
            (None, None) => "Loaded synthetic Gaussian scene".to_owned(),
        };

        Ok(())
    }

    fn log_gaussian_set(
        &self,
        gaussians: &GaussianSet,
        controls: &RenderControls,
    ) -> anyhow::Result<()> {
        let colors = gaussians
            .colors_dc
            .iter()
            .map(|rgb| rgb_to_rerun_color(*rgb));

        let mut splats = GaussianSplats3D::new(
            gaussians.means_world.iter().copied(),
            gaussians.quats.iter().copied(),
            gaussians.scales.iter().copied(),
            gaussians.opacities.iter().copied(),
            colors,
        );
        if let Some(sh_coefficients) = gaussian_sh_tensor(gaussians)? {
            splats = splats.with_sh_coefficients(sh_coefficients);
        }

        self.recording.log_static(SPLAT_ENTITY_PATH, &splats)?;

        if controls.show_debug_ellipsoids || controls.render_mode == RenderMode::DebugEllipsoids {
            let (centers, half_sizes, quaternions) =
                capped_debug_ellipsoids(gaussians, controls.debug_ellipsoid_cap);
            let debug_count = centers.len();
            self.recording.log_static(
                DEBUG_ELLIPSOIDS_ENTITY_PATH,
                &rerun::Ellipsoids3D::from_centers_and_half_sizes(centers, half_sizes)
                    .with_quaternions(quaternions)
                    .with_colors(std::iter::repeat_n(
                        rerun::Color::from_rgb(255, 170, 80),
                        debug_count,
                    ))
                    .with_fill_mode(rerun::FillMode::MajorWireframe),
            )?;
        }

        if controls.render_mode == RenderMode::PointsFallback {
            self.recording.log_static(
                POINTS_FALLBACK_ENTITY_PATH,
                &rerun::Points3D::new(gaussians.means_world.iter().copied())
                    .with_colors(gaussians.colors_dc.iter().copied().map(rgb_to_rerun_color))
                    .with_radii(std::iter::repeat_n(0.015f32, gaussians.len())),
            )?;
        }

        Ok(())
    }

    fn log_colmap_scene(
        &self,
        scene: &crate::model::ColmapScene,
        controls: &RenderControls,
    ) -> anyhow::Result<()> {
        if controls.show_colmap_points && !scene.points3d.is_empty() {
            self.recording.log_static(
                COLMAP_POINTS_ENTITY_PATH,
                &rerun::Points3D::new(scene.points3d.iter().map(|point| point.position))
                    .with_colors(scene.points3d.iter().map(|point| {
                        rerun::Color::from_rgb(point.color[0], point.color[1], point.color[2])
                    }))
                    .with_radii(std::iter::repeat_n(0.01f32, scene.points3d.len())),
            )?;
        }

        let cameras = cameras_by_id(scene);
        for image in &scene.images {
            let entity_path = format!("{COLMAP_CAMERAS_ROOT}/{}", image.name.replace('\\', "/"));

            if (controls.show_cameras || controls.show_images)
                && let Some(camera) = cameras.get(&image.camera_id)
            {
                let (focal_length, principal_point) = intrinsics_from_camera(camera)?;
                let pinhole =
                    Pinhole::new(PinholeProjection::from_focal_length_and_principal_point(
                        focal_length,
                        principal_point,
                    ))
                    .with_resolution([camera.width as f32, camera.height as f32]);

                self.recording.log_static(
                    entity_path.as_str(),
                    &rerun::Transform3D::from_translation_rotation(
                        image.world_from_camera_translation,
                        image.world_from_camera_rotation,
                    ),
                )?;
                self.recording.log_static(entity_path.as_str(), &pinhole)?;

                if controls.show_images
                    && let Some(image_root) = &scene.image_root
                {
                    let image_path = image_root.join(&image.name);
                    if image_path.is_file() {
                        self.recording.log_static(
                            entity_path.as_str(),
                            &rerun::EncodedImage::from_file(image_path)?,
                        )?;
                    }
                }
            }
        }

        Ok(())
    }

    fn controls_ui(&mut self, ctx: &egui::Context) {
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
                ui.label(format!("Tile intersections: {}", stats.tile_intersections));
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
                    self.sources
                        .ply_path
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "<synthetic>".to_owned()),
                );
                if let Some(path) = &self.sources.colmap_path {
                    ui.monospace(path.display().to_string());
                }
                if let Some(path) = &self.sources.camera_preset_path {
                    ui.monospace(format!("camera preset: {}", path.display()));
                }

                if ui.button("Reload From Disk").clicked()
                    && let Err(err) = self.reload_from_sources()
                {
                    self.last_error = Some(err.to_string());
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
        self.write_view_rect_capture(ctx);
        self.update_capture_screenshot(ctx);
        self.update_benchmark(ctx);
    }
}

fn capped_debug_ellipsoids(
    gaussians: &GaussianSet,
    max_items: usize,
) -> (Vec<Vec3>, Vec<Vec3>, Vec<Quat>) {
    let count = gaussians.len();
    let step = (count / max_items.max(1)).max(1);

    let mut centers = Vec::new();
    let mut half_sizes = Vec::new();
    let mut quaternions = Vec::new();
    for index in (0..count).step_by(step).take(max_items) {
        centers.push(gaussians.means_world[index]);
        half_sizes.push(gaussians.scales[index]);
        quaternions.push(gaussians.quats[index]);
    }

    (centers, half_sizes, quaternions)
}

const STARTUP_VIEW_ID_STR: &str = "11111111-1111-1111-1111-111111111111";
const STARTUP_VIEW_ID_BYTES: [u8; 16] = [0x11; 16];
const STARTUP_CONTAINER_ID_STR: &str = "22222222-2222-2222-2222-222222222222";
const STARTUP_CONTAINER_ID_BYTES: [u8; 16] = [0x22; 16];

impl GsplatApp {
    fn write_view_rect_capture(&self, ctx: &egui::Context) {
        let Some(path) = &self.capture_view_rect_json else {
            return;
        };
        let Some(capture) = startup_view_rect_capture(ctx) else {
            return;
        };
        if let Err(err) = write_view_rect_capture(path, &capture) {
            re_log::warn_once!("failed to write view rect capture to {}: {err}", path.display());
        }
    }
}

fn startup_view_rect_capture(ctx: &egui::Context) -> Option<CapturedViewRect> {
    let view_id = re_viewer_context::ViewId::from_bytes(STARTUP_VIEW_ID_BYTES);
    let published = ctx.memory_mut(|mem| {
        mem.caches
            .cache::<re_viewer_context::ViewRectPublisher>()
            .get(&view_id)
            .cloned()
    })?;
    let rect = published.rect.shrink(2.5);
    let pixels_per_point = ctx.pixels_per_point();
    let rect_min_px = rect.min * pixels_per_point;
    let rect_max_px = rect.max * pixels_per_point;
    let x = rect_min_px.x.floor().max(0.0) as u32;
    let y = rect_min_px.y.floor().max(0.0) as u32;
    let max_x = rect_max_px.x.ceil().max(x as f32) as u32;
    let max_y = rect_max_px.y.ceil().max(y as f32) as u32;
    Some(CapturedViewRect {
        view_name: published.name,
        pixels_per_point,
        rect_points_min: [rect.min.x, rect.min.y],
        rect_points_max: [rect.max.x, rect.max.y],
        rect_pixels: PixelRect {
            x,
            y,
            width: max_x.saturating_sub(x),
            height: max_y.saturating_sub(y),
        },
    })
}

fn send_startup_blueprint(
    recording: &rerun::RecordingStream,
    preset: Option<&CameraPreset>,
) -> anyhow::Result<()> {
    let (blueprint, storage) = re_sdk::RecordingStreamBuilder::new(APP_ID)
        .blueprint()
        .memory()?;
    blueprint.set_time_sequence("blueprint", 0);

    let view_path = format!("view/{STARTUP_VIEW_ID_STR}");
    blueprint.log(
        format!("{view_path}/ViewContents"),
        &ViewContents::new(["$origin/**"]),
    )?;
    blueprint.log(
        view_path.as_str(),
        &ViewBlueprint::new(ViewClass("3D".into()))
            .with_display_name(Name("Scene".into()))
            .with_space_origin(ViewOrigin(WORLD_ROOT.into()))
            .with_visible(Visible(Bool(true))),
    )?;
    blueprint.log(
        format!("{view_path}/Background"),
        &Background::new(BackgroundKind::SolidColor).with_color(BlueprintColor(Rgba32(0x000000ff))),
    )?;
    blueprint.log(
        format!("{view_path}/LineGrid3D"),
        &LineGrid3D::new().with_visible(false),
    )?;
    blueprint.log(
        format!("{view_path}/SpatialInformation"),
        &SpatialInformation::update_fields()
            .with_show_axes(false)
            .with_show_bounding_box(false),
    )?;

    if let Some(preset) = preset {
        blueprint.log(
            format!("{view_path}/EyeControls3D"),
            &EyeControls3D::new()
                .with_position(Position3D::new(
                    preset.position[0],
                    preset.position[1],
                    preset.position[2],
                ))
                .with_look_target(Position3D::new(
                    preset.look_target[0],
                    preset.look_target[1],
                    preset.look_target[2],
                ))
                .with_eye_up(Vector3D(re_sdk_types::datatypes::Vec3D(preset.up))),
        )?;
    }

    let container_path = format!("container/{STARTUP_CONTAINER_ID_STR}");
    blueprint.log(
        container_path.as_str(),
        &ContainerBlueprint::new(ContainerKind::Tabs)
            .with_contents([view_path.as_str()])
            .with_active_tab(ActiveTab(BlueprintEntityPath::from(view_path.as_str())))
            .with_visible(Visible(Bool(true))),
    )?;
    blueprint.log(
        "viewport",
        &ViewportBlueprint::new()
            .with_root_container(RootContainer(BlueprintUuid {
                bytes: STARTUP_CONTAINER_ID_BYTES,
            }))
            .with_auto_layout(AutoLayout(Bool(false)))
            .with_auto_views(AutoViews(Bool(false))),
    )?;
    blueprint.log(
        "blueprint_panel",
        &PanelBlueprint::new().with_state(PanelState::Hidden),
    )?;
    blueprint.log(
        "selection_panel",
        &PanelBlueprint::new().with_state(PanelState::Hidden),
    )?;
    blueprint.log(
        "time_panel",
        &TimePanelBlueprint::new().with_state(PanelState::Collapsed),
    )?;

    let msgs = storage.take();
    let blueprint_id = blueprint_store_id(&msgs)?;
    recording.send_blueprint(
        msgs,
        BlueprintActivationCommand {
            blueprint_id,
            make_active: true,
            make_default: true,
        },
    );

    Ok(())
}

fn blueprint_store_id(msgs: &[LogMsg]) -> anyhow::Result<re_log_types::StoreId> {
    msgs.first()
        .and_then(|msg| match msg {
            LogMsg::SetStoreInfo(info) => Some(info.info.store_id.clone()),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("blueprint stream did not contain store info"))
}

fn rgb_to_rerun_color(rgb: [f32; 3]) -> rerun::Color {
    rerun::Color::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

fn gaussian_sh_tensor(
    gaussians: &GaussianSet,
) -> anyhow::Result<Option<rerun::datatypes::TensorData>> {
    let Some(sh_coeffs) = &gaussians.sh_coeffs else {
        return Ok(None);
    };

    let expected_len = gaussians
        .len()
        .checked_mul(sh_coeffs.coeffs_per_channel)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("SH coefficient tensor size overflow"))?;
    anyhow::ensure!(
        sh_coeffs.coefficients.len() == expected_len,
        "invalid SH tensor payload: expected {} floats, got {}",
        expected_len,
        sh_coeffs.coefficients.len()
    );

    Ok(Some(
        rerun::datatypes::TensorData::new(
            vec![
                gaussians.len() as u64,
                sh_coeffs.coeffs_per_channel as u64,
                3,
            ],
            rerun::datatypes::TensorBuffer::F32(sh_coeffs.coefficients.clone().into()),
        )
        .with_dim_names(["splat", "coefficient", "channel"]),
    ))
}

fn synthetic_scene() -> GaussianSet {
    let mut gaussians = GaussianSet::default();
    gaussians.metadata.source_label = "synthetic".to_owned();

    let grid = 7;
    for z in 0..grid {
        for y in 0..grid {
            for x in 0..grid {
                let center = Vec3::new(
                    x as f32 - grid as f32 * 0.5,
                    y as f32 - grid as f32 * 0.5,
                    z as f32 - grid as f32 * 0.5,
                ) * 0.18;
                gaussians.means_world.push(center);
                gaussians.quats.push(Quat::IDENTITY);
                gaussians.scales.push(Vec3::splat(0.05));
                gaussians.opacities.push(0.65);
                gaussians.colors_dc.push([
                    x as f32 / (grid - 1) as f32,
                    y as f32 / (grid - 1) as f32,
                    z as f32 / (grid - 1) as f32,
                ]);
            }
        }
    }

    gaussians.sh_coeffs = Some(crate::model::ShCoefficients {
        coeffs_per_channel: 1,
        coefficients: gaussians
            .colors_dc
            .iter()
            .flat_map(|rgb| rgb_to_sh_dc(*rgb))
            .collect(),
    });
    gaussians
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

fn write_benchmark_report(path: &Path, report: &BenchmarkReport) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(report)?;
    std::fs::write(path, json)?;
    Ok(())
}

fn write_view_rect_capture(path: &Path, capture: &CapturedViewRect) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(capture)?;
    std::fs::write(path, json)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BenchmarkRun, high_perf_wgpu_options, native_options};
    use crate::model::{RendererDiagnostics, RendererPath};

    #[test]
    fn benchmark_report_computes_observed_and_cpu_submit_fps() {
        let mut benchmark = BenchmarkRun::new(6.0, 1.0, None);
        benchmark.samples = 300;
        benchmark.cpu_total_ms_sum = 600.0;
        benchmark.visible_splats_sum = 90_000;
        benchmark.drawn_splats_sum = 60_000;
        benchmark.tile_intersections_sum = 120_000;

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
        assert!((report.average_tile_intersections - 400.0).abs() < 1e-6);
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
