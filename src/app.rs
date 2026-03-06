use std::path::PathBuf;

use clap::Parser;
use glam::{Quat, Vec3};
use re_log_channel::{LogReceiver, LogSender};
use re_log_types::{BlueprintActivationCommand, LogMsg};
use re_sdk::sink::CallbackSink;
use re_sdk_types::View as _;
use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::blueprint::archetypes::{
    ContainerBlueprint, EyeControls3D, PanelBlueprint, TimePanelBlueprint, ViewBlueprint,
    ViewContents, ViewportBlueprint,
};
use re_sdk_types::blueprint::components::{
    ActiveTab, AutoLayout, AutoViews, ContainerKind, PanelState, RootContainer, ViewClass,
    ViewOrigin,
};
use re_sdk_types::components::PinholeProjection;
use re_sdk_types::components::{Name, Position3D, Vector3D, Visible};
use re_sdk_types::datatypes::{Bool, EntityPath as BlueprintEntityPath, Uuid as BlueprintUuid};
use re_viewer::external::{eframe, egui};

use crate::camera_preset::CameraPreset;
use crate::gaussian_archetype::GaussianSplats3D;
use crate::io::colmap::{cameras_by_id, intrinsics_from_camera, load_colmap_text};
use crate::io::ply::load_gaussian_ply;
use crate::math::rgb_to_sh_dc;
use crate::model::{
    APP_ID, COLMAP_CAMERAS_ROOT, COLMAP_POINTS_ENTITY_PATH, DEBUG_ELLIPSOIDS_ENTITY_PATH,
    GaussianSet, POINTS_FALLBACK_ENTITY_PATH, RECORDING_NAME, RenderControls, RenderMode,
    SHARED_RENDER_STATE, SPLAT_ENTITY_PATH, SceneSources, WORLD_ROOT,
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
}

pub struct GsplatApp {
    viewer: re_viewer::App,
    recording: rerun::RecordingStream,
    sources: SceneSources,
    gaussians: Option<GaussianSet>,
    colmap: Option<crate::model::ColmapScene>,
    status_line: String,
    last_error: Option<String>,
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
        let stats = SHARED_RENDER_STATE.lock().unwrap().stats.clone();
        let mut controls = SHARED_RENDER_STATE.lock().unwrap().controls.clone();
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
                ui.label(format!(
                    "Batch cache hits/misses: {}/{}",
                    stats.cache_hits, stats.cache_misses
                ));

                ui.separator();
                ui.label("Frame timings (CPU submit)");
                ui.label(format!("Query/decode: {:.2} ms", stats.timings.query_ms));
                ui.label(format!("Project/cull: {:.2} ms", stats.timings.project_ms));
                ui.label(format!("SH shading: {:.2} ms", stats.timings.sh_ms));
                ui.label(format!("Sort/select: {:.2} ms", stats.timings.sort_ms));
                ui.label(format!("GPU upload: {:.2} ms", stats.timings.upload_ms));
                ui.label(format!(
                    "Draw submit: {:.2} ms",
                    stats.timings.draw_submit_ms
                ));
                ui.label(format!("CPU total: {:.2} ms", stats.timings.cpu_total_ms));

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
const STARTUP_CONTAINER_ID_STR: &str = "22222222-2222-2222-2222-222222222222";
const STARTUP_CONTAINER_ID_BYTES: [u8; 16] = [0x22; 16];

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
    let startup_options = re_viewer::StartupOptions {
        persist_state: false,
        ..Default::default()
    };
    let app_env = re_viewer::AppEnvironment::Custom(RECORDING_NAME.to_owned());
    let (tx, rx) = make_startup_receiver();
    let recording = GsplatApp::setup_recording(tx)?;

    re_viewer::run_native_app(
        main_thread_token,
        Box::new(move |cc| {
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
        None,
    )
    .map_err(|err| anyhow::anyhow!(err))
}
