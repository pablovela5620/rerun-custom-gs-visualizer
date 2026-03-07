use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

use glam::{Affine3A, Quat, Vec2, Vec3};

pub const APP_ID: &str = "gsplat-rerun";
pub const RECORDING_NAME: &str = "Gaussian Splat Viewer";
pub const WORLD_ROOT: &str = "world";
pub const SPLAT_ENTITY_PATH: &str = "world/splats/main";
pub const DEBUG_ELLIPSOIDS_ENTITY_PATH: &str = "world/debug/ellipsoids";
pub const POINTS_FALLBACK_ENTITY_PATH: &str = "world/debug/points";
pub const COLMAP_POINTS_ENTITY_PATH: &str = "world/colmap/points";
pub const COLMAP_CAMERAS_ROOT: &str = "world/colmap/cameras";

pub const DEFAULT_MAX_SPLATS_RENDERED: usize = 200_000;
pub const DEFAULT_DEBUG_ELLIPSOID_CAP: usize = 2_000;
pub const DEFAULT_MIN_RADIUS_PX: f32 = 0.35;
pub const DEFAULT_RADIUS_SCALE: f32 = 1.0;
pub const DEFAULT_OPACITY_SCALE: f32 = 1.0;
pub const DEFAULT_ALPHA_DISCARD: f32 = 0.01;
pub const DEFAULT_SIGMA_COVERAGE: f32 = 3.0;

pub const SH_C0: f32 = 0.282_094_8;

#[derive(Clone, Debug, Default)]
pub struct GaussianMetadata {
    pub source_label: String,
    pub decoded_log_scales: bool,
    pub decoded_logit_opacity: bool,
    pub property_names: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ShCoefficients {
    pub coeffs_per_channel: usize,
    pub coefficients: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct RenderShCoefficients {
    pub coeffs_per_channel: usize,
    pub coefficients: Arc<[f32]>,
}

#[derive(Clone, Debug)]
pub struct RenderGaussianCloud {
    pub means_world: Arc<[Vec3]>,
    pub quats: Arc<[Quat]>,
    pub scales: Arc<[Vec3]>,
    pub opacities: Arc<[f32]>,
    pub colors_dc: Arc<[[f32; 3]]>,
    pub sh_coeffs: Option<RenderShCoefficients>,
    pub bounds_world: Option<(Vec3, Vec3)>,
}

impl RenderGaussianCloud {
    pub fn len(&self) -> usize {
        self.means_world.len()
    }

    pub fn is_empty(&self) -> bool {
        self.means_world.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct GaussianSet {
    pub means_world: Vec<Vec3>,
    pub quats: Vec<Quat>,
    pub scales: Vec<Vec3>,
    pub opacities: Vec<f32>,
    pub colors_dc: Vec<[f32; 3]>,
    pub sh_coeffs: Option<ShCoefficients>,
    pub metadata: GaussianMetadata,
}

impl GaussianSet {
    pub fn len(&self) -> usize {
        self.means_world.len()
    }

    pub fn is_empty(&self) -> bool {
        self.means_world.is_empty()
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        let len = self.means_world.len();
        if len == 0 {
            anyhow::bail!("the gaussian set is empty");
        }

        for (name, other_len) in [
            ("quaternions", self.quats.len()),
            ("scales", self.scales.len()),
            ("opacities", self.opacities.len()),
            ("colors_dc", self.colors_dc.len()),
        ] {
            if other_len != len {
                anyhow::bail!(
                    "mismatched gaussian buffer lengths: means={}, {}={}",
                    len,
                    name,
                    other_len
                );
            }
        }

        if let Some(sh) = &self.sh_coeffs {
            let expected = len
                .checked_mul(sh.coeffs_per_channel)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| anyhow::anyhow!("SH coefficient count overflow"))?;
            if sh.coefficients.len() != expected {
                anyhow::bail!(
                    "mismatched SH coefficient count: expected {}, got {}",
                    expected,
                    sh.coefficients.len()
                );
            }
        }

        Ok(())
    }

    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);

        for mean in &self.means_world {
            min = min.min(*mean);
            max = max.max(*mean);
        }

        min.is_finite().then_some((min, max))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RenderMode {
    #[default]
    Splat,
    DebugEllipsoids,
    PointsFallback,
}

#[derive(Clone, Debug)]
pub struct RenderControls {
    pub max_splats_rendered: usize,
    pub min_radius_px: f32,
    pub radius_scale: f32,
    pub opacity_scale: f32,
    pub alpha_discard_threshold: f32,
    pub sigma_coverage: f32,
    pub debug_ellipsoid_cap: usize,
    pub render_mode: RenderMode,
    pub show_debug_ellipsoids: bool,
    pub show_colmap_points: bool,
    pub show_cameras: bool,
    pub show_images: bool,
}

impl Default for RenderControls {
    fn default() -> Self {
        Self {
            max_splats_rendered: DEFAULT_MAX_SPLATS_RENDERED,
            min_radius_px: DEFAULT_MIN_RADIUS_PX,
            radius_scale: DEFAULT_RADIUS_SCALE,
            opacity_scale: DEFAULT_OPACITY_SCALE,
            alpha_discard_threshold: DEFAULT_ALPHA_DISCARD,
            sigma_coverage: DEFAULT_SIGMA_COVERAGE,
            debug_ellipsoid_cap: DEFAULT_DEBUG_ELLIPSOID_CAP,
            render_mode: RenderMode::Splat,
            show_debug_ellipsoids: false,
            show_colmap_points: true,
            show_cameras: true,
            show_images: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameTimingStats {
    pub query_ms: f32,
    pub project_ms: f32,
    pub sh_ms: f32,
    pub sort_ms: f32,
    pub upload_ms: f32,
    pub draw_submit_ms: f32,
    pub cpu_total_ms: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RendererPath {
    #[default]
    Unknown,
    CpuProjection,
    ComputeProjection,
}

impl RendererPath {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::CpuProjection => "cpu-fallback",
            Self::ComputeProjection => "compute",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RendererPreference {
    #[default]
    Auto,
    Cpu,
    Compute,
}

impl RendererPreference {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Compute => "compute",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RendererDiagnostics {
    pub renderer_path: RendererPath,
    pub capability_tier: String,
    pub backend_type: String,
    pub storage_buffers_per_shader_stage: u32,
}

#[derive(Clone, Debug, Default)]
pub struct RenderStats {
    pub total_splats: usize,
    pub visible_splats: usize,
    pub drawn_splats: usize,
    pub tile_intersections: usize,
    pub intersection_capacity: usize,
    pub intersection_capacity_saturated: bool,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub timings: FrameTimingStats,
}

#[derive(Clone, Debug, Default)]
pub struct SharedRenderState {
    pub controls: RenderControls,
    pub stats: RenderStats,
    pub scene_generation: u64,
    pub renderer: RendererDiagnostics,
}

pub static SHARED_RENDER_STATE: LazyLock<Arc<Mutex<SharedRenderState>>> =
    LazyLock::new(|| Arc::new(Mutex::new(SharedRenderState::default())));

pub static REQUESTED_RENDERER_PREFERENCE: LazyLock<Mutex<RendererPreference>> =
    LazyLock::new(|| Mutex::new(RendererPreference::Auto));

#[derive(Clone, Debug)]
pub struct CameraApproximation {
    pub view_from_world: Affine3A,
    pub projection_from_view: glam::Mat4,
    pub world_position: Vec3,
    pub forward: Vec3,
    pub viewport_size_px: Vec2,
    pub aspect_ratio: f32,
    pub near_plane: f32,
    pub vertical_fov: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ProjectedGaussian {
    pub center_ndc: Vec2,
    pub ndc_depth: f32,
    pub inv_cov_ndc_xx_xy_yy: [f32; 3],
    pub radius_ndc: f32,
    pub camera_depth: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PreparedSplat {
    pub center_ndc: Vec2,
    pub ndc_depth: f32,
    pub inv_cov_ndc_xx_xy_yy: [f32; 3],
    pub radius_ndc: f32,
    pub color_rgb: [f32; 3],
    pub opacity: f32,
    pub camera_depth: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SortedSplatIndex {
    pub splat_index: u32,
    pub camera_depth: f32,
}

#[derive(Clone, Debug)]
pub struct ColmapCamera {
    pub id: u32,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub params: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ColmapImage {
    pub id: u32,
    pub camera_id: u32,
    pub name: String,
    pub world_from_camera_translation: Vec3,
    pub world_from_camera_rotation: Quat,
}

#[derive(Clone, Debug)]
pub struct ColmapPoint3D {
    pub id: u64,
    pub position: Vec3,
    pub color: [u8; 3],
}

#[derive(Clone, Debug, Default)]
pub struct ColmapScene {
    pub cameras: Vec<ColmapCamera>,
    pub images: Vec<ColmapImage>,
    pub points3d: Vec<ColmapPoint3D>,
    pub image_root: Option<PathBuf>,
}

#[derive(Clone, Debug, Default)]
pub struct SceneSources {
    pub ply_path: Option<PathBuf>,
    pub colmap_path: Option<PathBuf>,
    pub image_root: Option<PathBuf>,
    pub camera_preset_path: Option<PathBuf>,
}
