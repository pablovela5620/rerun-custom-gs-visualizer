//! Viewer-facing render controls, diagnostics, and shared mutable state.
//!
//! The custom visualizer updates [`SHARED_RENDER_STATE`] each frame so the egui panel can stay
//! decoupled from the render path.

use std::sync::{Arc, LazyLock, Mutex};

pub const DEFAULT_MAX_SPLATS_RENDERED: usize = 200_000;
pub const DEFAULT_DEBUG_ELLIPSOID_CAP: usize = 2_000;
pub const DEFAULT_MIN_RADIUS_PX: f32 = 0.35;
pub const DEFAULT_RADIUS_SCALE: f32 = 1.0;
pub const DEFAULT_OPACITY_SCALE: f32 = 1.0;
pub const DEFAULT_ALPHA_DISCARD: f32 = 0.01;
pub const DEFAULT_SIGMA_COVERAGE: f32 = 3.0;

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
