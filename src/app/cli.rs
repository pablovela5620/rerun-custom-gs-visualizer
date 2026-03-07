//! Command-line arguments and startup configuration for the native app.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

use crate::render_state::RendererPreference;

pub const APP_ID: &str = "gsplat-rerun";
pub const RECORDING_NAME: &str = "Gaussian Splat Viewer";

#[derive(Clone, Debug, Default)]
pub(super) struct SceneSources {
    /// Main Gaussian scene file.
    pub ply_path: Option<PathBuf>,
    /// Optional external Rerun recording containing `GaussianSplats3D` data.
    pub rrd_path: Option<PathBuf>,
    /// Optional COLMAP sparse reconstruction root.
    pub colmap_path: Option<PathBuf>,
    /// Optional explicit image root for COLMAP source images.
    pub image_root: Option<PathBuf>,
    /// Optional startup camera preset.
    pub camera_preset_path: Option<PathBuf>,
}

#[derive(Clone, Debug, Parser)]
#[command(name = APP_ID, about = "Gaussian splat viewer on top of Rerun")]
pub struct CliArgs {
    #[arg(long)]
    pub ply: Option<PathBuf>,

    #[arg(long)]
    pub rrd: Option<PathBuf>,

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
