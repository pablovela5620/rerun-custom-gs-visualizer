//! Canonical Gaussian scene data and stable entity-path constants.
//!
//! Every loader normalizes into [`GaussianSet`]. The visualizer then converts that into the
//! renderer-facing [`RenderGaussianCloud`].

use std::sync::Arc;

use glam::{Quat, Vec3};

pub const WORLD_ROOT: &str = "world";
pub const SPLAT_ENTITY_PATH: &str = "world/splats/main";
pub const DEBUG_ELLIPSOIDS_ENTITY_PATH: &str = "world/debug/ellipsoids";
pub const POINTS_FALLBACK_ENTITY_PATH: &str = "world/debug/points";
pub const COLMAP_POINTS_ENTITY_PATH: &str = "world/colmap/points";
pub const COLMAP_CAMERAS_ROOT: &str = "world/colmap/cameras";

#[derive(Clone, Debug, Default)]
pub struct GaussianMetadata {
    /// Human-readable source label shown in the UI.
    pub source_label: String,
    /// Whether scales were decoded from log-space during load.
    pub decoded_log_scales: bool,
    /// Whether opacity was decoded from logit space during load.
    pub decoded_logit_opacity: bool,
    /// Original PLY property names for debugging loader issues.
    pub property_names: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ShCoefficients {
    /// Number of SH coefficients per color channel.
    pub coeffs_per_channel: usize,
    /// Channel-major coefficient storage: `[c0.r, c0.g, c0.b, c1.r, ...]`.
    pub coefficients: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct RenderShCoefficients {
    /// Number of SH coefficients per color channel.
    pub coeffs_per_channel: usize,
    /// Shared immutable storage reused across frames and renderer caches.
    pub coefficients: Arc<[f32]>,
}

#[derive(Clone, Debug)]
pub struct RenderGaussianCloud {
    /// World-space means for every Gaussian in the cloud.
    pub means_world: Arc<[Vec3]>,
    /// Orientation quaternions for every Gaussian.
    pub quats: Arc<[Quat]>,
    /// Anisotropic scale for every Gaussian.
    pub scales: Arc<[Vec3]>,
    /// Decoded opacity per Gaussian.
    pub opacities: Arc<[f32]>,
    /// Degree-0 color / SH DC term per Gaussian.
    pub colors_dc: Arc<[[f32; 3]]>,
    /// Optional higher-order SH coefficients shared by CPU and GPU paths.
    pub sh_coeffs: Option<RenderShCoefficients>,
    /// World-space scene bounds used for framing/debugging.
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
    /// World-space means for every Gaussian.
    pub means_world: Vec<Vec3>,
    /// Orientation quaternions.
    pub quats: Vec<Quat>,
    /// Anisotropic scale.
    pub scales: Vec<Vec3>,
    /// Decoded opacity.
    pub opacities: Vec<f32>,
    /// Degree-0 color / SH DC term.
    pub colors_dc: Vec<[f32; 3]>,
    /// Optional higher-order SH coefficients.
    pub sh_coeffs: Option<ShCoefficients>,
    /// Loader/debug metadata.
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
        // Every per-splat buffer must stay perfectly aligned because the visualizer and renderer
        // index them in lockstep.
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
        // Bounds are used for framing/debugging only, so keep the calculation cheap.
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);

        for mean in &self.means_world {
            min = min.min(*mean);
            max = max.max(*mean);
        }

        min.is_finite().then_some((min, max))
    }
}
