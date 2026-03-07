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
