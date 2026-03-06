use std::fs;
use std::path::Path;

use anyhow::Context as _;
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraPreset {
    pub position: [f32; 3],
    pub look_target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_degrees: f32,
}

impl CameraPreset {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let contents = fs::read_to_string(path)
            .with_context(|| format!("failed to read camera preset {}", path.display()))?;
        let preset: Self = serde_json::from_str(&contents)
            .with_context(|| format!("failed to parse camera preset {}", path.display()))?;
        preset.validate()?;
        Ok(preset)
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.position.iter().all(|value| value.is_finite()),
            "camera preset position must be finite"
        );
        anyhow::ensure!(
            self.look_target.iter().all(|value| value.is_finite()),
            "camera preset look_target must be finite"
        );
        anyhow::ensure!(
            self.up.iter().all(|value| value.is_finite()),
            "camera preset up vector must be finite"
        );
        anyhow::ensure!(
            self.up_vec3().length_squared() > 1e-6,
            "camera preset up vector must be non-zero"
        );
        anyhow::ensure!(
            self.position_vec3()
                .distance_squared(self.look_target_vec3())
                > 1e-6,
            "camera preset position and look_target must be different"
        );
        anyhow::ensure!(
            self.fov_y_degrees.is_finite()
                && self.fov_y_degrees > 1.0
                && self.fov_y_degrees < 179.0,
            "camera preset fov_y_degrees must be between 1 and 179"
        );
        Ok(())
    }

    pub fn position_vec3(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }

    pub fn look_target_vec3(&self) -> Vec3 {
        Vec3::from_array(self.look_target)
    }

    pub fn up_vec3(&self) -> Vec3 {
        Vec3::from_array(self.up)
    }
}
