//! Scene loading, Rerun logging, and synthetic fallback helpers.

use glam::{Quat, Vec3};
use re_sdk_types::archetypes::Pinhole;
use re_sdk_types::components::PinholeProjection;

use super::GsplatApp;
use super::cli::SceneSources;
use crate::gaussian_archetype::GaussianSplats3D;
use crate::io::colmap::{ColmapScene, cameras_by_id, intrinsics_from_camera, load_colmap_text};
use crate::io::ply::load_gaussian_ply;
use crate::render_state::{RenderControls, RenderMode, SHARED_RENDER_STATE};
use crate::scene::{
    COLMAP_CAMERAS_ROOT, COLMAP_POINTS_ENTITY_PATH, DEBUG_ELLIPSOIDS_ENTITY_PATH, GaussianSet,
    POINTS_FALLBACK_ENTITY_PATH, SPLAT_ENTITY_PATH, ShCoefficients, WORLD_ROOT,
};
use crate::sh::rgb_to_sh_dc;

impl GsplatApp {
    pub(super) fn reload_from_sources(&mut self) -> anyhow::Result<()> {
        // Loading always means: parse external data, update the in-memory scene, then relog it.
        let (gaussians, colmap) = load_scene_sources(&self.sources)?;

        self.gaussians = gaussians;
        self.colmap = colmap;
        self.last_error = None;
        self.relog_scene()
    }

    pub(super) fn relog_scene(&mut self) -> anyhow::Result<()> {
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

    pub(super) fn log_gaussian_set(
        &self,
        gaussians: &GaussianSet,
        controls: &RenderControls,
    ) -> anyhow::Result<()> {
        let colors = gaussians.colors_dc.iter().copied().map(rgb_to_rerun_color);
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

    pub(super) fn log_colmap_scene(
        &self,
        scene: &ColmapScene,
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
}

pub(super) fn synthetic_scene() -> GaussianSet {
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

    gaussians.sh_coeffs = Some(ShCoefficients {
        coeffs_per_channel: 1,
        coefficients: gaussians
            .colors_dc
            .iter()
            .flat_map(|rgb| rgb_to_sh_dc(*rgb))
            .collect(),
    });
    gaussians
}

fn load_scene_sources(
    sources: &SceneSources,
) -> anyhow::Result<(Option<GaussianSet>, Option<ColmapScene>)> {
    // The app always has at least one scene: either the requested source or the synthetic fallback.
    let gaussians = if let Some(path) = &sources.ply_path {
        Some(load_gaussian_ply(path).map_err(anyhow::Error::from)?)
    } else if sources.colmap_path.is_none() {
        Some(synthetic_scene())
    } else {
        None
    };

    let colmap = if let Some(path) = &sources.colmap_path {
        Some(load_colmap_text(path, sources.image_root.clone()).map_err(anyhow::Error::from)?)
    } else {
        None
    };

    Ok((gaussians, colmap))
}

fn capped_debug_ellipsoids(
    gaussians: &GaussianSet,
    max_items: usize,
) -> (Vec<Vec3>, Vec<Vec3>, Vec<Quat>) {
    // The debug overlay is intentionally capped so dense scenes stay usable.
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
