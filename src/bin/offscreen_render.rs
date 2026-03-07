//! Offscreen reference renderer used by parity tooling.
//!
//! This intentionally uses the repo's CPU reference math path instead of the live viewer
//! swapchain path. That keeps it deterministic and easy to compare against Brush.

use std::path::PathBuf;

use clap::Parser;
use glam::Vec2;
use gsplat_rerun::camera::make_camera_approximation;
use gsplat_rerun::camera_preset::CameraPreset;
use gsplat_rerun::io::ply::load_gaussian_ply;
use gsplat_rerun::projection::{PreparedSplat, build_prepared_splat, project_gaussian_to_ndc};
use gsplat_rerun::render_state::{
    DEFAULT_ALPHA_DISCARD, DEFAULT_MIN_RADIUS_PX, DEFAULT_SIGMA_COVERAGE,
};
use gsplat_rerun::sh::evaluate_sh_rgb;
use image::{Rgb, RgbImage};

#[derive(Parser, Debug)]
#[command(about = "Render a Gaussian PLY offscreen using the current gsplat-rerun math path")]
struct Args {
    #[arg(long)]
    ply: PathBuf,

    #[arg(long)]
    camera_preset: PathBuf,

    #[arg(long)]
    output: PathBuf,

    #[arg(long, default_value_t = 960)]
    width: u32,

    #[arg(long, default_value_t = 540)]
    height: u32,

    #[arg(long, default_value_t = DEFAULT_MIN_RADIUS_PX)]
    min_radius_px: f32,

    #[arg(long, default_value_t = DEFAULT_SIGMA_COVERAGE)]
    sigma_coverage: f32,

    #[arg(long, default_value_t = DEFAULT_ALPHA_DISCARD)]
    alpha_discard_threshold: f32,
}

fn main() -> anyhow::Result<()> {
    // Load one PLY, build one camera, and raster into a PNG for the comparison scripts.
    let args = Args::parse();
    let preset = CameraPreset::load(&args.camera_preset)?;
    let gaussians = load_gaussian_ply(&args.ply)?;
    gaussians.validate()?;

    let camera = make_camera_approximation(
        preset.position_vec3(),
        preset.look_target_vec3(),
        preset.up_vec3(),
        preset.fov_y_degrees.to_radians(),
        Vec2::new(args.width as f32, args.height as f32),
        0.01,
    );

    let mut prepared = Vec::with_capacity(gaussians.len());
    for index in 0..gaussians.len() {
        let base_opacity = gaussians.opacities[index].clamp(0.0, 1.0);
        if base_opacity <= 0.0 {
            continue;
        }

        let Some(projected) = project_gaussian_to_ndc(
            &camera,
            gaussians.means_world[index],
            gaussians.quats[index],
            gaussians.scales[index],
            base_opacity,
            args.min_radius_px,
            args.sigma_coverage,
        ) else {
            continue;
        };

        let color_rgb = gaussians
            .sh_coeffs
            .as_ref()
            .and_then(|sh| {
                let coeff_stride = sh.coeffs_per_channel * 3;
                let base = index.checked_mul(coeff_stride)?;
                let end = base.checked_add(coeff_stride)?;
                evaluate_sh_rgb(
                    sh.coefficients.get(base..end)?,
                    sh.coeffs_per_channel,
                    gaussians.means_world[index] - camera.world_position,
                )
            })
            .unwrap_or(gaussians.colors_dc[index]);

        prepared.push(build_prepared_splat(projected, color_rgb, base_opacity));
    }

    // Match the live renderer's back-to-front alpha compositing order.
    prepared.sort_by(|left, right| {
        right
            .camera_depth
            .partial_cmp(&left.camera_depth)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let image = rasterize_prepared_splats(
        args.width,
        args.height,
        &prepared,
        args.alpha_discard_threshold,
    );
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image.save(&args.output)?;

    println!(
        "Rendered {} splats to {} ({}x{})",
        prepared.len(),
        args.output.display(),
        args.width,
        args.height
    );
    Ok(())
}

fn rasterize_prepared_splats(
    width: u32,
    height: u32,
    prepared: &[PreparedSplat],
    alpha_discard_threshold: f32,
) -> RgbImage {
    // This is a compact CPU implementation of the same projected-splat idea used by the live
    // renderer. It is an oracle for parity, not a performance path.
    let width_usize = width as usize;
    let height_usize = height as usize;
    let mut accum = vec![[0.0_f32; 4]; width_usize * height_usize];
    let width_f = width as f32;
    let height_f = height as f32;

    for splat in prepared {
        let center_x = (splat.center_ndc.x * 0.5 + 0.5) * width_f;
        let center_y = (0.5 - splat.center_ndc.y * 0.5) * height_f;
        let radius_x = splat.radius_ndc.abs() * width_f * 0.5;
        let radius_y = splat.radius_ndc.abs() * height_f * 0.5;

        let min_x = ((center_x - radius_x).floor().max(0.0)) as u32;
        let max_x = ((center_x + radius_x).ceil().min(width_f - 1.0)) as u32;
        let min_y = ((center_y - radius_y).floor().max(0.0)) as u32;
        let max_y = ((center_y + radius_y).ceil().min(height_f - 1.0)) as u32;

        if min_x > max_x || min_y > max_y {
            continue;
        }

        let inv_xx = splat.inv_cov_ndc_xx_xy_yy[0];
        let inv_xy = splat.inv_cov_ndc_xx_xy_yy[1];
        let inv_yy = splat.inv_cov_ndc_xx_xy_yy[2];

        for y in min_y..=max_y {
            let sample_y = 1.0 - (((y as f32) + 0.5) / height_f) * 2.0;
            for x in min_x..=max_x {
                let sample_x = (((x as f32) + 0.5) / width_f) * 2.0 - 1.0;
                let delta_x = sample_x - splat.center_ndc.x;
                let delta_y = sample_y - splat.center_ndc.y;
                let mahalanobis = delta_x * (inv_xx * delta_x + inv_xy * delta_y)
                    + delta_y * (inv_xy * delta_x + inv_yy * delta_y);
                if mahalanobis > 9.0 || !mahalanobis.is_finite() {
                    continue;
                }

                let alpha = (-0.5 * mahalanobis).exp() * splat.opacity;
                if alpha < alpha_discard_threshold {
                    continue;
                }

                let idx = (y as usize) * width_usize + (x as usize);
                let dst = &mut accum[idx];
                let one_minus_alpha = 1.0 - alpha;
                dst[0] = splat.color_rgb[0] * alpha + dst[0] * one_minus_alpha;
                dst[1] = splat.color_rgb[1] * alpha + dst[1] * one_minus_alpha;
                dst[2] = splat.color_rgb[2] * alpha + dst[2] * one_minus_alpha;
                dst[3] = alpha + dst[3] * one_minus_alpha;
            }
        }
    }

    let mut image = RgbImage::new(width, height);
    for (pixel, [r, g, b, _a]) in image.pixels_mut().zip(accum.into_iter()) {
        *pixel = Rgb([
            (r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (b.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]);
    }

    image
}
