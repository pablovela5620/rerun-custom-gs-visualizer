//! Brush-inspired Gaussian projection math used by the CPU reference path and tests.

use glam::{Affine3A, Mat2, Mat3, Quat, Vec2, Vec3};

use crate::camera::{CameraApproximation, normalize_quat_or_identity};
use crate::render_state::DEFAULT_SIGMA_COVERAGE;

const BRUSH_COVARIANCE_BLUR_PX: f32 = 0.3;
const BRUSH_VISIBILITY_ALPHA_THRESHOLD: f32 = 1.0 / 255.0;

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

pub fn project_gaussian_to_ndc(
    camera: &CameraApproximation,
    mean_world: Vec3,
    quat_world: Quat,
    scales_world: Vec3,
    opacity: f32,
    min_radius_px: f32,
    sigma_coverage: f32,
) -> Option<ProjectedGaussian> {
    let mean_view = camera.view_from_world.transform_point3(mean_world);
    let camera_depth = -mean_view.z;
    if !camera_depth.is_finite() || camera_depth <= camera.near_plane {
        return None;
    }

    let opacity = opacity.clamp(0.0, 1.0);
    if opacity < BRUSH_VISIBILITY_ALPHA_THRESHOLD {
        return None;
    }

    let viewport_size_px = camera.viewport_size_px.max(Vec2::ONE);
    let pixel_center = viewport_size_px * 0.5;
    let focal_ndc = Vec2::new(
        camera.projection_from_view.x_axis.x,
        camera.projection_from_view.y_axis.y,
    );
    let focal_px = focal_ndc * pixel_center;
    let mean_camera = Vec3::new(mean_view.x, mean_view.y, camera_depth);
    let mean_px = focal_px * mean_camera.truncate() / camera_depth + pixel_center;
    if !mean_px.is_finite() {
        return None;
    }

    let rotation = Mat3::from_quat(normalize_quat_or_identity(quat_world));
    let scale_diag = Mat3::from_diagonal(scales_world.max(Vec3::splat(1e-6)).powf(2.0));
    let covariance_world = rotation * scale_diag * rotation.transpose();
    let covariance_px = brush_covariance_in_pixels(
        camera,
        covariance_world,
        mean_camera,
        focal_px,
        pixel_center,
    );
    let covariance_px = compensate_covariance_px(covariance_px);

    let power_threshold = (opacity * 255.0).ln();
    if !power_threshold.is_finite() || power_threshold <= 0.0 {
        return None;
    }

    let coverage_scale = (sigma_coverage / DEFAULT_SIGMA_COVERAGE).max(1e-4);
    let extent_px = brush_bbox_extent_px(covariance_px, power_threshold) * coverage_scale;
    if !extent_px.is_finite() {
        return None;
    }

    let px_radius = extent_px.max_element();
    if px_radius < min_radius_px {
        return None;
    }

    if mean_px.x + extent_px.x <= 0.0
        || mean_px.x - extent_px.x >= viewport_size_px.x
        || mean_px.y + extent_px.y <= 0.0
        || mean_px.y - extent_px.y >= viewport_size_px.y
    {
        return None;
    }

    let ndc_per_pixel = Vec2::new(2.0 / viewport_size_px.x, 2.0 / viewport_size_px.y);
    let center_ndc = (mean_px - pixel_center) * ndc_per_pixel;
    if !center_ndc.is_finite() {
        return None;
    }

    let covariance_ndc = pixel_covariance_to_ndc(covariance_px, viewport_size_px);
    let covariance_ndc = regularize_covariance(covariance_ndc);
    let extent_ndc = extent_px * ndc_per_pixel;
    let radius_ndc = extent_ndc.max_element();
    if !radius_ndc.is_finite() || radius_ndc <= 0.0 {
        return None;
    }

    let clip = camera.projection_from_view * mean_view.extend(1.0);
    let ndc_depth = clip.z / clip.w;
    if !ndc_depth.is_finite() {
        return None;
    }

    let inv_cov = covariance_ndc.inverse();
    Some(ProjectedGaussian {
        center_ndc,
        ndc_depth,
        inv_cov_ndc_xx_xy_yy: [inv_cov.x_axis.x, inv_cov.y_axis.x, inv_cov.y_axis.y],
        radius_ndc,
        camera_depth,
    })
}

pub fn build_prepared_splat(
    projected: ProjectedGaussian,
    color_rgb: [f32; 3],
    opacity: f32,
) -> PreparedSplat {
    PreparedSplat {
        center_ndc: projected.center_ndc,
        ndc_depth: projected.ndc_depth,
        inv_cov_ndc_xx_xy_yy: projected.inv_cov_ndc_xx_xy_yy,
        radius_ndc: projected.radius_ndc,
        color_rgb,
        opacity,
        camera_depth: projected.camera_depth,
    }
}

fn regularize_covariance(covariance: Mat2) -> Mat2 {
    let off_diagonal = 0.5 * (covariance.x_axis.y + covariance.y_axis.x);
    Mat2::from_cols(
        Vec2::new(covariance.x_axis.x.max(1e-8), off_diagonal),
        Vec2::new(off_diagonal, covariance.y_axis.y.max(1e-8)),
    )
}

fn mat3_from_affine(affine: Affine3A) -> Mat3 {
    Mat3::from_cols(
        affine.matrix3.x_axis.into(),
        affine.matrix3.y_axis.into(),
        affine.matrix3.z_axis.into(),
    )
}

fn brush_covariance_in_pixels(
    camera: &CameraApproximation,
    covariance_world: Mat3,
    mean_camera: Vec3,
    focal_px: Vec2,
    pixel_center: Vec2,
) -> Mat2 {
    let view_linear = mat3_from_affine(camera.view_from_world);
    let covariance_view = view_linear * covariance_world * view_linear.transpose();
    let jacobian_rows = brush_camera_jacobian_rows(
        mean_camera,
        focal_px,
        camera.viewport_size_px.max(Vec2::ONE),
        pixel_center,
    );
    let row0 = jacobian_rows[0];
    let row1 = jacobian_rows[1];
    let cov_times_row0 = covariance_view * row0;
    let cov_times_row1 = covariance_view * row1;
    regularize_covariance(Mat2::from_cols(
        Vec2::new(row0.dot(cov_times_row0), row0.dot(cov_times_row1)),
        Vec2::new(row1.dot(cov_times_row0), row1.dot(cov_times_row1)),
    ))
}

fn brush_camera_jacobian_rows(
    mean_camera: Vec3,
    focal_px: Vec2,
    viewport_size_px: Vec2,
    pixel_center: Vec2,
) -> [Vec3; 2] {
    let lims_pos = (1.15 * viewport_size_px - pixel_center) / focal_px.max(Vec2::splat(1e-6));
    let lims_neg = (-0.15 * viewport_size_px - pixel_center) / focal_px.max(Vec2::splat(1e-6));
    let uv = mean_camera.truncate() / mean_camera.z.max(1e-6);
    let uv_clipped = uv.clamp(lims_neg, lims_pos);
    let duv_dxy = focal_px / mean_camera.z.max(1e-6);
    [
        Vec3::new(duv_dxy.x, 0.0, -duv_dxy.x * uv_clipped.x),
        Vec3::new(0.0, duv_dxy.y, -duv_dxy.y * uv_clipped.y),
    ]
}

fn compensate_covariance_px(covariance_px: Mat2) -> Mat2 {
    let mut compensated = regularize_covariance(covariance_px);
    compensated.x_axis.x += BRUSH_COVARIANCE_BLUR_PX;
    compensated.y_axis.y += BRUSH_COVARIANCE_BLUR_PX;
    regularize_covariance(compensated)
}

fn brush_bbox_extent_px(covariance_px: Mat2, power_threshold: f32) -> Vec2 {
    Vec2::new(
        (2.0 * power_threshold * covariance_px.x_axis.x)
            .max(0.0)
            .sqrt(),
        (2.0 * power_threshold * covariance_px.y_axis.y)
            .max(0.0)
            .sqrt(),
    )
}

fn pixel_covariance_to_ndc(covariance_px: Mat2, viewport_size_px: Vec2) -> Mat2 {
    let scale = Vec2::new(
        2.0 / viewport_size_px.x.max(1.0),
        2.0 / viewport_size_px.y.max(1.0),
    );
    let xx = covariance_px.x_axis.x * scale.x * scale.x;
    let xy = covariance_px.x_axis.y * scale.x * scale.y;
    let yy = covariance_px.y_axis.y * scale.y * scale.y;
    Mat2::from_cols(Vec2::new(xx, xy), Vec2::new(xy, yy))
}
