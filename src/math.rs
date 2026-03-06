use glam::{Affine3A, Mat2, Mat3, Mat4, Quat, Vec2, Vec3};

use crate::model::{
    CameraApproximation, DEFAULT_SIGMA_COVERAGE, PreparedSplat, ProjectedGaussian, SH_C0,
};

const BRUSH_COVARIANCE_BLUR_PX: f32 = 0.3;
const BRUSH_VISIBILITY_ALPHA_THRESHOLD: f32 = 1.0 / 255.0;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn sh_dc_to_rgb(dc: [f32; 3]) -> [f32; 3] {
    [
        (dc[0] * SH_C0 + 0.5).clamp(0.0, 1.0),
        (dc[1] * SH_C0 + 0.5).clamp(0.0, 1.0),
        (dc[2] * SH_C0 + 0.5).clamp(0.0, 1.0),
    ]
}

pub fn rgb_to_sh_dc(rgb: [f32; 3]) -> [f32; 3] {
    [
        (rgb[0] - 0.5) / SH_C0,
        (rgb[1] - 0.5) / SH_C0,
        (rgb[2] - 0.5) / SH_C0,
    ]
}

pub fn sh_degree_from_coeffs(coeffs_per_channel: usize) -> Option<u32> {
    match coeffs_per_channel {
        1 => Some(0),
        4 => Some(1),
        9 => Some(2),
        16 => Some(3),
        25 => Some(4),
        _ => None,
    }
}

pub fn sh_coeffs_for_degree(degree: u32) -> Option<usize> {
    (degree <= 4).then_some(((degree + 1) * (degree + 1)) as usize)
}

// Matches Brush's Sloan/JCGT SH evaluation order from
// `brush-render/src/shaders/project_visible.wgsl`, but runs on CPU so the visualizer can
// produce view-dependent RGB before the existing instanced-quad renderer uploads per-splat data.
pub fn evaluate_sh_rgb(
    coefficients: &[f32],
    coeffs_per_channel: usize,
    view_direction: Vec3,
) -> Option<[f32; 3]> {
    let degree = sh_degree_from_coeffs(coeffs_per_channel)?;
    if coefficients.len() < coeffs_per_channel * 3 {
        return None;
    }

    let viewdir = if view_direction.length_squared() > 1e-12 {
        view_direction.normalize()
    } else {
        Vec3::Z
    };

    let coeff = |basis_index: usize| -> Vec3 {
        let offset = basis_index * 3;
        Vec3::new(
            coefficients[offset],
            coefficients[offset + 1],
            coefficients[offset + 2],
        )
    };

    let mut color = SH_C0 * coeff(0);
    if degree == 0 {
        return Some((color + Vec3::splat(0.5)).max(Vec3::ZERO).to_array());
    }

    let x = viewdir.x;
    let y = viewdir.y;
    let z = viewdir.z;

    let f_tmp_0a = 0.488_602_52_f32;
    color += f_tmp_0a * (-y * coeff(1) + z * coeff(2) - x * coeff(3));

    if degree == 1 {
        return Some((color + Vec3::splat(0.5)).max(Vec3::ZERO).to_array());
    }

    let z2 = z * z;

    let f_tmp_0b = -1.092_548_5_f32 * z;
    let f_tmp_1a = 0.546_274_24_f32;
    let f_c1 = x * x - y * y;
    let f_s1 = 2.0 * x * y;
    let p_sh_6 = 0.946_174_7_f32 * z2 - 0.315_391_57_f32;
    let p_sh_7 = f_tmp_0b * x;
    let p_sh_5 = f_tmp_0b * y;
    let p_sh_8 = f_tmp_1a * f_c1;
    let p_sh_4 = f_tmp_1a * f_s1;

    color += p_sh_4 * coeff(4)
        + p_sh_5 * coeff(5)
        + p_sh_6 * coeff(6)
        + p_sh_7 * coeff(7)
        + p_sh_8 * coeff(8);

    if degree == 2 {
        return Some((color + Vec3::splat(0.5)).max(Vec3::ZERO).to_array());
    }

    let f_tmp_0c = -2.285_229_f32 * z2 + 0.457_045_8_f32;
    let f_tmp_1b = 1.445_305_7_f32 * z;
    let f_tmp_2a = -0.590_043_6_f32;
    let f_c2 = x * f_c1 - y * f_s1;
    let f_s2 = x * f_s1 + y * f_c1;
    let p_sh_12 = z * (1.865_881_7_f32 * z2 - 1.119_529_f32);
    let p_sh_13 = f_tmp_0c * x;
    let p_sh_11 = f_tmp_0c * y;
    let p_sh_14 = f_tmp_1b * f_c1;
    let p_sh_10 = f_tmp_1b * f_s1;
    let p_sh_15 = f_tmp_2a * f_c2;
    let p_sh_9 = f_tmp_2a * f_s2;

    color += p_sh_9 * coeff(9)
        + p_sh_10 * coeff(10)
        + p_sh_11 * coeff(11)
        + p_sh_12 * coeff(12)
        + p_sh_13 * coeff(13)
        + p_sh_14 * coeff(14)
        + p_sh_15 * coeff(15);

    if degree == 3 {
        return Some((color + Vec3::splat(0.5)).max(Vec3::ZERO).to_array());
    }

    let f_tmp_0d = z * (-4.683_326_f32 * z2 + 2.007_139_7_f32);
    let f_tmp_1c = 3.311_611_4_f32 * z2 - 0.473_087_34_f32;
    let f_tmp_2b = -1.770_130_8_f32 * z;
    let f_tmp_3a = 0.625_835_7_f32;
    let f_c3 = x * f_c2 - y * f_s2;
    let f_s3 = x * f_s2 + y * f_c2;
    let p_sh_20 = 1.984_313_5_f32 * z * p_sh_12 - 1.006_230_6_f32 * p_sh_6;
    let p_sh_21 = f_tmp_0d * x;
    let p_sh_19 = f_tmp_0d * y;
    let p_sh_22 = f_tmp_1c * f_c1;
    let p_sh_18 = f_tmp_1c * f_s1;
    let p_sh_23 = f_tmp_2b * f_c2;
    let p_sh_17 = f_tmp_2b * f_s2;
    let p_sh_24 = f_tmp_3a * f_c3;
    let p_sh_16 = f_tmp_3a * f_s3;

    color += p_sh_16 * coeff(16)
        + p_sh_17 * coeff(17)
        + p_sh_18 * coeff(18)
        + p_sh_19 * coeff(19)
        + p_sh_20 * coeff(20)
        + p_sh_21 * coeff(21)
        + p_sh_22 * coeff(22)
        + p_sh_23 * coeff(23)
        + p_sh_24 * coeff(24);

    Some((color + Vec3::splat(0.5)).max(Vec3::ZERO).to_array())
}

pub fn normalize_quat_or_identity(quat: Quat) -> Quat {
    if quat.length_squared() > 1e-12 {
        quat.normalize()
    } else {
        Quat::IDENTITY
    }
}

pub fn make_camera_approximation(
    world_position: Vec3,
    look_at: Vec3,
    up: Vec3,
    vertical_fov: f32,
    viewport_size_px: Vec2,
    near_plane: f32,
) -> CameraApproximation {
    let view_from_world_mat = Mat4::look_at_rh(world_position, look_at, up);
    let aspect_ratio = (viewport_size_px.x / viewport_size_px.y.max(1.0)).max(1e-4);
    let projection_from_view =
        Mat4::perspective_infinite_rh(vertical_fov, aspect_ratio, near_plane);
    let forward = (look_at - world_position).normalize_or_zero();

    CameraApproximation {
        view_from_world: Affine3A::from_mat4(view_from_world_mat),
        projection_from_view,
        world_position,
        forward,
        viewport_size_px,
        aspect_ratio,
        near_plane,
        vertical_fov,
    }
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

    // Brush computes the footprint in pixel space, then we convert to NDC because the existing
    // quad renderer consumes center/radius/conic in NDC.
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
    let mut covariance = covariance;
    let off_diagonal = (0.5 * (covariance.x_axis.y + covariance.y_axis.x)).clamp(-1e6, 1e6);
    covariance.x_axis.x = covariance.x_axis.x.max(1e-8);
    covariance.y_axis.y = covariance.y_axis.y.max(1e-8);
    covariance.x_axis.y = off_diagonal;
    covariance.y_axis.x = off_diagonal;
    covariance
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
    let (row0, row1) = brush_camera_jacobian_rows(
        mean_camera,
        focal_px,
        camera.viewport_size_px.max(Vec2::ONE),
        pixel_center,
    );

    let cov_times_row0 = covariance_view * row0;
    let cov_times_row1 = covariance_view * row1;
    let m00 = row0.dot(cov_times_row0);
    let m01 = row0.dot(cov_times_row1);
    let m11 = row1.dot(cov_times_row1);

    regularize_covariance(Mat2::from_cols(Vec2::new(m00, m01), Vec2::new(m01, m11)))
}

fn brush_camera_jacobian_rows(
    mean_camera: Vec3,
    focal_px: Vec2,
    viewport_size_px: Vec2,
    pixel_center: Vec2,
) -> (Vec3, Vec3) {
    let lims_pos = (1.15 * viewport_size_px - pixel_center) / focal_px.max(Vec2::splat(1e-6));
    let lims_neg = (-0.15 * viewport_size_px - pixel_center) / focal_px.max(Vec2::splat(1e-6));
    let uv = mean_camera.truncate() / mean_camera.z.max(1e-6);
    let uv_clipped = uv.clamp(lims_neg, lims_pos);
    let duv_dxy = focal_px / mean_camera.z.max(1e-6);

    (
        Vec3::new(duv_dxy.x, 0.0, -duv_dxy.x * uv_clipped.x),
        Vec3::new(0.0, duv_dxy.y, -duv_dxy.y * uv_clipped.y),
    )
}

fn compensate_covariance_px(covariance_px: Mat2) -> Mat2 {
    let mut covariance_px = regularize_covariance(covariance_px);
    covariance_px.x_axis.x += BRUSH_COVARIANCE_BLUR_PX;
    covariance_px.y_axis.y += BRUSH_COVARIANCE_BLUR_PX;
    regularize_covariance(covariance_px)
}

fn brush_bbox_extent_px(covariance_px: Mat2, power_threshold: f32) -> Vec2 {
    Vec2::new(
        (2.0 * power_threshold * covariance_px.x_axis.x.max(0.0)).sqrt(),
        (2.0 * power_threshold * covariance_px.y_axis.y.max(0.0)).sqrt(),
    )
}

fn pixel_covariance_to_ndc(covariance_px: Mat2, viewport_size_px: Vec2) -> Mat2 {
    let scale = Vec2::new(
        2.0 / viewport_size_px.x.max(1.0),
        2.0 / viewport_size_px.y.max(1.0),
    );
    let xx = covariance_px.x_axis.x * scale.x * scale.x;
    let xy = covariance_px.y_axis.x * scale.x * scale.y;
    let yy = covariance_px.y_axis.y * scale.y * scale.y;
    Mat2::from_cols(Vec2::new(xx, xy), Vec2::new(xy, yy))
}
