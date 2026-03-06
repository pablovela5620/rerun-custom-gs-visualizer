use glam::{Affine3A, Mat2, Mat3, Mat4, Quat, Vec2, Vec3};

use crate::model::{CameraApproximation, PreparedSplat, ProjectedGaussian, SH_C0};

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
    min_radius_px: f32,
    sigma_coverage: f32,
) -> Option<ProjectedGaussian> {
    let mean_view = camera.view_from_world.transform_point3(mean_world);
    let camera_depth = -mean_view.z;
    if !camera_depth.is_finite() || camera_depth <= camera.near_plane {
        return None;
    }

    let tan_half_fov_y = (camera.vertical_fov * 0.5).tan().max(1e-6);
    let focal_y = 1.0 / tan_half_fov_y;
    let focal_x = focal_y / camera.aspect_ratio.max(1e-6);

    let center_ndc = Vec2::new(
        focal_x * mean_view.x / camera_depth,
        focal_y * mean_view.y / camera_depth,
    );
    if !center_ndc.is_finite() {
        return None;
    }

    let rotation = Mat3::from_quat(normalize_quat_or_identity(quat_world));
    let scale_diag = Mat3::from_diagonal(scales_world.max(Vec3::splat(1e-6)).powf(2.0));
    let covariance_world = rotation * scale_diag * rotation.transpose();

    let view_linear = mat3_from_affine(camera.view_from_world);
    let covariance_view = view_linear * covariance_world * view_linear.transpose();

    let inv_depth = 1.0 / camera_depth;
    let inv_depth_sq = inv_depth * inv_depth;
    let j00 = focal_x * inv_depth;
    let j02 = focal_x * mean_view.x * inv_depth_sq;
    let j11 = focal_y * inv_depth;
    let j12 = focal_y * mean_view.y * inv_depth_sq;
    // Project the 3D covariance with the local Jacobian around the mean:
    // cov2d = J * cov_view * J^T.
    // Keeping this as direct row-matrix-row products avoids the algebra mistakes that are easy
    // to introduce when hand-expanding the mixed terms.
    let row0 = Vec3::new(j00, 0.0, j02);
    let row1 = Vec3::new(0.0, j11, j12);
    let cov_times_row0 = covariance_view * row0;
    let cov_times_row1 = covariance_view * row1;
    let covariance_ndc = Mat2::from_cols(
        Vec2::new(row0.dot(cov_times_row0), row0.dot(cov_times_row1)),
        Vec2::new(row1.dot(cov_times_row0), row1.dot(cov_times_row1)),
    );
    let covariance_ndc = regularize_covariance(covariance_ndc);

    let radius_ndc = sigma_coverage * max_eigenvalue_2x2(covariance_ndc).sqrt();
    if !radius_ndc.is_finite() {
        return None;
    }

    let px_radius = radius_ndc * 0.5 * camera.viewport_size_px.min_element().max(1.0);
    if px_radius < min_radius_px {
        return None;
    }

    if center_ndc.x + radius_ndc < -1.0
        || center_ndc.x - radius_ndc > 1.0
        || center_ndc.y + radius_ndc < -1.0
        || center_ndc.y - radius_ndc > 1.0
    {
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
    covariance.x_axis.x = covariance.x_axis.x.max(1e-8);
    covariance.y_axis.y = covariance.y_axis.y.max(1e-8);
    covariance.y_axis.x = covariance.y_axis.x.clamp(-1e6, 1e6);
    covariance
}

fn max_eigenvalue_2x2(covariance: Mat2) -> f32 {
    let a = covariance.x_axis.x;
    let b = covariance.y_axis.x;
    let c = covariance.y_axis.y;
    let half_trace = 0.5 * (a + c);
    let delta = (((a - c) * 0.5).powi(2) + b * b).sqrt();
    (half_trace + delta).max(0.0)
}

fn mat3_from_affine(affine: Affine3A) -> Mat3 {
    Mat3::from_cols(
        affine.matrix3.x_axis.into(),
        affine.matrix3.y_axis.into(),
        affine.matrix3.z_axis.into(),
    )
}
