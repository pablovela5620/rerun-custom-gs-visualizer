use approx::assert_relative_eq;
use glam::{Quat, Vec2, Vec3};
use gsplat_rerun::math::{make_camera_approximation, project_gaussian_to_ndc};

#[test]
fn projected_covariance_is_regularized_and_finite() {
    let camera = make_camera_approximation(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
        55.0_f32.to_radians(),
        Vec2::new(800.0, 600.0),
        0.01,
    );

    let projected = project_gaussian_to_ndc(
        &camera,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::new(0.0, 0.02, 0.01),
        0.0,
        3.0,
    )
    .expect("visible gaussian");

    assert!(projected.radius_ndc.is_finite());
    assert!(projected.radius_ndc > 0.0);
    for value in projected.inv_cov_ndc_xx_xy_yy {
        assert!(value.is_finite());
    }
    assert!(projected.camera_depth > 0.0);
    assert_relative_eq!(projected.center_ndc.x, 0.0, epsilon = 1e-5);
    assert_relative_eq!(projected.center_ndc.y, 0.0, epsilon = 1e-5);
}

#[test]
fn culls_gaussian_behind_the_camera() {
    let camera = make_camera_approximation(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
        55.0_f32.to_radians(),
        Vec2::new(800.0, 600.0),
        0.01,
    );

    let projected = project_gaussian_to_ndc(
        &camera,
        Vec3::new(0.0, 0.0, 4.0),
        Quat::IDENTITY,
        Vec3::splat(0.1),
        0.0,
        3.0,
    );

    assert!(projected.is_none());
}

#[test]
fn drops_tiny_projected_splats_below_radius_threshold() {
    let camera = make_camera_approximation(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
        55.0_f32.to_radians(),
        Vec2::new(800.0, 600.0),
        0.01,
    );

    let projected = project_gaussian_to_ndc(
        &camera,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::splat(1e-4),
        3.0,
        3.0,
    );

    assert!(projected.is_none());
}
