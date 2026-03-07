//! Unit tests for SH helpers that do not require the full renderer stack.

use approx::assert_relative_eq;
use glam::Vec3;

use gsplat_rerun::sh::{
    evaluate_sh_rgb, rgb_to_sh_dc, sh_coeffs_for_degree, sh_degree_from_coeffs,
};

#[test]
fn degree_zero_sh_matches_dc_decode_for_any_view_direction() {
    let rgb = [0.82, 0.18, 0.61];
    let dc = rgb_to_sh_dc(rgb);
    let coefficients = vec![dc[0], dc[1], dc[2]];

    for view_direction in [
        Vec3::X,
        Vec3::new(0.3, -0.7, 0.2),
        Vec3::new(-0.4, 0.1, 0.9),
    ] {
        let shaded = evaluate_sh_rgb(&coefficients, 1, view_direction).unwrap();
        assert_relative_eq!(shaded[0], rgb[0], epsilon = 1e-5);
        assert_relative_eq!(shaded[1], rgb[1], epsilon = 1e-5);
        assert_relative_eq!(shaded[2], rgb[2], epsilon = 1e-5);
    }
}

#[test]
fn degree_one_sh_is_view_dependent() {
    let mut coefficients = vec![0.0; sh_coeffs_for_degree(1).unwrap() * 3];
    let neutral = rgb_to_sh_dc([0.5, 0.5, 0.5]);
    coefficients[0..3].copy_from_slice(&neutral);

    // Basis index 3 is the `-x` term in Brush's SH ordering.
    coefficients[9] = 1.0;

    let plus_x = evaluate_sh_rgb(&coefficients, 4, Vec3::X).unwrap();
    let minus_x = evaluate_sh_rgb(&coefficients, 4, -Vec3::X).unwrap();

    assert!(plus_x[0] < 0.1, "expected +X to darken red, got {plus_x:?}");
    assert!(
        minus_x[0] > 0.9,
        "expected -X to brighten red, got {minus_x:?}"
    );
    assert_relative_eq!(plus_x[1], 0.5, epsilon = 1e-6);
    assert_relative_eq!(minus_x[1], 0.5, epsilon = 1e-6);
}

#[test]
fn unsupported_sh_coefficient_count_is_rejected() {
    assert_eq!(sh_degree_from_coeffs(6), None);
    assert!(evaluate_sh_rgb(&[0.0; 18], 6, Vec3::Z).is_none());
}
