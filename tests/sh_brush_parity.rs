//! SH parity tests against a tiny Brush-derived reference implementation.

#[path = "support/brush_sh.rs"]
mod brush_sh;

use approx::assert_relative_eq;
use glam::Vec3;

use gsplat_rerun::sh::{
    activate_sh_rgb, evaluate_sh_rgb, evaluate_sh_rgb_raw, rgb_to_sh_dc, sh_dc_to_raw_rgb,
    sh_dc_to_rgb,
};

fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], epsilon: f32) {
    assert_relative_eq!(actual[0], expected[0], epsilon = epsilon);
    assert_relative_eq!(actual[1], expected[1], epsilon = epsilon);
    assert_relative_eq!(actual[2], expected[2], epsilon = epsilon);
}

#[test]
fn sh_dc_decode_matches_brush_without_upper_clamp() {
    let dc = [2.5, -4.0, 0.25];
    let expected_raw = [
        dc[0] * 0.282_094_8,
        dc[1] * 0.282_094_8,
        dc[2] * 0.282_094_8,
    ];
    let expected_rgb = brush_sh::activate_sh_rgb(expected_raw);

    assert_rgb_close(sh_dc_to_raw_rgb(dc), expected_raw, 1e-6);
    assert_rgb_close(sh_dc_to_rgb(dc), expected_rgb, 1e-6);
    assert!(sh_dc_to_rgb(dc)[0] > 1.0);
}

#[test]
fn degree_zero_matches_brush_reference_across_views() {
    let rgb = [0.82, 0.18, 0.61];
    let dc = rgb_to_sh_dc(rgb);
    let coefficients = vec![dc[0], dc[1], dc[2]];

    for view_direction in [
        Vec3::X,
        Vec3::new(0.3, -0.7, 0.2),
        Vec3::new(-0.4, 0.1, 0.9),
    ] {
        let actual = evaluate_sh_rgb(&coefficients, 1, view_direction).unwrap();
        let expected = brush_sh::evaluate_sh_rgb(&coefficients, 1, view_direction).unwrap();
        assert_rgb_close(actual, expected, 1e-6);
    }
}

#[test]
fn degree_one_directional_case_matches_brush_reference() {
    let coefficients = vec![
        0.0, 0.0, 0.0, // dc
        0.0, 0.0, 0.0, // b1 c0
        0.0, 0.0, 0.0, // b1 c1
        0.8, -0.25, 0.1, // b1 c2
    ];

    for view_direction in [Vec3::X, -Vec3::X, Vec3::new(0.2, 0.0, -1.0)] {
        let actual = evaluate_sh_rgb(&coefficients, 4, view_direction).unwrap();
        let expected = brush_sh::evaluate_sh_rgb(&coefficients, 4, view_direction).unwrap();
        assert_rgb_close(actual, expected, 1e-6);
    }
}

#[test]
fn degree_two_mixed_sign_case_matches_brush_reference() {
    let mut coefficients = vec![0.0f32; 9 * 3];
    coefficients[0..3].copy_from_slice(&rgb_to_sh_dc([0.55, 0.45, 0.60]));
    coefficients[3..6].copy_from_slice(&[0.2, -0.1, 0.05]);
    coefficients[6..9].copy_from_slice(&[-0.05, 0.15, -0.2]);
    coefficients[9..12].copy_from_slice(&[0.1, 0.0, -0.1]);
    coefficients[12..15].copy_from_slice(&[0.35, -0.2, 0.05]);
    coefficients[15..18].copy_from_slice(&[-0.25, 0.05, 0.15]);
    coefficients[18..21].copy_from_slice(&[0.1, -0.3, 0.2]);
    coefficients[21..24].copy_from_slice(&[-0.05, 0.1, -0.15]);
    coefficients[24..27].copy_from_slice(&[0.22, 0.18, -0.08]);

    for view_direction in [
        Vec3::new(0.3, -0.6, 0.7),
        Vec3::new(-0.8, 0.1, 0.4),
        Vec3::new(0.0, 0.5, -1.0),
    ] {
        let actual = evaluate_sh_rgb(&coefficients, 9, view_direction).unwrap();
        let expected = brush_sh::evaluate_sh_rgb(&coefficients, 9, view_direction).unwrap();
        assert_rgb_close(actual, expected, 1e-5);
    }
}

#[test]
fn degree_four_mixed_sign_case_matches_brush_reference() {
    let mut coefficients = vec![0.0f32; 25 * 3];
    coefficients[0..3].copy_from_slice(&rgb_to_sh_dc([0.48, 0.57, 0.62]));
    for (index, coeff) in coefficients[3..].chunks_exact_mut(3).enumerate() {
        let t = (index + 1) as f32;
        coeff[0] = (t * 0.17).sin() * 0.25;
        coeff[1] = (t * 0.11).cos() * 0.2;
        coeff[2] = ((t * 0.07).sin() * (t * 0.13).cos()) * 0.3;
    }

    for view_direction in [
        Vec3::new(0.2, 0.9, -0.3),
        Vec3::new(-0.7, 0.4, 0.6),
        Vec3::new(0.5, -0.2, 0.8),
    ] {
        let actual = evaluate_sh_rgb(&coefficients, 25, view_direction).unwrap();
        let expected = brush_sh::evaluate_sh_rgb(&coefficients, 25, view_direction).unwrap();
        assert_rgb_close(actual, expected, 1e-5);
    }
}

#[test]
fn activated_sh_output_matches_brush_activation_step() {
    let raw = [0.8, -0.8, 0.1];
    assert_rgb_close(activate_sh_rgb(raw), brush_sh::activate_sh_rgb(raw), 1e-6);
}

#[test]
fn raw_sh_output_matches_brush_before_activation() {
    let coefficients = vec![
        0.2, -0.1, 0.05, 0.0, 0.1, -0.1, -0.05, 0.0, 0.2, 0.3, -0.2, 0.1,
    ];
    let view_direction = Vec3::new(-0.3, 0.4, 0.9);

    let actual = evaluate_sh_rgb_raw(&coefficients, 4, view_direction).unwrap();
    let expected = brush_sh::evaluate_sh_rgb_raw(&coefficients, 4, view_direction).unwrap();
    assert_rgb_close(actual, expected, 1e-6);
}
