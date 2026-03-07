//! Coverage for the GraphDECO / Brush-style PLY loader.

use std::fs;

use approx::assert_relative_eq;
use glam::{Quat, Vec3};
use gsplat_rerun::io::ply::load_gaussian_ply;
use gsplat_rerun::sh::{evaluate_sh_rgb, rgb_to_sh_dc};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn decodes_graphdeco_style_ascii_ply() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("sample.ply");

    let rgb = [0.8, 0.2, 0.6];
    let dc = rgb_to_sh_dc(rgb);
    let opacity_logit = 0.75f32;

    let ply = format!(
        "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float scale_0
property float scale_1
property float scale_2
property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float f_dc_0
property float f_dc_1
property float f_dc_2
end_header
1.0 -2.0 3.5 0.0 0.6931472 -0.6931472 {opacity_logit} 2.0 0.0 0.0 0.0 {dc0} {dc1} {dc2}
",
        dc0 = dc[0],
        dc1 = dc[1],
        dc2 = dc[2]
    );
    fs::write(&path, ply).expect("write ply");

    let set = load_gaussian_ply(&path).expect("load ply");
    assert_eq!(set.len(), 1);
    assert_eq!(set.metadata.source_label, path.display().to_string());
    assert!(set.metadata.decoded_log_scales);
    assert!(set.metadata.decoded_logit_opacity);
    assert!(
        set.metadata
            .property_names
            .iter()
            .any(|name| name == "f_dc_0")
    );

    assert_relative_eq!(set.means_world[0].x, 1.0, epsilon = 1e-6);
    assert_relative_eq!(set.means_world[0].y, -2.0, epsilon = 1e-6);
    assert_relative_eq!(set.means_world[0].z, 3.5, epsilon = 1e-6);
    assert_relative_eq!(set.scales[0].x, 1.0, epsilon = 1e-6);
    assert_relative_eq!(set.scales[0].y, 2.0, epsilon = 1e-5);
    assert_relative_eq!(set.scales[0].z, 0.5, epsilon = 1e-5);
    assert_relative_eq!(set.opacities[0], sigmoid(opacity_logit), epsilon = 1e-6);
    assert_relative_eq!(set.quats[0].dot(Quat::IDENTITY), 1.0, epsilon = 1e-6);
    assert_relative_eq!(set.colors_dc[0][0], rgb[0], epsilon = 1e-5);
    assert_relative_eq!(set.colors_dc[0][1], rgb[1], epsilon = 1e-5);
    assert_relative_eq!(set.colors_dc[0][2], rgb[2], epsilon = 1e-5);
}

#[test]
fn rejects_malformed_ply_rows() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("bad.ply");

    let ply = "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
end_header
1.0 2.0
";
    fs::write(&path, ply).expect("write ply");

    let err = load_gaussian_ply(&path).expect_err("expected malformed row to fail");
    assert!(err.to_string().contains("expected 3"));
}

#[test]
fn decodes_direct_rgb_ply() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("rgb.ply");

    let ply = "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float scale_0
property float scale_1
property float scale_2
property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property uchar red
property uchar green
property uchar blue
end_header
0 0 0 0 0 0 0 1 0 0 0 255 64 0
";
    fs::write(&path, ply).expect("write ply");

    let set = load_gaussian_ply(&path).expect("load ply");
    assert!(set.sh_coeffs.is_none());
    assert_relative_eq!(set.colors_dc[0][0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(set.colors_dc[0][1], 64.0 / 255.0, epsilon = 1e-6);
    assert_relative_eq!(set.colors_dc[0][2], 0.0, epsilon = 1e-6);
    assert_eq!(set.means_world[0], Vec3::ZERO);
}

#[test]
fn decodes_brush_channel_major_sh_rest_order() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("brush_sh.ply");

    let dc_rgb = [0.5, 0.5, 0.5];
    let dc = rgb_to_sh_dc(dc_rgb);

    let ply = format!(
        "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float scale_0
property float scale_1
property float scale_2
property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float f_rest_0
property float f_rest_1
property float f_rest_2
property float f_rest_3
property float f_rest_4
property float f_rest_5
property float f_rest_6
property float f_rest_7
property float f_rest_8
end_header
0 0 0 0 0 0 0 1 0 0 0 {dc0} {dc1} {dc2} 1.0 2.0 3.0 10.0 20.0 30.0 100.0 200.0 300.0
",
        dc0 = dc[0],
        dc1 = dc[1],
        dc2 = dc[2]
    );
    fs::write(&path, ply).expect("write ply");

    let set = load_gaussian_ply(&path).expect("load ply");
    let sh = set.sh_coeffs.expect("expected sh coefficients");
    assert_eq!(sh.coeffs_per_channel, 4);
    assert_eq!(
        sh.coefficients,
        vec![
            dc[0], dc[1], dc[2], 1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0,
        ]
    );

    let plus_x = evaluate_sh_rgb(&sh.coefficients, sh.coeffs_per_channel, Vec3::X).unwrap();
    let minus_x = evaluate_sh_rgb(&sh.coefficients, sh.coeffs_per_channel, -Vec3::X).unwrap();
    assert!(
        plus_x[2] < minus_x[2],
        "expected blue to respond to the coeff-major layout"
    );
}

#[test]
fn missing_dc_channels_default_to_neutral_sh_zero() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("partial_dc.ply");

    let ply = "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float scale_0
property float scale_1
property float scale_2
property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float f_dc_0
end_header
0 0 0 0 0 0 0 1 0 0 0 1.0
";
    fs::write(&path, ply).expect("write ply");

    let set = load_gaussian_ply(&path).expect("load ply");
    assert!(set.colors_dc[0][0] > 0.75);
    assert_relative_eq!(set.colors_dc[0][1], 0.5, epsilon = 1e-6);
    assert_relative_eq!(set.colors_dc[0][2], 0.5, epsilon = 1e-6);
}

#[test]
fn sh_dc_decode_preserves_values_above_one() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("bright_dc.ply");

    let ply = "\
ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
property float scale_0
property float scale_1
property float scale_2
property float opacity
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property float f_dc_0
property float f_dc_1
property float f_dc_2
end_header
0 0 0 0 0 0 0 1 0 0 0 3.0 0.0 0.0
";
    fs::write(&path, ply).expect("write ply");

    let set = load_gaussian_ply(&path).expect("load ply");
    assert!(set.colors_dc[0][0] > 1.0);
    assert_relative_eq!(set.colors_dc[0][1], 0.5, epsilon = 1e-6);
    assert_relative_eq!(set.colors_dc[0][2], 0.5, epsilon = 1e-6);
}
