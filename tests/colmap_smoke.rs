//! Smoke test for the text COLMAP loader.

use std::fs;

use approx::assert_relative_eq;
use glam::Vec3;
use gsplat_rerun::io::colmap::{intrinsics_from_camera, load_colmap_text};

#[test]
fn parses_minimal_colmap_text_scene() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    fs::create_dir(root.join("images")).expect("images dir");
    let image_root = root.join("images");

    fs::write(
        root.join("cameras.txt"),
        "\
# Camera list
1 PINHOLE 640 480 500 510 320 240
",
    )
    .expect("write cameras");

    fs::write(
        root.join("images.txt"),
        "\
# Image list
1 1 0 0 0 0 0 -1 1 frame.png
0 0 -1
",
    )
    .expect("write images");

    fs::write(
        root.join("points3D.txt"),
        "\
# Point list
7 1.0 2.0 3.0 255 128 0 0.1 1 2
",
    )
    .expect("write points");

    let scene = load_colmap_text(root, None).expect("parse colmap text");
    assert_eq!(scene.cameras.len(), 1);
    assert_eq!(scene.images.len(), 1);
    assert_eq!(scene.points3d.len(), 1);
    assert_eq!(scene.image_root.as_deref(), Some(image_root.as_path()));

    let image = &scene.images[0];
    assert_eq!(image.name, "frame.png");
    assert_eq!(image.camera_id, 1);
    assert_relative_eq!(image.world_from_camera_translation.z, 1.0, epsilon = 1e-6);
    assert_eq!(image.world_from_camera_rotation, glam::Quat::IDENTITY);

    let point = &scene.points3d[0];
    assert_eq!(point.id, 7);
    assert_eq!(point.position, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(point.color, [255, 128, 0]);

    let (focal, principal) = intrinsics_from_camera(&scene.cameras[0]).expect("intrinsics");
    assert_relative_eq!(focal.x, 500.0, epsilon = 1e-6);
    assert_relative_eq!(focal.y, 510.0, epsilon = 1e-6);
    assert_relative_eq!(principal.x, 320.0, epsilon = 1e-6);
    assert_relative_eq!(principal.y, 240.0, epsilon = 1e-6);
}
