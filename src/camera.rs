//! Camera data shared by the visualizer, CPU reference path, and offscreen tooling.

use glam::{Affine3A, Mat4, Quat, Vec2, Vec3};

#[derive(Clone, Debug)]
pub struct CameraApproximation {
    pub view_from_world: Affine3A,
    pub projection_from_view: Mat4,
    pub world_position: Vec3,
    pub forward: Vec3,
    pub viewport_size_px: Vec2,
    pub aspect_ratio: f32,
    pub near_plane: f32,
    pub vertical_fov: f32,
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
