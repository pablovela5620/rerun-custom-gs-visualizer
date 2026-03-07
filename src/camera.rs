//! Camera data shared by the visualizer, CPU reference path, and offscreen tooling.

use glam::{Affine3A, Mat4, Quat, Vec2, Vec3};

#[derive(Clone, Debug)]
pub struct CameraApproximation {
    /// View transform that takes world-space positions into camera/view space.
    pub view_from_world: Affine3A,
    /// Projection matrix used by both CPU and GPU projection code.
    pub projection_from_view: Mat4,
    /// Camera origin in world space.
    pub world_position: Vec3,
    /// Approximate forward vector in world space.
    pub forward: Vec3,
    /// Viewport size in pixels.
    pub viewport_size_px: Vec2,
    /// Cached aspect ratio derived from the viewport.
    pub aspect_ratio: f32,
    /// Near plane used by the projection matrix.
    pub near_plane: f32,
    /// Vertical field of view in radians.
    pub vertical_fov: f32,
}

/// Normalizes quaternions loaded from disk while treating zero-like inputs as identity.
pub fn normalize_quat_or_identity(quat: Quat) -> Quat {
    if quat.length_squared() > 1e-12 {
        quat.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Builds the plain camera struct shared by CPU projection, GPU uniforms, and offscreen tools.
pub fn make_camera_approximation(
    world_position: Vec3,
    look_at: Vec3,
    up: Vec3,
    vertical_fov: f32,
    viewport_size_px: Vec2,
    near_plane: f32,
) -> CameraApproximation {
    // The live viewer may not expose the exact internal render camera everywhere we need it, so we
    // keep one simple struct that both the CPU path and compute path can consume.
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
