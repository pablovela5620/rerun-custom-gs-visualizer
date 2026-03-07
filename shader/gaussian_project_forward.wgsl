struct ProjectUniformBuffer {
    view_from_world: mat4x4f,
    projection_from_view: mat4x4f,
    camera_world_position: vec4f,
    viewport_and_near: vec4f,
    sigma_and_counts: vec4u,
    pad: vec4u,
};

@group(0) @binding(0) var<storage, read> means_world: array<vec4f>;
@group(0) @binding(1) var<storage, read> quats_xyzw: array<vec4f>;
@group(0) @binding(2) var<storage, read> scales_opacity: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> sorted_indices_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> depth_keys_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> num_visible_out: atomic<u32>;
@group(0) @binding(6) var<uniform> project_uniforms: ProjectUniformBuffer;

const PROJECT_WORKGROUP_SIZE: u32 = 128u;
const BRUSH_VISIBILITY_ALPHA_THRESHOLD: f32 = 1.0f / 255.0f;
const CANDIDATE_CLIP_MARGIN: f32 = 2.0f;

fn linear_workgroup_id(workgroup_id: vec3u, num_workgroups: vec3u) -> u32 {
    return workgroup_id.x + num_workgroups.x * workgroup_id.y;
}

fn quat_to_mat_xyzw(quat: vec4f) -> mat3x3f {
    let q = normalize(quat);
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    return mat3x3f(
        vec3f(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3f(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3f(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

fn is_reasonable_vec2(value: vec2f) -> bool {
    return all(abs(value) < vec2f(1e20, 1e20));
}

fn is_reasonable_vec4(value: vec4f) -> bool {
    return all(abs(value) < vec4f(1e20, 1e20, 1e20, 1e20));
}

fn encode_descending_depth_key(camera_depth: f32) -> u32 {
    return 0xffffffffu - bitcast<u32>(camera_depth);
}

@compute
@workgroup_size(PROJECT_WORKGROUP_SIZE, 1, 1)
fn project_forward_main(
    @builtin(workgroup_id) workgroup_id: vec3u,
    @builtin(num_workgroups) num_workgroups: vec3u,
    @builtin(local_invocation_index) local_index: u32,
) {
    let global_index =
        linear_workgroup_id(workgroup_id, num_workgroups) * PROJECT_WORKGROUP_SIZE + local_index;
    let total_splats = project_uniforms.pad.w;
    if global_index >= total_splats {
        return;
    }

    let scale_opacity = scales_opacity[global_index];
    let base_opacity = scale_opacity.w;
    let opacity_scale = max(bitcast<f32>(project_uniforms.pad.y), 0.0);
    let effective_opacity = base_opacity * opacity_scale;
    if effective_opacity < BRUSH_VISIBILITY_ALPHA_THRESHOLD {
        return;
    }

    let mean_world = means_world[global_index].xyz;
    let mean_view = (project_uniforms.view_from_world * vec4f(mean_world, 1.0)).xyz;
    let camera_depth = -mean_view.z;
    if !(camera_depth > project_uniforms.viewport_and_near.z) {
        return;
    }

    let clip = project_uniforms.projection_from_view * vec4f(mean_view, 1.0);
    if !is_reasonable_vec4(clip) || abs(clip.w) <= 1e-6 {
        return;
    }
    let center_ndc = clip.xy / clip.w;
    if !is_reasonable_vec2(center_ndc) {
        return;
    }
    if abs(center_ndc.x) > CANDIDATE_CLIP_MARGIN || abs(center_ndc.y) > CANDIDATE_CLIP_MARGIN {
        return;
    }

    let write_index = atomicAdd(&num_visible_out, 1u);
    sorted_indices_out[write_index] = global_index;
    depth_keys_out[write_index] = encode_descending_depth_key(camera_depth);
}
