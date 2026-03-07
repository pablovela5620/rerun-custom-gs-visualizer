//! Rerun-facing visualizer glue.
//!
//! This module stays conceptually close to the official custom visualizer example: query the
//! `GaussianSplats3D` archetype, build a renderer-facing cloud, compute the current candidate
//! set, and submit batches to [`GaussianDrawData`].

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec2, Vec3};
use rayon::prelude::*;
use re_sdk_types::blueprint::archetypes::EyeControls3D;
use re_sdk_types::components::{Position3D, Vector3D};
use re_view::{DataResultQuery as _, VisualizerInstructionQueryResults};
use re_view_spatial::{SpatialViewState, TransformTreeContext};
use re_viewer_context::{
    AppOptions, IdentifiedViewSystem, ViewContext, ViewContextCollection, ViewQuery,
    ViewSystemExecutionError, ViewSystemIdentifier, VisualizerExecutionOutput, VisualizerQueryInfo,
    VisualizerSystem,
};
use re_viewport_blueprint::ViewProperty;
use rerun::Archetype as _;

use crate::camera::{CameraApproximation, make_camera_approximation, normalize_quat_or_identity};
use crate::gaussian_archetype::GaussianSplats3D;
use crate::gaussian_renderer::GaussianDrawData;
use crate::projection::SortedSplatIndex;
use crate::render_state::{FrameTimingStats, RenderControls, RenderMode, SHARED_RENDER_STATE};
use crate::scene::{RenderGaussianCloud, RenderShCoefficients};
use crate::sh::sh_degree_from_coeffs;

const PARALLEL_SPLAT_THRESHOLD: usize = 16_384;

#[derive(Default)]
pub struct GaussianSplatVisualizer {
    batch_cache: HashMap<String, CachedBatch>,
}

#[derive(Default)]
struct CachedBatch {
    data_signature: Option<CloudDataSignature>,
    frame_signature: Option<VisibilitySignature>,
    cloud: Option<Arc<RenderGaussianCloud>>,
    visible_indices: Vec<SortedSplatIndex>,
    visible_before_cap: usize,
    farthest_depth: f32,
}

#[derive(Clone, PartialEq, Eq)]
struct CloudDataSignature {
    expected_splats: usize,
    sh_coeffs_per_channel: Option<usize>,
    transform_bits: [u32; 12],
}

#[derive(Clone, PartialEq, Eq)]
struct VisibilitySignature {
    camera: CameraSignature,
    controls: ControlsSignature,
}

#[derive(Clone, PartialEq, Eq)]
struct CameraSignature {
    view_from_world_bits: [u32; 12],
    projection_bits: [u32; 16],
    viewport_size_bits: [u32; 2],
}

#[derive(Clone, PartialEq, Eq)]
struct ControlsSignature {
    max_splats_rendered: usize,
    min_radius_px_bits: u32,
    opacity_scale_bits: u32,
    sigma_coverage_bits: u32,
}

impl CloudDataSignature {
    fn new(
        expected_splats: usize,
        sh_coefficients: Option<&RenderShCoefficients>,
        transform: &glam::Affine3A,
    ) -> Self {
        Self {
            expected_splats,
            sh_coeffs_per_channel: sh_coefficients.map(|coeffs| coeffs.coeffs_per_channel),
            transform_bits: transform.to_cols_array().map(f32::to_bits),
        }
    }
}

impl VisibilitySignature {
    fn new(camera: &CameraApproximation, controls: &RenderControls) -> Self {
        Self {
            camera: CameraSignature::from_camera(camera),
            controls: ControlsSignature {
                max_splats_rendered: controls.max_splats_rendered,
                min_radius_px_bits: controls.min_radius_px.to_bits(),
                opacity_scale_bits: controls.opacity_scale.to_bits(),
                sigma_coverage_bits: controls.sigma_coverage.to_bits(),
            },
        }
    }
}

impl CameraSignature {
    fn from_camera(camera: &CameraApproximation) -> Self {
        Self {
            view_from_world_bits: camera.view_from_world.to_cols_array().map(f32::to_bits),
            projection_bits: camera
                .projection_from_view
                .to_cols_array()
                .map(f32::to_bits),
            viewport_size_bits: camera.viewport_size_px.to_array().map(f32::to_bits),
        }
    }
}

impl IdentifiedViewSystem for GaussianSplatVisualizer {
    fn identifier() -> ViewSystemIdentifier {
        "GaussianSplats3D".into()
    }
}

impl VisualizerSystem for GaussianSplatVisualizer {
    fn visualizer_query_info(&self, _app_options: &AppOptions) -> VisualizerQueryInfo {
        VisualizerQueryInfo::from_archetype::<GaussianSplats3D>()
    }

    fn execute(
        &mut self,
        ctx: &ViewContext<'_>,
        query: &ViewQuery<'_>,
        context_systems: &ViewContextCollection,
    ) -> Result<VisualizerExecutionOutput, ViewSystemExecutionError> {
        let frame_start = Instant::now();
        let shared = SHARED_RENDER_STATE.clone();
        let (controls, scene_generation) = {
            let shared_state = shared.lock().unwrap();
            (shared_state.controls.clone(), shared_state.scene_generation)
        };

        if controls.render_mode != RenderMode::Splat {
            let mut shared_state = shared.lock().unwrap();
            shared_state.stats.visible_splats = 0;
            shared_state.stats.drawn_splats = 0;
            shared_state.stats.tile_intersections = 0;
            shared_state.stats.intersection_capacity = 0;
            shared_state.stats.intersection_capacity_saturated = false;
            shared_state.stats.cache_hits = 0;
            shared_state.stats.cache_misses = 0;
            shared_state.stats.timings = FrameTimingStats::default();
            return Ok(VisualizerExecutionOutput::default());
        }

        let mut output = VisualizerExecutionOutput::default();
        let transforms = context_systems.get::<TransformTreeContext>(&output)?;
        let mut draw_data = GaussianDrawData::new(ctx.render_ctx());
        let mut extra_draw_data = Vec::new();
        let use_gpu_projection = draw_data.uses_compute_projection(ctx.render_ctx());
        let mut visible_splats = 0usize;
        let mut drawn_splats = 0usize;
        let mut tile_intersections = 0usize;
        let mut intersection_capacity = 0usize;
        let mut intersection_capacity_saturated = false;
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;
        let mut timings = FrameTimingStats::default();
        let mut active_batches = Vec::new();

        for (data_result, instruction) in query.iter_visualizer_instruction_for(Self::identifier())
        {
            let query_start = Instant::now();
            let ent_path = &data_result.entity_path;
            let results = data_result.query_archetype_with_history::<GaussianSplats3D>(
                ctx,
                query,
                instruction,
            );
            let results = VisualizerInstructionQueryResults::new(instruction.id, &results, &output);

            let centers = results.iter_required(GaussianSplats3D::descriptor_centers().component);
            if centers.is_empty() {
                continue;
            }

            let quaternions =
                results.iter_required(GaussianSplats3D::descriptor_quaternions().component);
            let scales = results.iter_required(GaussianSplats3D::descriptor_scales().component);
            let opacities =
                results.iter_required(GaussianSplats3D::descriptor_opacities().component);
            let colors = results.iter_required(GaussianSplats3D::descriptor_colors().component);
            let expected_splats = count_splats_in_results(centers.slice::<[f32; 3]>());

            let latest_at_query = query.latest_at_query();
            let latest_at_results = data_result
                .latest_at_with_blueprint_resolved_data::<GaussianSplats3D>(
                    ctx,
                    &latest_at_query,
                    Some(instruction),
                );
            let sh_coefficients = match extract_sh_coefficients(&latest_at_results, expected_splats)
            {
                Ok(sh_coefficients) => sh_coefficients,
                Err(err) => {
                    re_log::warn_once!("{err}");
                    None
                }
            };

            let bounds = approximate_bounds_from_results(centers.slice::<[f32; 3]>());
            let camera = camera_from_live_view(ctx, query, bounds)
                .unwrap_or_else(|| fallback_camera(bounds));

            let transform = transforms
                .target_from_entity_path(ent_path.hash())
                .and_then(|result| result.as_ref().ok())
                .map(|transform_info| {
                    transform_info
                        .single_transform_required_for_entity(ent_path, GaussianSplats3D::name())
                        .as_affine3a()
                })
                .unwrap_or(glam::Affine3A::IDENTITY);

            let batch_label = format!("gaussian_splats::{ent_path}::scene{scene_generation}");
            let data_signature =
                CloudDataSignature::new(expected_splats, sh_coefficients.as_ref(), &transform);
            let visibility_signature = VisibilitySignature::new(&camera, &controls);
            timings.query_ms += query_start.elapsed().as_secs_f32() * 1000.0;

            let cache_entry = self.batch_cache.entry(batch_label.clone()).or_default();
            if cache_entry.data_signature.as_ref() != Some(&data_signature) {
                let decode_start = Instant::now();
                cache_entry.cloud = Some(Arc::new(build_render_cloud(
                    centers.slice::<[f32; 3]>(),
                    quaternions.slice::<[f32; 4]>(),
                    scales.slice::<[f32; 3]>(),
                    opacities.slice::<f32>(),
                    colors.slice::<u32>(),
                    transform,
                    sh_coefficients,
                )));
                cache_entry.data_signature = Some(data_signature);
                cache_entry.frame_signature = None;
                timings.query_ms += decode_start.elapsed().as_secs_f32() * 1000.0;
            }

            let Some(cloud) = cache_entry.cloud.as_ref() else {
                continue;
            };

            if cache_entry.frame_signature.as_ref() == Some(&visibility_signature) {
                cache_hits += 1;
            } else {
                cache_misses += 1;
                let (visible_before_cap, farthest_depth) = rebuild_visible_indices(
                    &mut cache_entry.visible_indices,
                    cloud,
                    &camera,
                    &controls,
                    use_gpu_projection,
                    &mut timings,
                );
                cache_entry.visible_before_cap = visible_before_cap;
                cache_entry.farthest_depth = farthest_depth;
                cache_entry.frame_signature = Some(visibility_signature);
            }

            visible_splats += cache_entry.visible_before_cap;
            drawn_splats += cache_entry.visible_indices.len();
            let submission = draw_data.add_batch(
                ctx.render_ctx(),
                &batch_label,
                &controls,
                cloud,
                &camera,
                &cache_entry.visible_indices,
                cache_entry.farthest_depth,
            );
            timings.upload_ms += submission.upload_ms;
            tile_intersections += submission.tile_intersections;
            intersection_capacity += submission.intersection_capacity;
            intersection_capacity_saturated |= submission.intersection_capacity_saturated;
            if let Some(extra) = submission.extra_draw_data {
                extra_draw_data.push(extra);
            }
            active_batches.push(batch_label);
        }

        self.batch_cache
            .retain(|label, _| active_batches.iter().any(|active| active == label));

        {
            let mut shared_state = shared.lock().unwrap();
            shared_state.stats.visible_splats = visible_splats;
            shared_state.stats.drawn_splats = drawn_splats;
            shared_state.stats.tile_intersections = tile_intersections;
            shared_state.stats.intersection_capacity = intersection_capacity;
            shared_state.stats.intersection_capacity_saturated = intersection_capacity_saturated;
            shared_state.stats.cache_hits = cache_hits;
            shared_state.stats.cache_misses = cache_misses;
            timings.cpu_total_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
            shared_state.stats.timings = timings;
        }

        output.draw_data = vec![draw_data.into()];
        output.draw_data.extend(extra_draw_data);
        Ok(output)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_render_cloud<'a, Idx, ICenters, IQuaternions, IScales, IOpacities, IColors>(
    centers: ICenters,
    quaternions: IQuaternions,
    scales: IScales,
    opacities: IOpacities,
    colors: IColors,
    transform: glam::Affine3A,
    sh_coefficients: Option<RenderShCoefficients>,
) -> RenderGaussianCloud
where
    Idx: Ord,
    ICenters: IntoIterator<Item = (Idx, &'a [[f32; 3]])>,
    IQuaternions: IntoIterator<Item = (Idx, &'a [[f32; 4]])>,
    IScales: IntoIterator<Item = (Idx, &'a [[f32; 3]])>,
    IOpacities: IntoIterator<Item = (Idx, &'a [f32])>,
    IColors: IntoIterator<Item = (Idx, &'a [u32])>,
{
    let mut means_world = Vec::new();
    let mut quats_world = Vec::new();
    let mut scales_world = Vec::new();
    let mut opacities_world = Vec::new();
    let mut colors_world = Vec::new();

    for (_index, centers, quats, scales, opacities, colors) in
        re_query::range_zip_1x4(centers, quaternions, scales, opacities, colors)
    {
        let quats = quats.unwrap_or_default();
        let scales = scales.unwrap_or_default();
        let opacities = opacities.unwrap_or_default();
        let colors = colors.unwrap_or_default();

        let count = centers
            .len()
            .min(quats.len())
            .min(scales.len())
            .min(opacities.len())
            .min(colors.len());

        means_world.reserve(count);
        quats_world.reserve(count);
        scales_world.reserve(count);
        opacities_world.reserve(count);
        colors_world.reserve(count);

        for row_index in 0..count {
            means_world.push(transform.transform_point3(Vec3::from_array(centers[row_index])));
            quats_world.push(normalize_quat_or_identity(Quat::from_xyzw(
                quats[row_index][0],
                quats[row_index][1],
                quats[row_index][2],
                quats[row_index][3],
            )));
            scales_world.push(Vec3::from_array(scales[row_index]).max(Vec3::splat(1e-4)));
            opacities_world.push(opacities[row_index].clamp(0.0, 1.0));
            colors_world.push(rerun_color_to_rgb(colors[row_index]));
        }
    }

    let bounds_world = approximate_bounds_from_points(&means_world);

    RenderGaussianCloud {
        means_world: Arc::from(means_world),
        quats: Arc::from(quats_world),
        scales: Arc::from(scales_world),
        opacities: Arc::from(opacities_world),
        colors_dc: Arc::from(colors_world),
        sh_coeffs: sh_coefficients,
        bounds_world,
    }
}

fn approximate_bounds_from_points(points: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);

    for point in points {
        min = min.min(*point);
        max = max.max(*point);
    }

    min.is_finite().then_some((min, max))
}

fn rebuild_visible_indices(
    visible_indices: &mut Vec<SortedSplatIndex>,
    cloud: &RenderGaussianCloud,
    camera: &CameraApproximation,
    controls: &RenderControls,
    use_gpu_projection: bool,
    timings: &mut FrameTimingStats,
) -> (usize, f32) {
    visible_indices.clear();

    let project_start = Instant::now();
    if use_gpu_projection {
        rebuild_compute_candidates(visible_indices, cloud, camera, controls);
    } else {
        rebuild_cpu_projected_visibility(visible_indices, cloud, camera, controls);
    }
    timings.project_ms += project_start.elapsed().as_secs_f32() * 1000.0;
    let visible_before_cap = visible_indices.len();

    let sort_start = Instant::now();
    retain_nearest_sorted(visible_indices, controls.max_splats_rendered);
    timings.sort_ms += sort_start.elapsed().as_secs_f32() * 1000.0;
    let farthest_depth = visible_indices
        .first()
        .map(|visible| visible.camera_depth)
        .unwrap_or(0.0);

    (visible_before_cap, farthest_depth)
}

fn rebuild_compute_candidates(
    visible_indices: &mut Vec<SortedSplatIndex>,
    cloud: &RenderGaussianCloud,
    camera: &CameraApproximation,
    controls: &RenderControls,
) {
    let clip_margin = 1.5_f32;
    collect_visible_indices(
        visible_indices,
        cloud,
        PARALLEL_SPLAT_THRESHOLD,
        |index, mean_world| {
            let opacity = cloud.opacities[index] * controls.opacity_scale;
            if opacity <= 0.0 {
                return None;
            }

            let mean_view = camera.view_from_world.transform_point3(mean_world);
            let camera_depth = -mean_view.z;
            if !camera_depth.is_finite() || camera_depth <= camera.near_plane {
                return None;
            }

            let clip = camera.projection_from_view * mean_view.extend(1.0);
            if !clip.is_finite() || clip.w.abs() <= 1e-6 {
                return None;
            }

            let center_ndc = clip.truncate() / clip.w;
            if center_ndc.x.abs() > clip_margin || center_ndc.y.abs() > clip_margin {
                return None;
            }

            Some(SortedSplatIndex {
                splat_index: index as u32,
                camera_depth,
            })
        },
    );
}

fn rebuild_cpu_projected_visibility(
    visible_indices: &mut Vec<SortedSplatIndex>,
    cloud: &RenderGaussianCloud,
    camera: &CameraApproximation,
    controls: &RenderControls,
) {
    let tan_half_fov_y = (camera.vertical_fov * 0.5).tan().max(1e-6);
    let focal_y = 1.0 / tan_half_fov_y;
    let focal_x = focal_y / camera.aspect_ratio.max(1e-6);
    let focal_max = focal_x.max(focal_y);
    let viewport_min = camera.viewport_size_px.min_element().max(1.0);
    collect_visible_indices(
        visible_indices,
        cloud,
        PARALLEL_SPLAT_THRESHOLD,
        |index, mean_world| {
            let opacity = cloud.opacities[index] * controls.opacity_scale;
            if opacity <= 0.0 {
                return None;
            }

            let mean_view = camera.view_from_world.transform_point3(mean_world);
            let camera_depth = -mean_view.z;
            if !camera_depth.is_finite() || camera_depth <= camera.near_plane {
                return None;
            }

            let center_ndc = Vec2::new(
                focal_x * mean_view.x / camera_depth,
                focal_y * mean_view.y / camera_depth,
            );
            if !center_ndc.is_finite() {
                return None;
            }

            let approx_radius_ndc =
                controls.sigma_coverage * cloud.scales[index].max_element().max(1e-6) * focal_max
                    / camera_depth.max(1e-6);
            let approx_radius_px = approx_radius_ndc * 0.5 * viewport_min;
            if approx_radius_px < controls.min_radius_px {
                return None;
            }

            if center_ndc.x + approx_radius_ndc < -1.0
                || center_ndc.x - approx_radius_ndc > 1.0
                || center_ndc.y + approx_radius_ndc < -1.0
                || center_ndc.y - approx_radius_ndc > 1.0
            {
                return None;
            }

            Some(SortedSplatIndex {
                splat_index: index as u32,
                camera_depth,
            })
        },
    );
}

fn retain_nearest_sorted(visible_indices: &mut Vec<SortedSplatIndex>, max_splats: usize) {
    if max_splats == 0 {
        visible_indices.clear();
        return;
    }

    if visible_indices.len() > max_splats {
        let nth = max_splats.saturating_sub(1);
        visible_indices.select_nth_unstable_by(nth, |left, right| {
            left.camera_depth
                .partial_cmp(&right.camera_depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        visible_indices.truncate(max_splats);
    }

    if visible_indices.len() >= PARALLEL_SPLAT_THRESHOLD {
        visible_indices.par_sort_unstable_by(|left, right| {
            right
                .camera_depth
                .partial_cmp(&left.camera_depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    } else {
        visible_indices.sort_by(|left, right| {
            right
                .camera_depth
                .partial_cmp(&left.camera_depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
}

fn collect_visible_indices<F>(
    visible_indices: &mut Vec<SortedSplatIndex>,
    cloud: &RenderGaussianCloud,
    parallel_threshold: usize,
    build: F,
) where
    F: Fn(usize, Vec3) -> Option<SortedSplatIndex> + Sync + Send,
{
    visible_indices.clear();
    if cloud.len() >= parallel_threshold {
        *visible_indices = cloud
            .means_world
            .par_iter()
            .enumerate()
            .filter_map(|(index, mean_world)| build(index, *mean_world))
            .collect();
    } else {
        visible_indices.extend(
            cloud
                .means_world
                .iter()
                .enumerate()
                .filter_map(|(index, mean_world)| build(index, *mean_world)),
        );
    }
}

fn approximate_bounds_from_results<'a, I, Idx>(centers: I) -> Option<(Vec3, Vec3)>
where
    I: IntoIterator<Item = (Idx, &'a [[f32; 3]])>,
{
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);

    for (_index, positions) in centers {
        for position in positions {
            let position = Vec3::from_array(*position);
            min = min.min(position);
            max = max.max(position);
        }
    }

    min.is_finite().then_some((min, max))
}

fn count_splats_in_results<'a, I, Idx>(centers: I) -> usize
where
    I: IntoIterator<Item = (Idx, &'a [[f32; 3]])>,
{
    centers
        .into_iter()
        .map(|(_index, positions)| positions.len())
        .sum()
}

fn extract_sh_coefficients(
    latest_at_results: &re_view::BlueprintResolvedLatestAtResults<'_>,
    expected_splats: usize,
) -> Result<Option<RenderShCoefficients>, String> {
    let Some(tensor) = latest_at_results.get_mono::<re_sdk_types::components::TensorData>(
        GaussianSplats3D::descriptor_sh_coefficients().component,
    ) else {
        return Ok(None);
    };

    let shape = tensor.shape();
    if shape.len() != 3 {
        return Err(format!(
            "invalid SH tensor shape {:?}: expected [num_splats, coeffs_per_channel, 3]",
            shape
        ));
    }

    let tensor_splats = usize::try_from(shape[0])
        .map_err(|_| format!("SH tensor splat count {} does not fit into usize", shape[0]))?;
    if tensor_splats != expected_splats {
        return Err(format!(
            "invalid SH tensor shape {:?}: expected {} splats, got {}",
            shape, expected_splats, tensor_splats
        ));
    }

    if shape[2] != 3 {
        return Err(format!(
            "invalid SH tensor shape {:?}: last dimension must be 3 RGB channels",
            shape
        ));
    }

    let coeffs_per_channel = usize::try_from(shape[1]).map_err(|_| {
        format!(
            "SH tensor coefficient count {} does not fit into usize",
            shape[1]
        )
    })?;
    if sh_degree_from_coeffs(coeffs_per_channel).is_none() {
        return Err(format!(
            "unsupported SH tensor coefficient count {coeffs_per_channel}; expected one of 1, 4, 9, 16, 25"
        ));
    }

    let coefficients: Arc<[f32]> = match &tensor.buffer {
        re_sdk_types::datatypes::TensorBuffer::F32(values) => Arc::from(values.as_ref()),
        other => {
            return Err(format!(
                "invalid SH tensor dtype {:?}: expected Float32 coefficients",
                other.dtype()
            ));
        }
    };

    let expected_len = expected_splats
        .checked_mul(coeffs_per_channel)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| "SH tensor size overflow".to_owned())?;
    if coefficients.len() != expected_len {
        return Err(format!(
            "invalid SH tensor payload: expected {} floats, got {}",
            expected_len,
            coefficients.len()
        ));
    }

    Ok(Some(RenderShCoefficients {
        coeffs_per_channel,
        coefficients,
    }))
}

fn rerun_color_to_rgb(color: u32) -> [f32; 3] {
    let [r, g, b, _a] = re_sdk_types::datatypes::Rgba32::from_u32(color).to_array();
    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
}

fn camera_from_live_view(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    bounds: Option<(Vec3, Vec3)>,
) -> Option<CameraApproximation> {
    if let Some(camera) = camera_from_spatial_view_state(ctx, query) {
        return Some(camera);
    }

    camera_from_blueprint(ctx, query, bounds)
}

fn camera_from_spatial_view_state(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
) -> Option<CameraApproximation> {
    let spatial_view_state = ctx.view_state.as_any().downcast_ref::<SpatialViewState>()?;
    let eye = spatial_view_state.state_3d.eye_state.last_eye?;
    let vertical_fov = eye.fov_y?;
    let viewport_size_px = published_viewport_size_px(ctx, query)?;
    let aspect_ratio = (viewport_size_px.x / viewport_size_px.y.max(1.0)).max(1e-4);
    let near_plane = eye.near();
    let view_from_world_iso = eye.world_from_rub_view.inverse();
    let view_from_world = glam::Affine3A::from_mat4(view_from_world_iso.to_mat4());
    let projection_from_view =
        glam::Mat4::perspective_infinite_rh(vertical_fov, aspect_ratio, near_plane);
    let world_position = eye.pos_in_world();
    let forward = eye.forward_in_world();

    Some(CameraApproximation {
        view_from_world,
        projection_from_view,
        world_position,
        forward,
        viewport_size_px,
        aspect_ratio,
        near_plane,
        vertical_fov,
    })
}

fn camera_from_blueprint(
    ctx: &ViewContext<'_>,
    query: &ViewQuery<'_>,
    bounds: Option<(Vec3, Vec3)>,
) -> Option<CameraApproximation> {
    let eye_property = ViewProperty::from_archetype::<EyeControls3D>(
        ctx.blueprint_db(),
        ctx.blueprint_query(),
        query.view_id,
    );

    let bounds_center = bounds
        .map(|(min, max)| 0.5 * (min + max))
        .unwrap_or(Vec3::ZERO);
    let position = eye_property
        .component_or_fallback::<Position3D>(ctx, EyeControls3D::descriptor_position().component)
        .ok()
        .map(|position| Vec3::from(position.0))
        .unwrap_or(bounds_center + Vec3::new(0.0, 0.0, 3.0));
    let look_target = eye_property
        .component_or_fallback::<Position3D>(ctx, EyeControls3D::descriptor_look_target().component)
        .ok()
        .map(|position| Vec3::from(position.0))
        .unwrap_or(bounds_center);
    let up = eye_property
        .component_or_fallback::<Vector3D>(ctx, EyeControls3D::descriptor_eye_up().component)
        .ok()
        .map(|vector| Vec3::from(vector.0))
        .filter(|up| up.length_squared() > 1e-6)
        .unwrap_or(Vec3::Y);

    let viewport_size_px = published_viewport_size_px(ctx, query).unwrap_or_else(|| {
        let viewport_rect = ctx.egui_ctx().content_rect();
        let viewport_size_px = viewport_rect.size() * ctx.egui_ctx().pixels_per_point();
        Vec2::new(viewport_size_px.x.max(1.0), viewport_size_px.y.max(1.0))
    });
    Some(make_camera_approximation(
        position,
        look_target,
        up.normalize_or_zero(),
        55.0_f32.to_radians(),
        viewport_size_px,
        0.01,
    ))
}

fn published_viewport_size_px(ctx: &ViewContext<'_>, query: &ViewQuery<'_>) -> Option<Vec2> {
    let view_info = ctx.egui_ctx().memory_mut(|memory| {
        memory
            .caches
            .cache::<re_viewer_context::ViewRectPublisher>()
            .get(&query.view_id)
            .cloned()
    })?;
    let rect = view_info.rect.shrink(2.5);
    if !rect.is_positive() {
        return None;
    }

    let pixels_per_point = ctx.egui_ctx().pixels_per_point();
    let viewport_size_px = rect.size() * pixels_per_point;
    Some(Vec2::new(
        viewport_size_px.x.max(1.0),
        viewport_size_px.y.max(1.0),
    ))
}

fn fallback_camera(bounds: Option<(Vec3, Vec3)>) -> CameraApproximation {
    let (center, extent) = bounds
        .map(|(min, max)| (0.5 * (min + max), max - min))
        .unwrap_or((Vec3::ZERO, Vec3::ONE));
    let distance = extent.length().max(1.0) * 1.5;
    make_camera_approximation(
        center + Vec3::new(distance, distance * 0.5, distance),
        center,
        Vec3::Y,
        55.0_f32.to_radians(),
        Vec2::new(1600.0, 900.0),
        0.01,
    )
}

#[cfg(test)]
mod tests {
    use super::{SortedSplatIndex, retain_nearest_sorted};

    #[test]
    fn retain_nearest_sorted_keeps_closest_n_back_to_front() {
        let mut indices = vec![
            SortedSplatIndex {
                splat_index: 0,
                camera_depth: 2.0,
            },
            SortedSplatIndex {
                splat_index: 1,
                camera_depth: 10.0,
            },
            SortedSplatIndex {
                splat_index: 2,
                camera_depth: 1.0,
            },
            SortedSplatIndex {
                splat_index: 3,
                camera_depth: 6.0,
            },
        ];

        retain_nearest_sorted(&mut indices, 3);

        assert_eq!(indices.len(), 3);
        assert_eq!(indices[0].camera_depth, 6.0);
        assert_eq!(indices[1].camera_depth, 2.0);
        assert_eq!(indices[2].camera_depth, 1.0);
    }
}
