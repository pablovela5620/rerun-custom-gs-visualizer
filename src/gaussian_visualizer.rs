use glam::{Quat, Vec2, Vec3};
use re_sdk_types::blueprint::archetypes::EyeControls3D;
use re_sdk_types::components::{Position3D, Vector3D};
use re_view::{DataResultQuery as _, VisualizerInstructionQueryResults};
use re_view_spatial::TransformTreeContext;
use re_viewer_context::{
    AppOptions, IdentifiedViewSystem, ViewContext, ViewContextCollection, ViewQuery,
    ViewSystemExecutionError, ViewSystemIdentifier, VisualizerExecutionOutput, VisualizerQueryInfo,
    VisualizerSystem,
};
use re_viewport_blueprint::ViewProperty;
use rerun::Archetype as _;

use crate::gaussian_archetype::GaussianSplats3D;
use crate::gaussian_renderer::GaussianDrawData;
use crate::math::{
    build_prepared_splat, evaluate_sh_rgb, make_camera_approximation, normalize_quat_or_identity,
    project_gaussian_to_ndc, sh_degree_from_coeffs,
};
use crate::model::{CameraApproximation, RenderMode, SHARED_RENDER_STATE};

#[derive(Default)]
pub struct GaussianSplatVisualizer;

#[derive(Clone)]
struct ShCoefficientTensor {
    coeffs_per_channel: usize,
    coefficients: Vec<f32>,
}

impl ShCoefficientTensor {
    fn color_for_splat(&self, splat_index: usize, view_direction: Vec3) -> Option<[f32; 3]> {
        let base = splat_index
            .checked_mul(self.coeffs_per_channel)?
            .checked_mul(3)?;
        let end = base.checked_add(self.coeffs_per_channel * 3)?;
        evaluate_sh_rgb(
            self.coefficients.get(base..end)?,
            self.coeffs_per_channel,
            view_direction,
        )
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
        let shared = SHARED_RENDER_STATE.clone();
        let controls = shared.lock().unwrap().controls.clone();
        if controls.render_mode != RenderMode::Splat {
            let mut shared_state = shared.lock().unwrap();
            shared_state.stats.visible_splats = 0;
            shared_state.stats.drawn_splats = 0;
            return Ok(VisualizerExecutionOutput::default());
        }

        let mut output = VisualizerExecutionOutput::default();
        let transforms = context_systems.get::<TransformTreeContext>(&output)?;
        let mut draw_data = GaussianDrawData::new(ctx.render_ctx());
        let mut visible_splats = 0usize;
        let mut drawn_splats = 0usize;

        for (data_result, instruction) in query.iter_visualizer_instruction_for(Self::identifier())
        {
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
            let camera = camera_from_blueprint(ctx, query, bounds)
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

            let mut prepared = Vec::new();
            let mut global_splat_offset = 0usize;
            for (_index, centers, quats, scales, opacities, colors) in re_query::range_zip_1x4(
                centers.slice::<[f32; 3]>(),
                quaternions.slice::<[f32; 4]>(),
                scales.slice::<[f32; 3]>(),
                opacities.slice::<f32>(),
                colors.slice::<u32>(),
            ) {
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

                for row_index in 0..count {
                    let mean_world =
                        transform.transform_point3(Vec3::from_array(centers[row_index]));
                    let quat = normalize_quat_or_identity(Quat::from_xyzw(
                        quats[row_index][0],
                        quats[row_index][1],
                        quats[row_index][2],
                        quats[row_index][3],
                    ));
                    let scale = Vec3::from_array(scales[row_index]).max(Vec3::splat(1e-4));
                    let opacity = opacities[row_index].clamp(0.0, 1.0) * controls.opacity_scale;
                    if opacity <= 0.0 {
                        continue;
                    }

                    if let Some(projected) = project_gaussian_to_ndc(
                        &camera,
                        mean_world,
                        quat,
                        scale,
                        controls.min_radius_px,
                        controls.sigma_coverage,
                    ) {
                        let splat_index = global_splat_offset + row_index;
                        let color_rgb = sh_coefficients
                            .as_ref()
                            .and_then(|sh_coefficients| {
                                sh_coefficients.color_for_splat(
                                    splat_index,
                                    mean_world - camera.world_position,
                                )
                            })
                            .unwrap_or_else(|| rerun_color_to_rgb(colors[row_index]));
                        prepared.push(build_prepared_splat(
                            projected,
                            color_rgb,
                            opacity.clamp(0.0, 1.0),
                        ));
                    }
                }

                global_splat_offset += count;
            }

            visible_splats += prepared.len();

            prepared.sort_by(|left, right| {
                right
                    .camera_depth
                    .partial_cmp(&left.camera_depth)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            if prepared.len() > controls.max_splats_rendered {
                prepared.sort_by(|left, right| {
                    left.camera_depth
                        .partial_cmp(&right.camera_depth)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                prepared.truncate(controls.max_splats_rendered);
                prepared.sort_by(|left, right| {
                    right
                        .camera_depth
                        .partial_cmp(&left.camera_depth)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }

            drawn_splats += prepared.len();
            draw_data.add_batch(
                ctx.render_ctx(),
                &format!("gaussian_splats::{}", ent_path),
                &controls,
                &prepared,
            );
        }

        {
            let mut shared_state = shared.lock().unwrap();
            shared_state.stats.visible_splats = visible_splats;
            shared_state.stats.drawn_splats = drawn_splats;
        }

        output.draw_data = vec![draw_data.into()];
        Ok(output)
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
) -> Result<Option<ShCoefficientTensor>, String> {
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

    let coefficients = match &tensor.buffer {
        re_sdk_types::datatypes::TensorBuffer::F32(values) => values.as_ref().to_vec(),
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

    Ok(Some(ShCoefficientTensor {
        coeffs_per_channel,
        coefficients,
    }))
}

fn rerun_color_to_rgb(color: u32) -> [f32; 3] {
    let [r, g, b, _a] = re_sdk_types::datatypes::Rgba32::from_u32(color).to_array();
    [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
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

    let viewport_rect = ctx.egui_ctx().content_rect();
    let viewport_size_px = viewport_rect.size() * ctx.egui_ctx().pixels_per_point();
    Some(make_camera_approximation(
        position,
        look_target,
        up.normalize_or_zero(),
        55.0_f32.to_radians(),
        Vec2::new(viewport_size_px.x.max(1.0), viewport_size_px.y.max(1.0)),
        0.01,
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
