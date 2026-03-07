//! CPU reference preparation path.
//!
//! This path stays available for downlevel backends and as a correctness reference when the
//! compute/tile pipeline is unavailable.

use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;

use super::*;
use crate::projection::{build_prepared_splat, project_gaussian_to_ndc};
use crate::scene::RenderShCoefficients;
use crate::sh::evaluate_sh_rgb;

impl GaussianRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_cpu_batch(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        cloud: &Arc<RenderGaussianCloud>,
        camera: &CameraApproximation,
        visible_indices: &[SortedSplatIndex],
        farthest_depth: f32,
    ) -> PreparedBatch {
        let upload_start = Instant::now();
        let mut cache = self.batch_cache.lock().unwrap();
        let resources = cache.entry(label.to_owned()).or_insert_with(|| {
            self.create_batch_resources(ctx, label, cloud, visible_indices.len().max(1))
        });

        if resources.instance_capacity < visible_indices.len() {
            self.grow_instance_buffer(ctx, label, resources, visible_indices.len());
        }

        let render_uniform = gpu_data::UniformBuffer {
            radius_scale: controls.radius_scale,
            opacity_scale: controls.opacity_scale,
            alpha_discard_threshold: controls.alpha_discard_threshold,
            _pad0: 0.0,
            end_padding: [re_renderer::wgpu_buffer_types::PaddingRow::default(); 15],
        };
        ctx.queue.write_buffer(
            &resources.render_uniform_buffer,
            0,
            bytemuck::bytes_of(&render_uniform),
        );

        resources.cpu_instances.clear();
        resources.cpu_instances.reserve(visible_indices.len());

        // Build the exact projected splats on CPU. This path doubles as a fallback and as a
        // correctness reference when debugging the compute renderer.
        for visible in visible_indices {
            let index = visible.splat_index as usize;
            let base_opacity = cloud.opacities[index].clamp(0.0, 1.0);
            let effective_opacity = base_opacity * controls.opacity_scale;
            if effective_opacity <= 0.0 {
                continue;
            }

            let Some(projected) = project_gaussian_to_ndc(
                camera,
                cloud.means_world[index],
                cloud.quats[index],
                cloud.scales[index],
                effective_opacity,
                controls.min_radius_px,
                controls.sigma_coverage,
            ) else {
                continue;
            };

            let color_rgb = cloud
                .sh_coeffs
                .as_ref()
                .and_then(|sh| {
                    sh_color_for_splat(sh, index, cloud.means_world[index] - camera.world_position)
                })
                .unwrap_or(cloud.colors_dc[index]);

            let prepared = build_prepared_splat(projected, color_rgb, base_opacity);
            resources
                .cpu_instances
                .push(gpu_data::InstanceData::from_prepared(prepared));
        }

        ctx.queue.write_buffer(
            &resources.instance_buffer,
            0,
            bytemuck::cast_slice(resources.cpu_instances.as_slice()),
        );

        PreparedBatch {
            batch: Some(GaussianBatch {
                payload: GaussianBatchPayload::Instances {
                    render_bind_group: resources.render_bind_group.clone(),
                    instance_buffer: resources.instance_buffer.clone(),
                    instance_count: resources.cpu_instances.len() as u32,
                    indirect_draw_buffer: None,
                },
                farthest_depth,
            }),
            upload_ms: upload_start.elapsed().as_secs_f32() * 1000.0,
            extra_draw_data: None,
            tile_intersections: 0,
            intersection_capacity: 0,
            intersection_capacity_saturated: false,
        }
    }
}

pub(super) fn sh_color_for_splat(
    sh: &RenderShCoefficients,
    splat_index: usize,
    view_direction: Vec3,
) -> Option<[f32; 3]> {
    // If higher-order SH is missing, the DC term is already the correct color.
    let coeffs_per_channel = sh.coeffs_per_channel;
    let coeffs = sh.coefficients.as_ref();
    let coeff_stride = coeffs_per_channel.checked_mul(3)?;
    let start = splat_index.checked_mul(coeff_stride)?;
    let end = start.checked_add(coeff_stride)?;
    evaluate_sh_rgb(coeffs.get(start..end)?, coeffs_per_channel, view_direction)
}
