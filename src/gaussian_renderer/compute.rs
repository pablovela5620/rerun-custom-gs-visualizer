//! Brush-inspired compute/tile preparation path.
//!
//! The public facade decides when compute is available. This module owns the per-frame GPU work
//! that starts from the CPU-provided candidate list and ends at the tile raster/composite pass.

use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::sh::sh_degree_from_coeffs;

impl GaussianRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_compute_batch(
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
        let pipelines = self
            .compute_pipelines
            .as_ref()
            .expect("compute pipelines should exist when compute mode is enabled");
        let selected_limit = visible_indices.len().max(1);

        // Step 1: make sure the persistent per-cloud buffers are large enough for this frame.
        if resources.instance_capacity < selected_limit {
            self.grow_instance_buffer(ctx, label, resources, selected_limit);
        }
        let compute = resources
            .compute
            .as_mut()
            .expect("compute resources should exist when compute pipelines are enabled");
        self.process_intersection_count_readbacks(ctx, label, compute, &resources.instance_buffer);
        self.ensure_tile_raster_resources(
            ctx,
            label,
            compute,
            &resources.instance_buffer,
            camera.viewport_size_px,
        );

        let render_uniform = gpu_data::UniformBuffer {
            radius_scale: controls.radius_scale,
            opacity_scale: controls.opacity_scale,
            alpha_discard_threshold: controls.alpha_discard_threshold,
            _pad0: 0.0,
            end_padding: [re_renderer::wgpu_buffer_types::PaddingRow::default(); 15],
        };
        let coeffs_per_channel = cloud
            .sh_coeffs
            .as_ref()
            .map_or(0_u32, |sh| sh.coeffs_per_channel as u32);
        let sh_degree = sh_degree_from_coeffs(coeffs_per_channel as usize).unwrap_or(0);
        let block_count = compaction_block_count(selected_limit) as u32;
        let tile_bounds = calc_tile_bounds(camera.viewport_size_px);
        let project_uniform = gpu_data::ProjectUniformBuffer {
            view_from_world: glam::Mat4::from(camera.view_from_world).to_cols_array_2d(),
            projection_from_view: camera.projection_from_view.to_cols_array_2d(),
            camera_world_position: camera.world_position.extend(0.0).to_array(),
            viewport_and_near: [
                camera.viewport_size_px.x,
                camera.viewport_size_px.y,
                camera.near_plane,
                controls.min_radius_px,
            ],
            sigma_and_counts: [
                controls.sigma_coverage.to_bits(),
                selected_limit as u32,
                coeffs_per_channel,
                sh_degree,
            ],
            _pad: [[
                u32::from(cloud.sh_coeffs.is_some()),
                controls.opacity_scale.to_bits(),
                controls.max_splats_rendered.min(u32::MAX as usize) as u32,
                0,
            ]],
        };
        let scan_uniform = gpu_data::ScanUniformBuffer {
            total_selected: selected_limit as u32,
            block_count,
            _pad: [0; 2],
        };
        let map_uniform = gpu_data::MapUniformBuffer {
            total_selected: selected_limit as u32,
            intersection_capacity: compute.intersection_capacity.min(u32::MAX as usize) as u32,
            tile_bounds_x: tile_bounds.x,
            tile_bounds_y: tile_bounds.y,
        };
        ctx.queue.write_buffer(
            &resources.render_uniform_buffer,
            0,
            bytemuck::bytes_of(&render_uniform),
        );
        ctx.queue.write_buffer(
            &compute.project_uniform_buffer,
            0,
            bytemuck::bytes_of(&project_uniform),
        );
        ctx.queue.write_buffer(
            &compute.scan_uniform_buffer,
            0,
            bytemuck::bytes_of(&scan_uniform),
        );
        ctx.queue.write_buffer(
            &compute.map_uniform_buffer,
            0,
            bytemuck::bytes_of(&map_uniform),
        );

        // Step 2: upload the CPU-provided candidate ordering. The compute path starts from the
        // same visible list as the stable CPU path, then moves the heavy projection/raster work
        // onto the GPU.
        compute.cpu_indices.clear();
        compute.cpu_indices.reserve(visible_indices.len());
        compute.cpu_indices.extend(
            visible_indices
                .iter()
                .rev()
                .map(|visible| visible.splat_index),
        );
        ctx.queue.write_buffer(
            &compute.index_buffer,
            0,
            bytemuck::cast_slice(compute.cpu_indices.as_slice()),
        );

        let (project_x, project_y) =
            dispatch_grid_1d(selected_limit as u32, PROJECT_WORKGROUP_SIZE);
        {
            // Step 3: project, count tile intersections, and map each splat to its tile coverage.
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });

            compute_pass.set_pipeline(&pipelines.project_pipeline);
            compute_pass.set_bind_group(0, compute.project_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(project_x, project_y, 1);

            let (scan_x, scan_y) = dispatch_grid_1d(block_count, 1);
            compute_pass.set_pipeline(&pipelines.scan_blocks_pipeline);
            compute_pass.set_bind_group(0, compute.tile_count_scan_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(scan_x, scan_y, 1);

            compute_pass.set_pipeline(&pipelines.scan_block_sums_pipeline);
            compute_pass.set_bind_group(
                0,
                compute.tile_count_scan_block_sums_bind_group.as_ref(),
                &[],
            );
            compute_pass.dispatch_workgroups(1, 1, 1);

            compute_pass.set_pipeline(&pipelines.map_intersections_pipeline);
            compute_pass.set_bind_group(0, compute.map_intersections_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(project_x, project_y, 1);

            compute_pass.set_pipeline(&pipelines.clamp_intersection_count_pipeline);
            compute_pass.set_bind_group(0, compute.map_intersections_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(1, 1, 1);
        }

        if let Some(slot) = compute
            .intersection_count_readback_slots
            .iter_mut()
            .find(|slot| slot.state == IntersectionCountReadbackState::Idle)
        {
            // Read back the exact intersection demand so dense scenes can grow the staging buffers
            // safely on a later frame without stalling the normal render path.
            *slot.result.lock().unwrap() = None;
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            encoder.get().copy_buffer_to_buffer(
                &compute.tile_intersection_count_buffer,
                0,
                &slot.buffer,
                0,
                std::mem::size_of::<gpu_data::DrawIndirectArgs>() as u64,
            );
            slot.state = IntersectionCountReadbackState::CopySubmitted;
        }

        let tile_count_bits =
            (u32::BITS - (tile_count(tile_bounds).max(1) as u32).leading_zeros()).max(1);
        let sort_passes = tile_count_bits.div_ceil(4);
        let (sort_count_x, sort_count_y) =
            dispatch_grid_for_workgroups(compute.sort_workgroup_count.max(1));
        let (sort_reduce_x, sort_reduce_y) =
            dispatch_grid_for_workgroups(compute.sort_reduce_workgroup_count.max(1));
        for pass_index in 0..sort_passes {
            // Step 4: radix-sort the tile intersections so each tile can consume a contiguous
            // intersection range during raster.
            let sort_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}::sort_uniform_pass_{pass_index}")),
                size: std::mem::size_of::<gpu_data::SortUniformBuffer>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            let sort_uniform = gpu_data::SortUniformBuffer {
                shift: pass_index * 4,
                total_keys_unused: 0,
                _pad: [0; 2],
            };
            ctx.queue
                .write_buffer(&sort_uniform_buffer, 0, bytemuck::bytes_of(&sort_uniform));

            let use_primary_as_source = pass_index % 2 == 0;
            let (src_keys_buffer, src_values_buffer, dst_keys_buffer, dst_values_buffer, suffix) =
                if use_primary_as_source {
                    (
                        &compute.tile_id_from_isect_buffer,
                        &compute.compact_gid_from_isect_buffer,
                        &compute.sort_keys_buffer,
                        &compute.sorted_indices_alt_buffer,
                        "dynamic_sort_primary_to_alt",
                    )
                } else {
                    (
                        &compute.sort_keys_buffer,
                        &compute.sorted_indices_alt_buffer,
                        &compute.tile_id_from_isect_buffer,
                        &compute.compact_gid_from_isect_buffer,
                        "dynamic_sort_alt_to_primary",
                    )
                };
            let count_bind_group = self.create_dynamic_sort_count_bind_group(
                ctx,
                label,
                src_keys_buffer,
                &compute.sort_counts_buffer,
                &sort_uniform_buffer,
                &compute.num_intersections_buffer,
                suffix,
            );
            let reduce_bind_group = self.create_dynamic_sort_reduce_bind_group(
                ctx,
                label,
                &compute.sort_counts_buffer,
                &compute.sort_reduced_buffer,
                &sort_uniform_buffer,
                &compute.num_intersections_buffer,
            );
            let reduced_total = compute.sort_reduce_workgroup_count.max(1);
            let reduced_block_count = compaction_block_count(reduced_total as usize) as u32;
            let sort_scan_uniform_buffer =
                Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{label}::sort_scan_uniform_pass_{pass_index}")),
                    size: std::mem::size_of::<gpu_data::ScanUniformBuffer>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            let sort_scan_uniform = gpu_data::ScanUniformBuffer {
                total_selected: reduced_total,
                block_count: reduced_block_count,
                _pad: [0; 2],
            };
            ctx.queue.write_buffer(
                &sort_scan_uniform_buffer,
                0,
                bytemuck::bytes_of(&sort_scan_uniform),
            );
            let scan_blocks_bind_group = self.create_scan_bind_group(
                ctx,
                label,
                &compute.sort_reduced_buffer,
                &compute.sort_scan_offsets_buffer,
                &compute.sort_scan_block_offsets_buffer,
                &sort_scan_uniform_buffer,
            );
            let scan_block_sums_bind_group = self.create_scan_block_sums_bind_group(
                ctx,
                label,
                &compute.sort_scan_block_offsets_buffer,
                &compute.sort_scan_totals_buffer,
                &sort_scan_uniform_buffer,
            );
            let scan_compose_bind_group = self.create_dynamic_sort_scan_compose_bind_group(
                ctx,
                label,
                &compute.sort_scan_offsets_buffer,
                &compute.sort_scan_block_offsets_buffer,
                &compute.sort_reduced_buffer,
                &sort_scan_uniform_buffer,
                suffix,
            );
            let scan_add_bind_group = self.create_dynamic_sort_scan_add_bind_group(
                ctx,
                label,
                &compute.sort_reduced_buffer,
                &compute.sort_counts_buffer,
                &sort_uniform_buffer,
                &compute.num_intersections_buffer,
            );
            let scatter_bind_group = self.create_dynamic_sort_scatter_bind_group(
                ctx,
                label,
                src_keys_buffer,
                src_values_buffer,
                &compute.sort_counts_buffer,
                dst_keys_buffer,
                dst_values_buffer,
                &sort_uniform_buffer,
                &compute.num_intersections_buffer,
                suffix,
            );
            let (sort_scan_blocks_x, sort_scan_blocks_y) = dispatch_grid_1d(reduced_block_count, 1);
            let (sort_scan_compose_x, sort_scan_compose_y) =
                dispatch_grid_1d(reduced_total, SORT_WORKGROUP_SIZE);

            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gaussian_dynamic_sort"),
                    timestamp_writes: None,
                });
            compute_pass.set_pipeline(&pipelines.dynamic_sort_count_pipeline);
            compute_pass.set_bind_group(0, &count_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_count_x, sort_count_y, 1);

            compute_pass.set_pipeline(&pipelines.dynamic_sort_reduce_pipeline);
            compute_pass.set_bind_group(0, &reduce_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_reduce_x, sort_reduce_y, 1);

            compute_pass.set_pipeline(&pipelines.scan_blocks_pipeline);
            compute_pass.set_bind_group(0, &scan_blocks_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_scan_blocks_x, sort_scan_blocks_y, 1);

            compute_pass.set_pipeline(&pipelines.scan_block_sums_pipeline);
            compute_pass.set_bind_group(0, &scan_block_sums_bind_group, &[]);
            compute_pass.dispatch_workgroups(1, 1, 1);

            compute_pass.set_pipeline(&pipelines.dynamic_sort_scan_compose_pipeline);
            compute_pass.set_bind_group(0, &scan_compose_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_scan_compose_x, sort_scan_compose_y, 1);

            compute_pass.set_pipeline(&pipelines.dynamic_sort_scan_add_pipeline);
            compute_pass.set_bind_group(0, &scan_add_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_reduce_x, sort_reduce_y, 1);

            compute_pass.set_pipeline(&pipelines.dynamic_sort_scatter_pipeline);
            compute_pass.set_bind_group(0, &scatter_bind_group, &[]);
            compute_pass.dispatch_workgroups(sort_count_x, sort_count_y, 1);
        }

        if sort_passes % 2 == 1 {
            let bytes = (compute.intersection_capacity * std::mem::size_of::<u32>()) as u64;
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            encoder.get().copy_buffer_to_buffer(
                &compute.sort_keys_buffer,
                0,
                &compute.tile_id_from_isect_buffer,
                0,
                bytes,
            );
            encoder.get().copy_buffer_to_buffer(
                &compute.sorted_indices_alt_buffer,
                0,
                &compute.compact_gid_from_isect_buffer,
                0,
                bytes,
            );
        }

        {
            // Step 5: turn sorted tile intersections into per-tile ranges, raster each tile, then
            // queue a fullscreen composite back into the normal Rerun draw graph.
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            encoder
                .get()
                .clear_buffer(&compute.tile_offsets_buffer, 0, None);
            let tile_offset_elements = (compute.intersection_capacity.max(1)) as u32;
            let (tile_offset_x, tile_offset_y) = dispatch_grid_1d(
                tile_offset_elements,
                TILE_OFFSET_WORKGROUP_SIZE * TILE_OFFSET_CHECKS_PER_ITER,
            );
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gaussian_tile_offsets"),
                    timestamp_writes: None,
                });
            compute_pass.set_pipeline(&pipelines.tile_offsets_pipeline);
            compute_pass.set_bind_group(0, compute.tile_offsets_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(tile_offset_x, tile_offset_y, 1);
        }

        {
            let tile_workgroups = tile_count(tile_bounds).max(1) as u32;
            let (raster_x, raster_y) = dispatch_grid_for_workgroups(tile_workgroups);
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gaussian_rasterize_tiles"),
                    timestamp_writes: None,
                });
            compute_pass.set_pipeline(&pipelines.rasterize_pipeline);
            compute_pass.set_bind_group(0, compute.rasterize_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(raster_x, raster_y, 1);
        }

        PreparedBatch {
            batch: Some(GaussianBatch {
                payload: GaussianBatchPayload::RasterBlit {
                    composite_bind_group: compute.composite_bind_group.clone(),
                },
                farthest_depth,
            }),
            upload_ms: upload_start.elapsed().as_secs_f32() * 1000.0,
            extra_draw_data: None,
            tile_intersections: compute.latest_intersection_count,
            intersection_capacity: compute.intersection_capacity,
            intersection_capacity_saturated: compute.intersection_capacity_saturated,
        }
    }
}
