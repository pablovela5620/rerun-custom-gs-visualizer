use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use re_renderer::external::smallvec::smallvec;
use re_renderer::external::wgpu;
use re_renderer::renderer::{DrawData, DrawDataDrawable, DrawError, DrawInstruction, Renderer};

use crate::math::{
    build_prepared_splat, evaluate_sh_rgb, project_gaussian_to_ndc, sh_degree_from_coeffs,
};
use crate::model::{
    CameraApproximation, REQUESTED_RENDERER_PREFERENCE, RenderControls, RenderGaussianCloud,
    RenderShCoefficients, RendererDiagnostics, RendererPath, RendererPreference,
    SHARED_RENDER_STATE, SortedSplatIndex,
};

const PROJECT_WORKGROUP_SIZE: u32 = 128;
const COMPACTION_WORKGROUP_SIZE: u32 = 256;
const COMPACTION_BLOCK_SIZE: u32 = COMPACTION_WORKGROUP_SIZE * 2;
const MAX_COMPACTION_BLOCKS: usize = 512;
const MAX_COMPACTION_CANDIDATES: usize = COMPACTION_BLOCK_SIZE as usize * MAX_COMPACTION_BLOCKS;
const COMPUTE_PROJECT_STORAGE_BINDINGS: u32 = 10;
const INTERSECTION_CAPACITY_MULTIPLIER: usize = 16;
const SORT_WORKGROUP_SIZE: u32 = 256;
const SORT_ELEMENTS_PER_THREAD: u32 = 4;
const SORT_BLOCK_SIZE: u32 = SORT_WORKGROUP_SIZE * SORT_ELEMENTS_PER_THREAD;
const SORT_BIN_COUNT: u32 = 16;
const TILE_WIDTH: u32 = 16;
#[allow(dead_code)]
const TILE_SIZE: u32 = TILE_WIDTH * TILE_WIDTH;
#[allow(dead_code)]
const TILE_OFFSET_CHECKS_PER_ITER: u32 = 8;
#[allow(dead_code)]
const SORT_PASSES: u32 = 8;
const INVALID_SORTED_INDEX: u32 = u32::MAX;

mod gpu_data {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub struct UniformBuffer {
        pub radius_scale: f32,
        pub opacity_scale: f32,
        pub alpha_discard_threshold: f32,
        pub _pad0: f32,
        pub end_padding: [re_renderer::wgpu_buffer_types::PaddingRow; 15],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    pub struct ProjectUniformBuffer {
        pub view_from_world: [[f32; 4]; 4],
        pub projection_from_view: [[f32; 4]; 4],
        pub camera_world_position: [f32; 4],
        pub viewport_and_near: [f32; 4],
        pub sigma_and_counts: [u32; 4],
        pub _pad: [[u32; 4]; 1],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct SortUniformBuffer {
        pub shift: u32,
        pub total_keys: u32,
        pub _pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct ScanUniformBuffer {
        pub total_selected: u32,
        pub block_count: u32,
        pub _pad: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct MapUniformBuffer {
        pub total_selected: u32,
        pub intersection_capacity: u32,
        pub tile_bounds_x: u32,
        pub tile_bounds_y: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct RasterUniformBuffer {
        pub tile_bounds: [u32; 2],
        pub img_size: [u32; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct DrawIndirectArgs {
        pub vertex_count: u32,
        pub instance_count: u32,
        pub first_vertex: u32,
        pub first_instance: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct TileProjectedSplat {
        pub xy_px: [f32; 2],
        pub conic_xyy_opacity: [f32; 4],
        pub color_rgba: [f32; 4],
        pub tile_bbox_min_max: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct InstanceData {
        pub center_ndc: [f32; 2],
        pub ndc_depth: f32,
        pub radius_ndc: f32,
        pub inv_cov_ndc_xx_xy_yy_pad: [f32; 4],
        pub color_opacity: [f32; 4],
    }

    impl InstanceData {
        pub fn from_prepared(prepared: crate::model::PreparedSplat) -> Self {
            Self {
                center_ndc: prepared.center_ndc.to_array(),
                ndc_depth: prepared.ndc_depth,
                radius_ndc: prepared.radius_ndc,
                inv_cov_ndc_xx_xy_yy_pad: [
                    prepared.inv_cov_ndc_xx_xy_yy[0],
                    prepared.inv_cov_ndc_xx_xy_yy[1],
                    prepared.inv_cov_ndc_xx_xy_yy[2],
                    0.0,
                ],
                color_opacity: [
                    prepared.color_rgb[0],
                    prepared.color_rgb[1],
                    prepared.color_rgb[2],
                    prepared.opacity,
                ],
            }
        }

        pub fn vertex_buffer_layout() -> re_renderer::VertexBufferLayout {
            re_renderer::VertexBufferLayout {
                array_stride: std::mem::size_of::<Self>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: smallvec![
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 8,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 12,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 16,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 32,
                        shader_location: 4,
                    },
                ],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gpu_data::InstanceData;

    #[test]
    fn instance_data_offsets_match_vertex_layout() {
        assert_eq!(std::mem::offset_of!(InstanceData, center_ndc), 0);
        assert_eq!(std::mem::offset_of!(InstanceData, ndc_depth), 8);
        assert_eq!(std::mem::offset_of!(InstanceData, radius_ndc), 12);
        assert_eq!(
            std::mem::offset_of!(InstanceData, inv_cov_ndc_xx_xy_yy_pad),
            16
        );
        assert_eq!(std::mem::offset_of!(InstanceData, color_opacity), 32);
        assert_eq!(std::mem::size_of::<InstanceData>(), 48);
    }

    #[test]
    fn dispatch_grid_tiles_large_1d_workloads() {
        assert_eq!(
            super::dispatch_grid_1d(1, super::PROJECT_WORKGROUP_SIZE),
            (1, 1)
        );
        assert_eq!(
            super::dispatch_grid_1d(
                65_535 * super::PROJECT_WORKGROUP_SIZE,
                super::PROJECT_WORKGROUP_SIZE
            ),
            (65_535, 1)
        );

        let (x, y) = super::dispatch_grid_1d(
            65_536 * super::PROJECT_WORKGROUP_SIZE,
            super::PROJECT_WORKGROUP_SIZE,
        );
        assert!(x <= 65_535);
        assert!(y > 1);
        assert!(x * y >= 65_536);
    }

    #[test]
    fn compaction_limit_covers_default_render_cap() {
        let limit = std::hint::black_box(super::MAX_COMPACTION_CANDIDATES);
        assert!(limit >= crate::model::DEFAULT_MAX_SPLATS_RENDERED);
    }

    #[test]
    fn compaction_block_count_rounds_up() {
        assert_eq!(super::compaction_block_count(1), 1);
        assert_eq!(
            super::compaction_block_count(super::COMPACTION_BLOCK_SIZE as usize),
            1
        );
        assert_eq!(
            super::compaction_block_count(super::COMPACTION_BLOCK_SIZE as usize + 1),
            2
        );
    }

    #[test]
    fn intersection_capacity_scales_with_instance_capacity() {
        assert_eq!(super::intersection_capacity_for_instances(0), 16);
        assert_eq!(super::intersection_capacity_for_instances(1), 16);
        assert_eq!(super::intersection_capacity_for_instances(32), 512);
        assert_eq!(super::intersection_capacity_for_instances(513), 16384);
    }

    #[test]
    fn descending_depth_sort_key_orders_farther_first() {
        let far = super::encode_descending_depth_key(10.0);
        let near = super::encode_descending_depth_key(2.0);
        assert!(far < near);
    }
}

pub struct GaussianRenderer {
    render_bind_group_layout: re_renderer::GpuBindGroupLayoutHandle,
    composite_bind_group_layout: re_renderer::GpuBindGroupLayoutHandle,
    render_pipeline_color: re_renderer::GpuRenderPipelineHandle,
    render_pipeline_composite: re_renderer::GpuRenderPipelineHandle,
    compute_pipelines: Option<ComputePipelines>,
    batch_cache: Mutex<HashMap<String, CachedBatchResources>>,
}

#[allow(dead_code)]
struct ComputePipelines {
    project_forward_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    project_forward_pipeline: wgpu::ComputePipeline,
    project_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    project_pipeline: wgpu::ComputePipeline,
    map_intersections_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    map_intersections_pipeline: wgpu::ComputePipeline,
    sort_count_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    sort_count_pipeline: wgpu::ComputePipeline,
    sort_reduce_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    sort_reduce_pipeline: wgpu::ComputePipeline,
    sort_scan_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    sort_scan_pipeline: wgpu::ComputePipeline,
    sort_scan_add_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    sort_scan_add_pipeline: wgpu::ComputePipeline,
    sort_scatter_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    sort_scatter_pipeline: wgpu::ComputePipeline,
    scan_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    scan_blocks_pipeline: wgpu::ComputePipeline,
    scan_block_sums_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    scan_block_sums_pipeline: wgpu::ComputePipeline,
    scatter_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    scatter_pipeline: wgpu::ComputePipeline,
    dynamic_sort_count_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    dynamic_sort_count_pipeline: wgpu::ComputePipeline,
    dynamic_sort_reduce_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    dynamic_sort_reduce_pipeline: wgpu::ComputePipeline,
    dynamic_sort_scan_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    dynamic_sort_scan_pipeline: wgpu::ComputePipeline,
    dynamic_sort_scan_add_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    dynamic_sort_scan_add_pipeline: wgpu::ComputePipeline,
    dynamic_sort_scatter_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    dynamic_sort_scatter_pipeline: wgpu::ComputePipeline,
    tile_offsets_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    tile_offsets_pipeline: wgpu::ComputePipeline,
    raster_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    raster_pipeline: wgpu::ComputePipeline,
}

#[derive(Clone)]
pub struct GaussianDrawData {
    batches: Vec<GaussianBatch>,
}

#[derive(Clone)]
struct GaussianBatch {
    payload: GaussianBatchPayload,
    farthest_depth: f32,
}

#[derive(Clone)]
enum GaussianBatchPayload {
    Instances {
        render_bind_group: Arc<wgpu::BindGroup>,
        instance_buffer: Arc<wgpu::Buffer>,
        instance_count: u32,
        indirect_draw_buffer: Option<Arc<wgpu::Buffer>>,
    },
    #[allow(dead_code)]
    Composite {
        composite_bind_group: Arc<wgpu::BindGroup>,
    },
}

struct CachedBatchResources {
    render_uniform_buffer: Arc<wgpu::Buffer>,
    render_bind_group: Arc<wgpu::BindGroup>,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_capacity: usize,
    cpu_instances: Vec<gpu_data::InstanceData>,
    compute: Option<CachedComputeResources>,
}

#[allow(dead_code)]
struct CachedComputeResources {
    project_uniform_buffer: Arc<wgpu::Buffer>,
    sort_uniform_buffer: Arc<wgpu::Buffer>,
    scan_uniform_buffer: Arc<wgpu::Buffer>,
    map_uniform_buffer: Arc<wgpu::Buffer>,
    project_forward_bind_group: Arc<wgpu::BindGroup>,
    project_direct_bind_group: Arc<wgpu::BindGroup>,
    project_compact_bind_group: Arc<wgpu::BindGroup>,
    map_intersections_bind_group: Arc<wgpu::BindGroup>,
    tile_count_scan_bind_group: Arc<wgpu::BindGroup>,
    tile_count_scan_block_sums_bind_group: Arc<wgpu::BindGroup>,
    dynamic_sort_count_bind_group_ab: Arc<wgpu::BindGroup>,
    dynamic_sort_count_bind_group_ba: Arc<wgpu::BindGroup>,
    dynamic_sort_reduce_bind_group: Arc<wgpu::BindGroup>,
    dynamic_sort_scan_bind_group: Arc<wgpu::BindGroup>,
    dynamic_sort_scan_add_bind_group: Arc<wgpu::BindGroup>,
    dynamic_sort_scatter_bind_group_ab: Arc<wgpu::BindGroup>,
    dynamic_sort_scatter_bind_group_ba: Arc<wgpu::BindGroup>,
    tile_offsets_bind_group: Arc<wgpu::BindGroup>,
    raster_bind_group: Arc<wgpu::BindGroup>,
    sort_count_bind_group_ab: Arc<wgpu::BindGroup>,
    sort_count_bind_group_ba: Arc<wgpu::BindGroup>,
    sort_reduce_bind_group: Arc<wgpu::BindGroup>,
    sort_scan_bind_group: Arc<wgpu::BindGroup>,
    sort_scan_add_bind_group: Arc<wgpu::BindGroup>,
    sort_scatter_bind_group_ab: Arc<wgpu::BindGroup>,
    sort_scatter_bind_group_ba: Arc<wgpu::BindGroup>,
    scan_bind_group: Arc<wgpu::BindGroup>,
    scan_block_sums_bind_group: Arc<wgpu::BindGroup>,
    scatter_bind_group: Arc<wgpu::BindGroup>,
    means_buffer: Arc<wgpu::Buffer>,
    quats_buffer: Arc<wgpu::Buffer>,
    scales_opacity_buffer: Arc<wgpu::Buffer>,
    colors_buffer: Arc<wgpu::Buffer>,
    sh_coeffs_buffer: Arc<wgpu::Buffer>,
    num_visible_buffer: Arc<wgpu::Buffer>,
    sentinel_sort_keys_buffer: Arc<wgpu::Buffer>,
    sentinel_sorted_indices_buffer: Arc<wgpu::Buffer>,
    sort_keys_buffer: Arc<wgpu::Buffer>,
    sort_keys_alt_buffer: Arc<wgpu::Buffer>,
    index_buffer: Arc<wgpu::Buffer>,
    sorted_indices_alt_buffer: Arc<wgpu::Buffer>,
    sort_counts_buffer: Arc<wgpu::Buffer>,
    sort_reduced_buffer: Arc<wgpu::Buffer>,
    temp_instance_buffer: Arc<wgpu::Buffer>,
    projected_tile_splats_buffer: Arc<wgpu::Buffer>,
    tile_hit_counts_buffer: Arc<wgpu::Buffer>,
    tile_hit_offsets_buffer: Arc<wgpu::Buffer>,
    tile_hit_block_offsets_buffer: Arc<wgpu::Buffer>,
    tile_intersection_count_buffer: Arc<wgpu::Buffer>,
    num_intersections_buffer: Arc<wgpu::Buffer>,
    tile_id_from_isect_buffer: Arc<wgpu::Buffer>,
    compact_gid_from_isect_buffer: Arc<wgpu::Buffer>,
    intersection_count_readback_buffer: Arc<wgpu::Buffer>,
    intersection_count_readback_pending: Arc<AtomicBool>,
    latest_num_intersections: Arc<AtomicU32>,
    visibility_flags_buffer: Arc<wgpu::Buffer>,
    local_offsets_buffer: Arc<wgpu::Buffer>,
    block_offsets_buffer: Arc<wgpu::Buffer>,
    tile_offsets_buffer: Arc<wgpu::Buffer>,
    raster_uniform_buffer: Arc<wgpu::Buffer>,
    raster_texture: Arc<wgpu::Texture>,
    raster_texture_view: Arc<wgpu::TextureView>,
    composite_bind_group: Arc<wgpu::BindGroup>,
    indirect_draw_buffer: Arc<wgpu::Buffer>,
    index_capacity: usize,
    block_capacity: usize,
    intersection_capacity: usize,
    last_num_intersections: u32,
    tile_offset_capacity: usize,
    raster_extent: glam::UVec2,
    sort_workgroup_count: u32,
    sort_reduce_workgroup_count: u32,
    cpu_indices: Vec<u32>,
}

impl DrawData for GaussianDrawData {
    type Renderer = GaussianRenderer;

    fn collect_drawables(
        &self,
        _view_info: &re_renderer::renderer::DrawableCollectionViewInfo,
        collector: &mut re_renderer::DrawableCollector<'_>,
    ) {
        for (index, batch) in self.batches.iter().enumerate() {
            let draw_anything = match &batch.payload {
                GaussianBatchPayload::Instances { instance_count, .. } => *instance_count > 0,
                GaussianBatchPayload::Composite { .. } => true,
            };
            if !draw_anything {
                continue;
            }

            collector.add_drawable(
                re_renderer::DrawPhase::Transparent,
                DrawDataDrawable {
                    distance_sort_key: batch.farthest_depth,
                    draw_data_payload: index as u32,
                },
            );
        }
    }
}

impl GaussianDrawData {
    pub fn new(ctx: &re_renderer::RenderContext) -> Self {
        let _ = ctx.renderer::<GaussianRenderer>();
        Self {
            batches: Vec::new(),
        }
    }

    pub fn uses_compute_projection(&self, ctx: &re_renderer::RenderContext) -> bool {
        ctx.renderer::<GaussianRenderer>().uses_compute_projection()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_batch(
        &mut self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        cloud: &Arc<RenderGaussianCloud>,
        camera: &CameraApproximation,
        visible_indices: &[SortedSplatIndex],
        farthest_depth: f32,
    ) -> f32 {
        let renderer = ctx.renderer::<GaussianRenderer>();
        if visible_indices.is_empty() {
            return 0.0;
        }

        let (batch, upload_ms) = renderer.prepare_batch(
            ctx,
            label,
            controls,
            cloud,
            camera,
            visible_indices,
            farthest_depth,
        );
        self.batches.push(batch);
        upload_ms
    }
}

impl GaussianRenderer {
    fn uses_compute_projection(&self) -> bool {
        self.compute_pipelines.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_batch(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        cloud: &Arc<RenderGaussianCloud>,
        camera: &CameraApproximation,
        visible_indices: &[SortedSplatIndex],
        farthest_depth: f32,
    ) -> (GaussianBatch, f32) {
        if self.compute_pipelines.is_some() {
            return self.prepare_compute_batch(
                ctx,
                label,
                controls,
                cloud,
                camera,
                visible_indices,
                farthest_depth,
            );
        }

        self.prepare_cpu_batch(
            ctx,
            label,
            controls,
            cloud,
            camera,
            visible_indices,
            farthest_depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_compute_batch(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        cloud: &Arc<RenderGaussianCloud>,
        camera: &CameraApproximation,
        visible_indices: &[SortedSplatIndex],
        farthest_depth: f32,
    ) -> (GaussianBatch, f32) {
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

        if resources.instance_capacity < selected_limit {
            self.grow_instance_buffer(ctx, label, resources, selected_limit);
        }
        let compute = resources
            .compute
            .as_mut()
            .expect("compute resources should exist when compute pipelines are enabled");
        compute.last_num_intersections = compute.latest_num_intersections.load(Ordering::Relaxed);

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
        let use_ordered_compaction = can_use_ordered_compaction(selected_limit);
        let block_count = compaction_block_count(selected_limit) as u32;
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
        let tile_bounds = calc_tile_bounds(camera.viewport_size_px);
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

        compute.cpu_indices.clear();
        compute.cpu_indices.reserve(visible_indices.len());
        compute
            .cpu_indices
            .extend(visible_indices.iter().map(|visible| visible.splat_index));
        ctx.queue.write_buffer(
            &compute.index_buffer,
            0,
            bytemuck::cast_slice(compute.cpu_indices.as_slice()),
        );

        let (project_x, project_y) =
            dispatch_grid_1d(selected_limit as u32, PROJECT_WORKGROUP_SIZE);
        {
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });

            compute_pass.set_pipeline(&pipelines.project_pipeline);
            compute_pass.set_bind_group(
                0,
                if use_ordered_compaction {
                    compute.project_compact_bind_group.as_ref()
                } else {
                    compute.project_direct_bind_group.as_ref()
                },
                &[],
            );
            compute_pass.dispatch_workgroups(project_x, project_y, 1);

            if use_ordered_compaction {
                let (scan_x, scan_y) = dispatch_grid_1d(block_count, 1);
                compute_pass.set_pipeline(&pipelines.scan_blocks_pipeline);
                compute_pass.set_bind_group(0, compute.scan_bind_group.as_ref(), &[]);
                compute_pass.dispatch_workgroups(scan_x, scan_y, 1);

                compute_pass.set_pipeline(&pipelines.scan_block_sums_pipeline);
                compute_pass.set_bind_group(0, compute.scan_block_sums_bind_group.as_ref(), &[]);
                compute_pass.dispatch_workgroups(1, 1, 1);

                compute_pass.set_pipeline(&pipelines.scatter_pipeline);
                compute_pass.set_bind_group(0, compute.scatter_bind_group.as_ref(), &[]);
                compute_pass.dispatch_workgroups(project_x, project_y, 1);
            }

            let (tile_scan_x, tile_scan_y) = dispatch_grid_1d(block_count, 1);
            compute_pass.set_pipeline(&pipelines.scan_blocks_pipeline);
            compute_pass.set_bind_group(0, compute.tile_count_scan_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(tile_scan_x, tile_scan_y, 1);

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

            drop(compute_pass);

            if !compute
                .intersection_count_readback_pending
                .swap(true, Ordering::AcqRel)
            {
                let staging_buffer = compute.intersection_count_readback_buffer.clone();
                let callback_buffer = staging_buffer.clone();
                let latest_num_intersections = compute.latest_num_intersections.clone();
                let pending_flag = compute.intersection_count_readback_pending.clone();
                encoder.get().copy_buffer_to_buffer(
                    &compute.tile_intersection_count_buffer,
                    0,
                    &staging_buffer,
                    0,
                    std::mem::size_of::<gpu_data::DrawIndirectArgs>() as u64,
                );
                encoder.get().map_buffer_on_submit(
                    &staging_buffer,
                    wgpu::MapMode::Read,
                    ..,
                    move |result| {
                        if result.is_ok() {
                            let mapped = callback_buffer.slice(..).get_mapped_range();
                            if mapped.len() >= 8 {
                                let count =
                                    u32::from_le_bytes(mapped[4..8].try_into().unwrap_or([0; 4]));
                                latest_num_intersections.store(count, Ordering::Relaxed);
                            }
                            drop(mapped);
                            callback_buffer.unmap();
                        }
                        pending_flag.store(false, Ordering::Release);
                    },
                );
            }
        }

        if compute.last_num_intersections > 0 {
            SHARED_RENDER_STATE.lock().unwrap().stats.tile_intersections +=
                compute.last_num_intersections as usize;
        }

        (
            GaussianBatch {
                payload: GaussianBatchPayload::Instances {
                    render_bind_group: resources.render_bind_group.clone(),
                    instance_buffer: resources.instance_buffer.clone(),
                    instance_count: selected_limit as u32,
                    indirect_draw_buffer: use_ordered_compaction
                        .then(|| compute.indirect_draw_buffer.clone()),
                },
                farthest_depth,
            },
            upload_start.elapsed().as_secs_f32() * 1000.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_cpu_batch(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        cloud: &Arc<RenderGaussianCloud>,
        camera: &CameraApproximation,
        visible_indices: &[SortedSplatIndex],
        farthest_depth: f32,
    ) -> (GaussianBatch, f32) {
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

        (
            GaussianBatch {
                payload: GaussianBatchPayload::Instances {
                    render_bind_group: resources.render_bind_group.clone(),
                    instance_buffer: resources.instance_buffer.clone(),
                    instance_count: resources.cpu_instances.len() as u32,
                    indirect_draw_buffer: None,
                },
                farthest_depth,
            },
            upload_start.elapsed().as_secs_f32() * 1000.0,
        )
    }

    fn create_batch_resources(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        cloud: &Arc<RenderGaussianCloud>,
        initial_capacity: usize,
    ) -> CachedBatchResources {
        let render_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::render_uniform")),
            size: std::mem::size_of::<gpu_data::UniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));

        let render_bind_group_layouts = ctx.gpu_resources.bind_group_layouts.resources();
        let render_bind_group_layout = render_bind_group_layouts
            .get(self.render_bind_group_layout)
            .expect("gaussian render bind-group layout should exist");
        let render_bind_group =
            Arc::new(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{label}::render_bind_group")),
                layout: render_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: render_uniform_buffer.as_entire_binding(),
                }],
            }));

        let instance_capacity = next_capacity(initial_capacity);
        let instance_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::instances"),
            instance_capacity * std::mem::size_of::<gpu_data::InstanceData>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        ));

        let compute = if self.compute_pipelines.is_some() {
            Some(self.create_compute_resources(
                ctx,
                label,
                cloud,
                &instance_buffer,
                instance_capacity,
            ))
        } else {
            None
        };

        CachedBatchResources {
            render_uniform_buffer,
            render_bind_group,
            instance_buffer,
            instance_capacity,
            cpu_instances: Vec::with_capacity(instance_capacity),
            compute,
        }
    }

    fn create_compute_resources(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        cloud: &Arc<RenderGaussianCloud>,
        output_instance_buffer: &Arc<wgpu::Buffer>,
        initial_capacity: usize,
    ) -> CachedComputeResources {
        let project_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::project_uniform")),
            size: std::mem::size_of::<gpu_data::ProjectUniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let sort_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::sort_uniform")),
            size: std::mem::size_of::<gpu_data::SortUniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let scan_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::scan_uniform")),
            size: std::mem::size_of::<gpu_data::ScanUniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let map_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::map_uniform")),
            size: std::mem::size_of::<gpu_data::MapUniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));

        let means_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::means"),
            wgpu::BufferUsages::STORAGE,
            &pack_vec3s(cloud.means_world.iter().copied()),
        ));
        let quats_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::quats"),
            wgpu::BufferUsages::STORAGE,
            &pack_quats(cloud.quats.iter().copied()),
        ));
        let scales_opacity_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::scales_opacity"),
            wgpu::BufferUsages::STORAGE,
            &pack_scales_opacity(cloud),
        ));
        let colors_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::colors"),
            wgpu::BufferUsages::STORAGE,
            &pack_rgb(cloud.colors_dc.iter().copied()),
        ));
        let sh_coeffs_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::sh_coeffs"),
            wgpu::BufferUsages::STORAGE,
            &pack_sh_coefficients(cloud),
        ));

        let index_capacity = next_capacity(cloud.len().max(1));
        let intersection_capacity = intersection_capacity_for_instances(initial_capacity);
        let sort_capacity = index_capacity.max(intersection_capacity);
        let num_visible_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::num_visible"),
            std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let sentinel_sort_keys_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::sentinel_sort_keys"),
            wgpu::BufferUsages::COPY_SRC,
            &vec![u32::MAX; sort_capacity],
        ));
        let sentinel_sorted_indices_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::sentinel_sorted_indices"),
            wgpu::BufferUsages::COPY_SRC,
            &vec![INVALID_SORTED_INDEX; sort_capacity],
        ));
        let sort_keys_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::sort_keys"),
            sort_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        ));
        let sort_keys_alt_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::sort_keys_alt"),
            sort_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let index_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::indices"),
            index_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        ));
        let sorted_indices_alt_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::indices_alt"),
            sort_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let temp_instance_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::temp_instances"),
            initial_capacity * std::mem::size_of::<gpu_data::InstanceData>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let projected_tile_splats_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::projected_tile_splats"),
            initial_capacity * std::mem::size_of::<gpu_data::TileProjectedSplat>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let tile_hit_counts_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::tile_hit_counts"),
            initial_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let tile_hit_offsets_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::tile_hit_offsets"),
            initial_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let tile_id_from_isect_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::tile_id_from_isect"),
            intersection_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let compact_gid_from_isect_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::compact_gid_from_isect"),
            intersection_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let num_intersections_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::num_intersections"),
            std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        ));
        let sort_workgroup_count =
            sort_capacity.saturating_add(SORT_BLOCK_SIZE as usize - 1) / SORT_BLOCK_SIZE as usize;
        let sort_counts_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::sort_counts"),
            sort_workgroup_count.max(1) * SORT_BIN_COUNT as usize * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let sort_reduce_workgroup_count =
            sort_workgroup_count.div_ceil(SORT_BLOCK_SIZE as usize) * SORT_BIN_COUNT as usize;
        let sort_reduced_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::sort_reduced"),
            sort_reduce_workgroup_count.max(1) * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let visibility_flags_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::visibility_flags"),
            initial_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let local_offsets_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::local_offsets"),
            initial_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let block_capacity = next_block_capacity(initial_capacity);
        let block_offsets_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::block_offsets"),
            block_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let tile_hit_block_offsets_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::tile_hit_block_offsets"),
            block_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let tile_offset_capacity = 1usize;
        let tile_offsets_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::tile_offsets"),
            tile_offset_capacity * 2 * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        let raster_uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::raster_uniform")),
            size: std::mem::size_of::<gpu_data::RasterUniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let raster_extent = glam::uvec2(1, 1);
        let (raster_texture_raw, raster_texture_view_raw) =
            create_raster_texture(&ctx.device, &format!("{label}::raster"), raster_extent);
        let raster_texture = Arc::new(raster_texture_raw);
        let raster_texture_view = Arc::new(raster_texture_view_raw);
        let indirect_draw_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::draw_indirect"),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            &[gpu_data::DrawIndirectArgs {
                vertex_count: 6,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }],
        ));
        let tile_intersection_count_buffer = Arc::new(create_filled_buffer(
            &ctx.device,
            &format!("{label}::tile_intersection_count"),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            &[gpu_data::DrawIndirectArgs {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }],
        ));
        let intersection_count_readback_buffer =
            Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}::tile_intersection_readback")),
                size: std::mem::size_of::<gpu_data::DrawIndirectArgs>() as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        let intersection_count_readback_pending = Arc::new(AtomicBool::new(false));
        let latest_num_intersections = Arc::new(AtomicU32::new(0));

        let project_forward_bind_group = Arc::new(self.create_project_forward_bind_group(
            ctx,
            label,
            &means_buffer,
            &quats_buffer,
            &scales_opacity_buffer,
            &index_buffer,
            &sort_keys_buffer,
            &num_visible_buffer,
            &project_uniform_buffer,
        ));
        let project_direct_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &means_buffer,
            &quats_buffer,
            &scales_opacity_buffer,
            &colors_buffer,
            &sh_coeffs_buffer,
            &index_buffer,
            output_instance_buffer,
            &visibility_flags_buffer,
            &project_uniform_buffer,
            &projected_tile_splats_buffer,
            &tile_hit_counts_buffer,
            "project_direct_bind_group",
        ));
        let project_compact_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &means_buffer,
            &quats_buffer,
            &scales_opacity_buffer,
            &colors_buffer,
            &sh_coeffs_buffer,
            &index_buffer,
            &temp_instance_buffer,
            &visibility_flags_buffer,
            &project_uniform_buffer,
            &projected_tile_splats_buffer,
            &tile_hit_counts_buffer,
            "project_compact_bind_group",
        ));
        let map_intersections_bind_group = Arc::new(self.create_map_intersections_bind_group(
            ctx,
            label,
            &projected_tile_splats_buffer,
            &tile_hit_offsets_buffer,
            &tile_hit_counts_buffer,
            &tile_id_from_isect_buffer,
            &compact_gid_from_isect_buffer,
            &map_uniform_buffer,
        ));
        let sort_count_bind_group_ab = Arc::new(self.create_sort_count_bind_group(
            ctx,
            label,
            &sort_keys_buffer,
            &sort_counts_buffer,
            &sort_uniform_buffer,
            "sort_count_bind_group_ab",
        ));
        let sort_count_bind_group_ba = Arc::new(self.create_sort_count_bind_group(
            ctx,
            label,
            &sort_keys_alt_buffer,
            &sort_counts_buffer,
            &sort_uniform_buffer,
            "sort_count_bind_group_ba",
        ));
        let sort_reduce_bind_group = Arc::new(self.create_sort_reduce_bind_group(
            ctx,
            label,
            &sort_counts_buffer,
            &sort_reduced_buffer,
            &sort_uniform_buffer,
        ));
        let sort_scan_bind_group = Arc::new(self.create_sort_scan_bind_group(
            ctx,
            label,
            &sort_reduced_buffer,
            &sort_uniform_buffer,
        ));
        let sort_scan_add_bind_group = Arc::new(self.create_sort_scan_add_bind_group(
            ctx,
            label,
            &sort_reduced_buffer,
            &sort_counts_buffer,
            &sort_uniform_buffer,
        ));
        let sort_scatter_bind_group_ab = Arc::new(self.create_sort_scatter_bind_group(
            ctx,
            label,
            &sort_keys_buffer,
            &index_buffer,
            &sort_counts_buffer,
            &sort_keys_alt_buffer,
            &sorted_indices_alt_buffer,
            &sort_uniform_buffer,
            "sort_scatter_bind_group_ab",
        ));
        let sort_scatter_bind_group_ba = Arc::new(self.create_sort_scatter_bind_group(
            ctx,
            label,
            &sort_keys_alt_buffer,
            &sorted_indices_alt_buffer,
            &sort_counts_buffer,
            &sort_keys_buffer,
            &index_buffer,
            &sort_uniform_buffer,
            "sort_scatter_bind_group_ba",
        ));
        let scan_bind_group = Arc::new(self.create_scan_bind_group(
            ctx,
            label,
            &visibility_flags_buffer,
            &local_offsets_buffer,
            &block_offsets_buffer,
            &scan_uniform_buffer,
        ));
        let scan_block_sums_bind_group = Arc::new(self.create_scan_block_sums_bind_group(
            ctx,
            label,
            &block_offsets_buffer,
            &indirect_draw_buffer,
            &scan_uniform_buffer,
        ));
        let tile_count_scan_bind_group = Arc::new(self.create_scan_bind_group(
            ctx,
            label,
            &tile_hit_counts_buffer,
            &tile_hit_offsets_buffer,
            &tile_hit_block_offsets_buffer,
            &scan_uniform_buffer,
        ));
        let tile_count_scan_block_sums_bind_group =
            Arc::new(self.create_scan_block_sums_bind_group(
                ctx,
                label,
                &tile_hit_block_offsets_buffer,
                &tile_intersection_count_buffer,
                &scan_uniform_buffer,
            ));
        let dynamic_sort_count_bind_group_ab = Arc::new(self.create_dynamic_sort_count_bind_group(
            ctx,
            label,
            &tile_id_from_isect_buffer,
            &sort_counts_buffer,
            &sort_uniform_buffer,
            &num_intersections_buffer,
            "dynamic_sort_count_bind_group_ab",
        ));
        let dynamic_sort_count_bind_group_ba = Arc::new(self.create_dynamic_sort_count_bind_group(
            ctx,
            label,
            &sort_keys_buffer,
            &sort_counts_buffer,
            &sort_uniform_buffer,
            &num_intersections_buffer,
            "dynamic_sort_count_bind_group_ba",
        ));
        let dynamic_sort_reduce_bind_group = Arc::new(self.create_dynamic_sort_reduce_bind_group(
            ctx,
            label,
            &sort_counts_buffer,
            &sort_reduced_buffer,
            &sort_uniform_buffer,
            &num_intersections_buffer,
        ));
        let dynamic_sort_scan_bind_group = Arc::new(self.create_dynamic_sort_scan_bind_group(
            ctx,
            label,
            &sort_reduced_buffer,
            &sort_uniform_buffer,
            &num_intersections_buffer,
        ));
        let dynamic_sort_scan_add_bind_group =
            Arc::new(self.create_dynamic_sort_scan_add_bind_group(
                ctx,
                label,
                &sort_reduced_buffer,
                &sort_counts_buffer,
                &sort_uniform_buffer,
                &num_intersections_buffer,
            ));
        let dynamic_sort_scatter_bind_group_ab =
            Arc::new(self.create_dynamic_sort_scatter_bind_group(
                ctx,
                label,
                &tile_id_from_isect_buffer,
                &compact_gid_from_isect_buffer,
                &sort_counts_buffer,
                &sort_keys_buffer,
                &sorted_indices_alt_buffer,
                &sort_uniform_buffer,
                &num_intersections_buffer,
                "dynamic_sort_scatter_bind_group_ab",
            ));
        let dynamic_sort_scatter_bind_group_ba =
            Arc::new(self.create_dynamic_sort_scatter_bind_group(
                ctx,
                label,
                &sort_keys_buffer,
                &sorted_indices_alt_buffer,
                &sort_counts_buffer,
                &tile_id_from_isect_buffer,
                &compact_gid_from_isect_buffer,
                &sort_uniform_buffer,
                &num_intersections_buffer,
                "dynamic_sort_scatter_bind_group_ba",
            ));
        let tile_offsets_bind_group = Arc::new(self.create_tile_offsets_bind_group(
            ctx,
            label,
            &tile_id_from_isect_buffer,
            &tile_offsets_buffer,
            &num_intersections_buffer,
        ));
        let raster_bind_group = Arc::new(self.create_raster_bind_group(
            ctx,
            label,
            &compact_gid_from_isect_buffer,
            &tile_offsets_buffer,
            &projected_tile_splats_buffer,
            &raster_texture_view,
            &raster_uniform_buffer,
        ));
        let composite_bind_group =
            Arc::new(self.create_composite_bind_group(ctx, label, &raster_texture_view));
        let scatter_bind_group = Arc::new(self.create_scatter_bind_group(
            ctx,
            label,
            &temp_instance_buffer,
            &visibility_flags_buffer,
            &local_offsets_buffer,
            &block_offsets_buffer,
            output_instance_buffer,
            &scan_uniform_buffer,
        ));

        CachedComputeResources {
            project_uniform_buffer,
            sort_uniform_buffer,
            scan_uniform_buffer,
            map_uniform_buffer,
            project_forward_bind_group,
            project_direct_bind_group,
            project_compact_bind_group,
            map_intersections_bind_group,
            tile_count_scan_bind_group,
            tile_count_scan_block_sums_bind_group,
            dynamic_sort_count_bind_group_ab,
            dynamic_sort_count_bind_group_ba,
            dynamic_sort_reduce_bind_group,
            dynamic_sort_scan_bind_group,
            dynamic_sort_scan_add_bind_group,
            dynamic_sort_scatter_bind_group_ab,
            dynamic_sort_scatter_bind_group_ba,
            tile_offsets_bind_group,
            raster_bind_group,
            sort_count_bind_group_ab,
            sort_count_bind_group_ba,
            sort_reduce_bind_group,
            sort_scan_bind_group,
            sort_scan_add_bind_group,
            sort_scatter_bind_group_ab,
            sort_scatter_bind_group_ba,
            scan_bind_group,
            scan_block_sums_bind_group,
            scatter_bind_group,
            means_buffer,
            quats_buffer,
            scales_opacity_buffer,
            colors_buffer,
            sh_coeffs_buffer,
            num_visible_buffer,
            sentinel_sort_keys_buffer,
            sentinel_sorted_indices_buffer,
            sort_keys_buffer,
            sort_keys_alt_buffer,
            index_buffer,
            sorted_indices_alt_buffer,
            sort_counts_buffer,
            sort_reduced_buffer,
            temp_instance_buffer,
            projected_tile_splats_buffer,
            tile_hit_counts_buffer,
            tile_hit_offsets_buffer,
            tile_hit_block_offsets_buffer,
            tile_intersection_count_buffer,
            num_intersections_buffer,
            tile_id_from_isect_buffer,
            compact_gid_from_isect_buffer,
            intersection_count_readback_buffer,
            intersection_count_readback_pending,
            latest_num_intersections,
            visibility_flags_buffer,
            local_offsets_buffer,
            block_offsets_buffer,
            tile_offsets_buffer,
            raster_uniform_buffer,
            raster_texture,
            raster_texture_view,
            composite_bind_group,
            indirect_draw_buffer,
            index_capacity,
            block_capacity,
            intersection_capacity,
            last_num_intersections: 0,
            tile_offset_capacity,
            raster_extent,
            sort_workgroup_count: sort_workgroup_count.max(1) as u32,
            sort_reduce_workgroup_count: sort_reduce_workgroup_count.max(1) as u32,
            cpu_indices: Vec::with_capacity(index_capacity),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_project_forward_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        means_buffer: &Arc<wgpu::Buffer>,
        quats_buffer: &Arc<wgpu::Buffer>,
        scales_opacity_buffer: &Arc<wgpu::Buffer>,
        sorted_indices_buffer: &Arc<wgpu::Buffer>,
        depth_keys_buffer: &Arc<wgpu::Buffer>,
        num_visible_buffer: &Arc<wgpu::Buffer>,
        project_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::project_forward_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .project_forward_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(0, means_buffer),
                storage_buffer_entry(1, quats_buffer),
                storage_buffer_entry(2, scales_opacity_buffer),
                storage_buffer_entry(3, sorted_indices_buffer),
                storage_buffer_entry(4, depth_keys_buffer),
                storage_buffer_entry(5, num_visible_buffer),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: project_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_project_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        means_buffer: &Arc<wgpu::Buffer>,
        quats_buffer: &Arc<wgpu::Buffer>,
        scales_opacity_buffer: &Arc<wgpu::Buffer>,
        colors_buffer: &Arc<wgpu::Buffer>,
        sh_coeffs_buffer: &Arc<wgpu::Buffer>,
        index_buffer: &Arc<wgpu::Buffer>,
        output_instance_buffer: &Arc<wgpu::Buffer>,
        visibility_flags_buffer: &Arc<wgpu::Buffer>,
        project_uniform_buffer: &Arc<wgpu::Buffer>,
        projected_tile_splats_buffer: &Arc<wgpu::Buffer>,
        tile_hit_counts_buffer: &Arc<wgpu::Buffer>,
        label_suffix: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::{label_suffix}")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .project_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(0, means_buffer),
                storage_buffer_entry(1, quats_buffer),
                storage_buffer_entry(2, scales_opacity_buffer),
                storage_buffer_entry(3, colors_buffer),
                storage_buffer_entry(4, sh_coeffs_buffer),
                storage_buffer_entry(5, index_buffer),
                storage_buffer_entry(6, output_instance_buffer),
                storage_buffer_entry(7, visibility_flags_buffer),
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: project_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(9, projected_tile_splats_buffer),
                storage_buffer_entry(10, tile_hit_counts_buffer),
            ],
        })
    }

    fn create_sort_count_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        src_keys_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        suffix: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::{suffix}")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .sort_count_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, src_keys_buffer),
                storage_buffer_entry(2, counts_buffer),
            ],
        })
    }

    fn create_sort_reduce_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        counts_buffer: &Arc<wgpu::Buffer>,
        reduced_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::sort_reduce_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .sort_reduce_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, counts_buffer),
                storage_buffer_entry(2, reduced_buffer),
            ],
        })
    }

    fn create_sort_scan_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        reduced_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::sort_scan_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .sort_scan_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, reduced_buffer),
            ],
        })
    }

    fn create_sort_scan_add_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        reduced_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::sort_scan_add_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .sort_scan_add_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, reduced_buffer),
                storage_buffer_entry(2, counts_buffer),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_sort_scatter_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        src_keys_buffer: &Arc<wgpu::Buffer>,
        src_values_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        out_keys_buffer: &Arc<wgpu::Buffer>,
        out_values_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        suffix: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::{suffix}")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .sort_scatter_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, src_keys_buffer),
                storage_buffer_entry(2, src_values_buffer),
                storage_buffer_entry(3, counts_buffer),
                storage_buffer_entry(4, out_keys_buffer),
                storage_buffer_entry(5, out_values_buffer),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_dynamic_sort_count_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        src_keys_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
        suffix: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::{suffix}")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .dynamic_sort_count_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, src_keys_buffer),
                storage_buffer_entry(2, counts_buffer),
                storage_buffer_entry(6, total_keys_buffer),
            ],
        })
    }

    fn create_dynamic_sort_reduce_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        counts_buffer: &Arc<wgpu::Buffer>,
        reduced_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::dynamic_sort_reduce_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .dynamic_sort_reduce_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, counts_buffer),
                storage_buffer_entry(2, reduced_buffer),
                storage_buffer_entry(6, total_keys_buffer),
            ],
        })
    }

    fn create_dynamic_sort_scan_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        reduced_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::dynamic_sort_scan_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .dynamic_sort_scan_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, reduced_buffer),
                storage_buffer_entry(6, total_keys_buffer),
            ],
        })
    }

    fn create_dynamic_sort_scan_add_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        reduced_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::dynamic_sort_scan_add_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .dynamic_sort_scan_add_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, reduced_buffer),
                storage_buffer_entry(2, counts_buffer),
                storage_buffer_entry(6, total_keys_buffer),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_dynamic_sort_scatter_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        src_keys_buffer: &Arc<wgpu::Buffer>,
        src_values_buffer: &Arc<wgpu::Buffer>,
        counts_buffer: &Arc<wgpu::Buffer>,
        out_keys_buffer: &Arc<wgpu::Buffer>,
        out_values_buffer: &Arc<wgpu::Buffer>,
        sort_uniform_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
        suffix: &str,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::{suffix}")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .dynamic_sort_scatter_bind_group_layout
                .as_ref(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sort_uniform_buffer.as_entire_binding(),
                },
                storage_buffer_entry(1, src_keys_buffer),
                storage_buffer_entry(2, src_values_buffer),
                storage_buffer_entry(3, counts_buffer),
                storage_buffer_entry(4, out_keys_buffer),
                storage_buffer_entry(5, out_values_buffer),
                storage_buffer_entry(6, total_keys_buffer),
            ],
        })
    }

    fn create_tile_offsets_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        sorted_tile_ids_buffer: &Arc<wgpu::Buffer>,
        tile_offsets_buffer: &Arc<wgpu::Buffer>,
        total_keys_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::tile_offsets_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .tile_offsets_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(0, sorted_tile_ids_buffer),
                storage_buffer_entry(1, tile_offsets_buffer),
                storage_buffer_entry(2, total_keys_buffer),
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_raster_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        compact_gid_from_isect_buffer: &Arc<wgpu::Buffer>,
        tile_offsets_buffer: &Arc<wgpu::Buffer>,
        projected_tile_splats_buffer: &Arc<wgpu::Buffer>,
        raster_texture_view: &Arc<wgpu::TextureView>,
        raster_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::raster_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .raster_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(0, compact_gid_from_isect_buffer),
                storage_buffer_entry(1, tile_offsets_buffer),
                storage_buffer_entry(2, projected_tile_splats_buffer),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(raster_texture_view.as_ref()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: raster_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn create_composite_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        raster_texture_view: &Arc<wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let layouts = ctx.gpu_resources.bind_group_layouts.resources();
        let layout = layouts
            .get(self.composite_bind_group_layout)
            .expect("gaussian composite bind-group layout should exist");
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::composite_bind_group")),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(raster_texture_view.as_ref()),
            }],
        })
    }

    fn create_scan_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        visibility_flags_buffer: &Arc<wgpu::Buffer>,
        local_offsets_buffer: &Arc<wgpu::Buffer>,
        block_offsets_buffer: &Arc<wgpu::Buffer>,
        scan_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::scan_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .scan_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(16, visibility_flags_buffer),
                storage_buffer_entry(17, local_offsets_buffer),
                storage_buffer_entry(18, block_offsets_buffer),
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: scan_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_map_intersections_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        projected_tile_splats_buffer: &Arc<wgpu::Buffer>,
        tile_hit_offsets_buffer: &Arc<wgpu::Buffer>,
        tile_hit_counts_buffer: &Arc<wgpu::Buffer>,
        tile_id_from_isect_buffer: &Arc<wgpu::Buffer>,
        compact_gid_from_isect_buffer: &Arc<wgpu::Buffer>,
        map_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::map_intersections_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .map_intersections_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(0, projected_tile_splats_buffer),
                storage_buffer_entry(1, tile_hit_offsets_buffer),
                storage_buffer_entry(2, tile_hit_counts_buffer),
                storage_buffer_entry(3, tile_id_from_isect_buffer),
                storage_buffer_entry(4, compact_gid_from_isect_buffer),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: map_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn create_scan_block_sums_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        block_offsets_buffer: &Arc<wgpu::Buffer>,
        indirect_draw_buffer: &Arc<wgpu::Buffer>,
        scan_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::scan_block_sums_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .scan_block_sums_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(24, block_offsets_buffer),
                storage_buffer_entry(25, indirect_draw_buffer),
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: scan_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_scatter_bind_group(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        temp_instance_buffer: &Arc<wgpu::Buffer>,
        visibility_flags_buffer: &Arc<wgpu::Buffer>,
        local_offsets_buffer: &Arc<wgpu::Buffer>,
        block_offsets_buffer: &Arc<wgpu::Buffer>,
        output_instance_buffer: &Arc<wgpu::Buffer>,
        scan_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::scatter_bind_group")),
            layout: self
                .compute_pipelines
                .as_ref()
                .expect("compute pipelines should exist")
                .scatter_bind_group_layout
                .as_ref(),
            entries: &[
                storage_buffer_entry(32, temp_instance_buffer),
                storage_buffer_entry(33, visibility_flags_buffer),
                storage_buffer_entry(34, local_offsets_buffer),
                storage_buffer_entry(35, block_offsets_buffer),
                storage_buffer_entry(36, output_instance_buffer),
                wgpu::BindGroupEntry {
                    binding: 37,
                    resource: scan_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn refresh_compute_bind_groups(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        compute: &mut CachedComputeResources,
        output_instance_buffer: &Arc<wgpu::Buffer>,
    ) {
        compute.project_forward_bind_group = Arc::new(self.create_project_forward_bind_group(
            ctx,
            label,
            &compute.means_buffer,
            &compute.quats_buffer,
            &compute.scales_opacity_buffer,
            &compute.index_buffer,
            &compute.sort_keys_buffer,
            &compute.num_visible_buffer,
            &compute.project_uniform_buffer,
        ));
        compute.project_direct_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &compute.means_buffer,
            &compute.quats_buffer,
            &compute.scales_opacity_buffer,
            &compute.colors_buffer,
            &compute.sh_coeffs_buffer,
            &compute.index_buffer,
            output_instance_buffer,
            &compute.visibility_flags_buffer,
            &compute.project_uniform_buffer,
            &compute.projected_tile_splats_buffer,
            &compute.tile_hit_counts_buffer,
            "project_direct_bind_group",
        ));
        compute.project_compact_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &compute.means_buffer,
            &compute.quats_buffer,
            &compute.scales_opacity_buffer,
            &compute.colors_buffer,
            &compute.sh_coeffs_buffer,
            &compute.index_buffer,
            &compute.temp_instance_buffer,
            &compute.visibility_flags_buffer,
            &compute.project_uniform_buffer,
            &compute.projected_tile_splats_buffer,
            &compute.tile_hit_counts_buffer,
            "project_compact_bind_group",
        ));
        compute.map_intersections_bind_group = Arc::new(self.create_map_intersections_bind_group(
            ctx,
            label,
            &compute.projected_tile_splats_buffer,
            &compute.tile_hit_offsets_buffer,
            &compute.tile_hit_counts_buffer,
            &compute.tile_id_from_isect_buffer,
            &compute.compact_gid_from_isect_buffer,
            &compute.map_uniform_buffer,
        ));
        compute.scan_bind_group = Arc::new(self.create_scan_bind_group(
            ctx,
            label,
            &compute.visibility_flags_buffer,
            &compute.local_offsets_buffer,
            &compute.block_offsets_buffer,
            &compute.scan_uniform_buffer,
        ));
        compute.scan_block_sums_bind_group = Arc::new(self.create_scan_block_sums_bind_group(
            ctx,
            label,
            &compute.block_offsets_buffer,
            &compute.indirect_draw_buffer,
            &compute.scan_uniform_buffer,
        ));
        compute.tile_count_scan_bind_group = Arc::new(self.create_scan_bind_group(
            ctx,
            label,
            &compute.tile_hit_counts_buffer,
            &compute.tile_hit_offsets_buffer,
            &compute.tile_hit_block_offsets_buffer,
            &compute.scan_uniform_buffer,
        ));
        compute.tile_count_scan_block_sums_bind_group =
            Arc::new(self.create_scan_block_sums_bind_group(
                ctx,
                label,
                &compute.tile_hit_block_offsets_buffer,
                &compute.tile_intersection_count_buffer,
                &compute.scan_uniform_buffer,
            ));
        compute.dynamic_sort_count_bind_group_ab =
            Arc::new(self.create_dynamic_sort_count_bind_group(
                ctx,
                label,
                &compute.tile_id_from_isect_buffer,
                &compute.sort_counts_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
                "dynamic_sort_count_bind_group_ab",
            ));
        compute.dynamic_sort_count_bind_group_ba =
            Arc::new(self.create_dynamic_sort_count_bind_group(
                ctx,
                label,
                &compute.sort_keys_buffer,
                &compute.sort_counts_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
                "dynamic_sort_count_bind_group_ba",
            ));
        compute.dynamic_sort_reduce_bind_group =
            Arc::new(self.create_dynamic_sort_reduce_bind_group(
                ctx,
                label,
                &compute.sort_counts_buffer,
                &compute.sort_reduced_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
            ));
        compute.dynamic_sort_scan_bind_group = Arc::new(self.create_dynamic_sort_scan_bind_group(
            ctx,
            label,
            &compute.sort_reduced_buffer,
            &compute.sort_uniform_buffer,
            &compute.num_intersections_buffer,
        ));
        compute.dynamic_sort_scan_add_bind_group =
            Arc::new(self.create_dynamic_sort_scan_add_bind_group(
                ctx,
                label,
                &compute.sort_reduced_buffer,
                &compute.sort_counts_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
            ));
        compute.dynamic_sort_scatter_bind_group_ab =
            Arc::new(self.create_dynamic_sort_scatter_bind_group(
                ctx,
                label,
                &compute.tile_id_from_isect_buffer,
                &compute.compact_gid_from_isect_buffer,
                &compute.sort_counts_buffer,
                &compute.sort_keys_buffer,
                &compute.sorted_indices_alt_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
                "dynamic_sort_scatter_bind_group_ab",
            ));
        compute.dynamic_sort_scatter_bind_group_ba =
            Arc::new(self.create_dynamic_sort_scatter_bind_group(
                ctx,
                label,
                &compute.sort_keys_buffer,
                &compute.sorted_indices_alt_buffer,
                &compute.sort_counts_buffer,
                &compute.tile_id_from_isect_buffer,
                &compute.compact_gid_from_isect_buffer,
                &compute.sort_uniform_buffer,
                &compute.num_intersections_buffer,
                "dynamic_sort_scatter_bind_group_ba",
            ));
        compute.tile_offsets_bind_group = Arc::new(self.create_tile_offsets_bind_group(
            ctx,
            label,
            &compute.tile_id_from_isect_buffer,
            &compute.tile_offsets_buffer,
            &compute.num_intersections_buffer,
        ));
        compute.raster_bind_group = Arc::new(self.create_raster_bind_group(
            ctx,
            label,
            &compute.compact_gid_from_isect_buffer,
            &compute.tile_offsets_buffer,
            &compute.projected_tile_splats_buffer,
            &compute.raster_texture_view,
            &compute.raster_uniform_buffer,
        ));
        compute.composite_bind_group =
            Arc::new(self.create_composite_bind_group(ctx, label, &compute.raster_texture_view));
        compute.sort_count_bind_group_ab = Arc::new(self.create_sort_count_bind_group(
            ctx,
            label,
            &compute.sort_keys_buffer,
            &compute.sort_counts_buffer,
            &compute.sort_uniform_buffer,
            "sort_count_bind_group_ab",
        ));
        compute.sort_count_bind_group_ba = Arc::new(self.create_sort_count_bind_group(
            ctx,
            label,
            &compute.sort_keys_alt_buffer,
            &compute.sort_counts_buffer,
            &compute.sort_uniform_buffer,
            "sort_count_bind_group_ba",
        ));
        compute.sort_reduce_bind_group = Arc::new(self.create_sort_reduce_bind_group(
            ctx,
            label,
            &compute.sort_counts_buffer,
            &compute.sort_reduced_buffer,
            &compute.sort_uniform_buffer,
        ));
        compute.sort_scan_bind_group = Arc::new(self.create_sort_scan_bind_group(
            ctx,
            label,
            &compute.sort_reduced_buffer,
            &compute.sort_uniform_buffer,
        ));
        compute.sort_scan_add_bind_group = Arc::new(self.create_sort_scan_add_bind_group(
            ctx,
            label,
            &compute.sort_reduced_buffer,
            &compute.sort_counts_buffer,
            &compute.sort_uniform_buffer,
        ));
        compute.sort_scatter_bind_group_ab = Arc::new(self.create_sort_scatter_bind_group(
            ctx,
            label,
            &compute.sort_keys_buffer,
            &compute.index_buffer,
            &compute.sort_counts_buffer,
            &compute.sort_keys_alt_buffer,
            &compute.sorted_indices_alt_buffer,
            &compute.sort_uniform_buffer,
            "sort_scatter_bind_group_ab",
        ));
        compute.sort_scatter_bind_group_ba = Arc::new(self.create_sort_scatter_bind_group(
            ctx,
            label,
            &compute.sort_keys_alt_buffer,
            &compute.sorted_indices_alt_buffer,
            &compute.sort_counts_buffer,
            &compute.sort_keys_buffer,
            &compute.index_buffer,
            &compute.sort_uniform_buffer,
            "sort_scatter_bind_group_ba",
        ));
        compute.scatter_bind_group = Arc::new(self.create_scatter_bind_group(
            ctx,
            label,
            &compute.temp_instance_buffer,
            &compute.visibility_flags_buffer,
            &compute.local_offsets_buffer,
            &compute.block_offsets_buffer,
            output_instance_buffer,
            &compute.scan_uniform_buffer,
        ));
    }

    #[allow(dead_code)]
    fn ensure_tile_raster_resources(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        compute: &mut CachedComputeResources,
        output_instance_buffer: &Arc<wgpu::Buffer>,
        viewport_size_px: glam::Vec2,
    ) {
        let tile_bounds = calc_tile_bounds(viewport_size_px);
        let required_tile_offset_capacity = tile_count(tile_bounds).max(1);
        let raster_extent = calc_raster_extent(viewport_size_px);

        let mut changed = false;
        if required_tile_offset_capacity > compute.tile_offset_capacity {
            compute.tile_offset_capacity = required_tile_offset_capacity;
            compute.tile_offsets_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::tile_offsets"),
                compute.tile_offset_capacity * 2 * std::mem::size_of::<u32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            changed = true;
        }

        if compute.raster_extent != raster_extent {
            compute.raster_extent = raster_extent;
            let (texture, view) =
                create_raster_texture(&ctx.device, &format!("{label}::raster"), raster_extent);
            compute.raster_texture = Arc::new(texture);
            compute.raster_texture_view = Arc::new(view);
            changed = true;
        }

        if changed {
            self.refresh_compute_bind_groups(ctx, label, compute, output_instance_buffer);
        }

        let raster_uniform = gpu_data::RasterUniformBuffer {
            tile_bounds: tile_bounds.to_array(),
            img_size: raster_extent.to_array(),
        };
        ctx.queue.write_buffer(
            &compute.raster_uniform_buffer,
            0,
            bytemuck::bytes_of(&raster_uniform),
        );
    }

    fn grow_instance_buffer(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        resources: &mut CachedBatchResources,
        required_capacity: usize,
    ) {
        resources.instance_capacity = next_capacity(required_capacity);
        resources.instance_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::instances"),
            resources.instance_capacity * std::mem::size_of::<gpu_data::InstanceData>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        ));
        resources.cpu_instances.reserve(
            resources
                .instance_capacity
                .saturating_sub(resources.cpu_instances.capacity()),
        );
        if let Some(compute) = resources.compute.as_mut() {
            compute.temp_instance_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::temp_instances"),
                resources.instance_capacity * std::mem::size_of::<gpu_data::InstanceData>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            compute.projected_tile_splats_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::projected_tile_splats"),
                resources.instance_capacity * std::mem::size_of::<gpu_data::TileProjectedSplat>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            compute.tile_hit_counts_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::tile_hit_counts"),
                resources.instance_capacity * std::mem::size_of::<u32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            compute.tile_hit_offsets_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::tile_hit_offsets"),
                resources.instance_capacity * std::mem::size_of::<u32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            let required_intersection_capacity =
                intersection_capacity_for_instances(resources.instance_capacity);
            if required_intersection_capacity > compute.intersection_capacity {
                compute.intersection_capacity = required_intersection_capacity;
                compute.tile_id_from_isect_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::tile_id_from_isect"),
                    compute.intersection_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                compute.compact_gid_from_isect_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::compact_gid_from_isect"),
                    compute.intersection_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                compute.sentinel_sort_keys_buffer = Arc::new(create_filled_buffer(
                    &ctx.device,
                    &format!("{label}::sentinel_sort_keys"),
                    wgpu::BufferUsages::COPY_SRC,
                    &vec![u32::MAX; compute.intersection_capacity],
                ));
                compute.sentinel_sorted_indices_buffer = Arc::new(create_filled_buffer(
                    &ctx.device,
                    &format!("{label}::sentinel_sorted_indices"),
                    wgpu::BufferUsages::COPY_SRC,
                    &vec![INVALID_SORTED_INDEX; compute.intersection_capacity],
                ));
                compute.sort_keys_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::sort_keys"),
                    compute.intersection_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                ));
                compute.sort_keys_alt_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::sort_keys_alt"),
                    compute.intersection_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                compute.sorted_indices_alt_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::indices_alt"),
                    compute.intersection_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                let sort_workgroup_count = compute
                    .intersection_capacity
                    .saturating_add(SORT_BLOCK_SIZE as usize - 1)
                    / SORT_BLOCK_SIZE as usize;
                compute.sort_workgroup_count = sort_workgroup_count.max(1) as u32;
                let sort_reduce_workgroup_count = sort_workgroup_count
                    .div_ceil(SORT_BLOCK_SIZE as usize)
                    * SORT_BIN_COUNT as usize;
                compute.sort_reduce_workgroup_count = sort_reduce_workgroup_count.max(1) as u32;
                compute.sort_counts_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::sort_counts"),
                    sort_workgroup_count.max(1)
                        * SORT_BIN_COUNT as usize
                        * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                compute.sort_reduced_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::sort_reduced"),
                    sort_reduce_workgroup_count.max(1) * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
            }
            compute.visibility_flags_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::visibility_flags"),
                resources.instance_capacity * std::mem::size_of::<u32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            compute.local_offsets_buffer = Arc::new(create_sized_buffer(
                &ctx.device,
                &format!("{label}::local_offsets"),
                resources.instance_capacity * std::mem::size_of::<u32>(),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            ));
            let required_block_capacity = next_block_capacity(resources.instance_capacity);
            if required_block_capacity > compute.block_capacity {
                compute.block_capacity = required_block_capacity;
                compute.block_offsets_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::block_offsets"),
                    compute.block_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
                compute.tile_hit_block_offsets_buffer = Arc::new(create_sized_buffer(
                    &ctx.device,
                    &format!("{label}::tile_hit_block_offsets"),
                    compute.block_capacity * std::mem::size_of::<u32>(),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ));
            }
            self.refresh_compute_bind_groups(ctx, label, compute, &resources.instance_buffer);
        }
    }
}

impl Renderer for GaussianRenderer {
    type RendererDrawData = GaussianDrawData;

    fn create_renderer(ctx: &re_renderer::RenderContext) -> Self {
        register_embedded_shaders();

        let shader_module = ctx.gpu_resources.shader_modules.get_or_create(
            ctx,
            &re_renderer::ShaderModuleDesc {
                label: "gaussian_splat".into(),
                source: "shader/gaussian_splat.wgsl".into(),
                extra_workaround_replacements: Vec::new(),
            },
        );
        let composite_shader_module = ctx.gpu_resources.shader_modules.get_or_create(
            ctx,
            &re_renderer::ShaderModuleDesc {
                label: "gaussian_composite".into(),
                source: "shader/gaussian_composite.wgsl".into(),
                extra_workaround_replacements: Vec::new(),
            },
        );

        let render_bind_group_layout = ctx.gpu_resources.bind_group_layouts.get_or_create(
            &ctx.device,
            &re_renderer::BindGroupLayoutDesc {
                label: "GaussianRenderer::render_bind_group_layout".into(),
                entries: vec![wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            gpu_data::UniformBuffer,
                        >()
                            as u64),
                    },
                    count: None,
                }],
            },
        );
        let composite_bind_group_layout = ctx.gpu_resources.bind_group_layouts.get_or_create(
            &ctx.device,
            &re_renderer::BindGroupLayoutDesc {
                label: "GaussianRenderer::composite_bind_group_layout".into(),
                entries: vec![wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            },
        );

        let pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &re_renderer::PipelineLayoutDesc {
                label: "GaussianRenderer".into(),
                entries: vec![ctx.global_bindings.layout, render_bind_group_layout],
            },
        );
        let composite_pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &re_renderer::PipelineLayoutDesc {
                label: "GaussianRenderer::composite".into(),
                entries: vec![ctx.global_bindings.layout, composite_bind_group_layout],
            },
        );

        let mut depth_state = re_renderer::ViewBuilder::MAIN_TARGET_DEFAULT_DEPTH_STATE;
        depth_state.depth_write_enabled = false;

        let render_pipeline_desc = re_renderer::RenderPipelineDesc {
            label: "GaussianRenderer::color".into(),
            pipeline_layout,
            vertex_entrypoint: "vs_main".into(),
            vertex_handle: shader_module,
            fragment_entrypoint: "fs_main".into(),
            fragment_handle: shader_module,
            vertex_buffers: smallvec![gpu_data::InstanceData::vertex_buffer_layout()],
            render_targets: smallvec![Some(wgpu::ColorTargetState {
                format: re_renderer::ViewBuilder::MAIN_TARGET_COLOR_FORMAT,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_state),
            multisample: re_renderer::ViewBuilder::main_target_default_msaa_state(
                ctx.render_config(),
                false,
            ),
        };

        let render_pipeline_color = ctx
            .gpu_resources
            .render_pipelines
            .get_or_create(ctx, &render_pipeline_desc);
        let render_pipeline_composite = ctx.gpu_resources.render_pipelines.get_or_create(
            ctx,
            &re_renderer::RenderPipelineDesc {
                label: "GaussianRenderer::composite".into(),
                pipeline_layout: composite_pipeline_layout,
                vertex_entrypoint: "vs_main".into(),
                vertex_handle: composite_shader_module,
                fragment_entrypoint: "fs_main".into(),
                fragment_handle: composite_shader_module,
                vertex_buffers: smallvec![],
                render_targets: smallvec![Some(wgpu::ColorTargetState {
                    format: re_renderer::ViewBuilder::MAIN_TARGET_COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: re_renderer::ViewBuilder::main_target_default_msaa_state(
                    ctx.render_config(),
                    false,
                ),
            },
        );

        let storage_limit = ctx.device.limits().max_storage_buffers_per_shader_stage;
        let requested_renderer_path = *REQUESTED_RENDERER_PREFERENCE.lock().unwrap();
        let prefer_cpu_fallback = cfg!(target_os = "macos");
        let compute_enabled = match requested_renderer_path {
            RendererPreference::Cpu => false,
            RendererPreference::Auto | RendererPreference::Compute => {
                storage_limit >= COMPUTE_PROJECT_STORAGE_BINDINGS
                    && !(prefer_cpu_fallback && requested_renderer_path == RendererPreference::Auto)
            }
        };
        if requested_renderer_path == RendererPreference::Compute && !compute_enabled {
            re_log::warn_once!(
                "Gaussian compute path was requested, but this backend only exposes {} storage buffers per shader stage. Falling back to CPU projection.",
                storage_limit
            );
        } else if prefer_cpu_fallback && requested_renderer_path == RendererPreference::Auto {
            re_log::warn_once!(
                "Gaussian compute path is disabled by default on macOS. Falling back to CPU projection for the viewer tasks until the live tile path is validated on Metal."
            );
        } else if requested_renderer_path != RendererPreference::Cpu && !compute_enabled {
            re_log::warn_once!(
                "Gaussian compute path disabled on this backend: max_storage_buffers_per_shader_stage={} < {}. Falling back to CPU projection.",
                storage_limit,
                COMPUTE_PROJECT_STORAGE_BINDINGS
            );
        }
        let compute_pipelines = if compute_enabled {
            let project_forward_shader =
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("GaussianRenderer::project_forward_compute"),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                            "../shader/gaussian_project_forward.wgsl"
                        ))),
                    });
            let project_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GaussianRenderer::project_compute"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                        "../shader/gaussian_project.wgsl"
                    ))),
                });
            let map_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GaussianRenderer::map_intersections_compute"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                        "../shader/gaussian_map_intersections.wgsl"
                    ))),
                });
            let sort_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GaussianRenderer::sort_compute"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                        "../shader/gaussian_sort.wgsl"
                    ))),
                });
            let dynamic_sort_shader =
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_compute"),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                            "../shader/gaussian_dynamic_sort.wgsl"
                        ))),
                    });
            let tile_offsets_shader =
                ctx.device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("GaussianRenderer::tile_offsets_compute"),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                            "../shader/gaussian_tile_offsets.wgsl"
                        ))),
                    });
            let raster_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GaussianRenderer::raster_compute"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                        "../shader/gaussian_raster_tiles.wgsl"
                    ))),
                });
            let project_forward_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::project_forward_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(0, true),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, true),
                        storage_layout_entry(3, false),
                        storage_layout_entry(4, false),
                        storage_layout_entry(5, false),
                        uniform_layout_entry(
                            6,
                            std::mem::size_of::<gpu_data::ProjectUniformBuffer>(),
                        ),
                    ],
                },
            ));
            let project_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::project_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(0, true),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, true),
                        storage_layout_entry(3, true),
                        storage_layout_entry(4, true),
                        storage_layout_entry(5, true),
                        storage_layout_entry(6, false),
                        storage_layout_entry(7, false),
                        uniform_layout_entry(
                            8,
                            std::mem::size_of::<gpu_data::ProjectUniformBuffer>(),
                        ),
                        storage_layout_entry(9, false),
                        storage_layout_entry(10, false),
                    ],
                },
            ));
            let sort_count_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::sort_count_bind_group_layout"),
                    entries: &[
                        uniform_layout_entry(0, std::mem::size_of::<gpu_data::SortUniformBuffer>()),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, false),
                    ],
                },
            ));
            let map_intersections_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::map_intersections_bind_group_layout"),
                        entries: &[
                            storage_layout_entry(0, true),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, true),
                            storage_layout_entry(3, false),
                            storage_layout_entry(4, false),
                            uniform_layout_entry(
                                5,
                                std::mem::size_of::<gpu_data::MapUniformBuffer>(),
                            ),
                        ],
                    }),
            );
            let sort_reduce_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::sort_reduce_bind_group_layout"),
                    entries: &[
                        uniform_layout_entry(0, std::mem::size_of::<gpu_data::SortUniformBuffer>()),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, false),
                    ],
                },
            ));
            let sort_scan_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::sort_scan_bind_group_layout"),
                    entries: &[
                        uniform_layout_entry(0, std::mem::size_of::<gpu_data::SortUniformBuffer>()),
                        storage_layout_entry(1, false),
                    ],
                },
            ));
            let sort_scan_add_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::sort_scan_add_bind_group_layout"),
                    entries: &[
                        uniform_layout_entry(0, std::mem::size_of::<gpu_data::SortUniformBuffer>()),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, false),
                    ],
                },
            ));
            let sort_scatter_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::sort_scatter_bind_group_layout"),
                    entries: &[
                        uniform_layout_entry(0, std::mem::size_of::<gpu_data::SortUniformBuffer>()),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, true),
                        storage_layout_entry(3, true),
                        storage_layout_entry(4, false),
                        storage_layout_entry(5, false),
                    ],
                },
            ));
            let scan_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::scan_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(16, true),
                        storage_layout_entry(17, false),
                        storage_layout_entry(18, false),
                        uniform_layout_entry(
                            19,
                            std::mem::size_of::<gpu_data::ScanUniformBuffer>(),
                        ),
                    ],
                },
            ));
            let scan_block_sums_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::scan_block_sums_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(24, false),
                        storage_layout_entry(25, false),
                        uniform_layout_entry(
                            26,
                            std::mem::size_of::<gpu_data::ScanUniformBuffer>(),
                        ),
                    ],
                },
            ));
            let scatter_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::scatter_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(32, true),
                        storage_layout_entry(33, true),
                        storage_layout_entry(34, true),
                        storage_layout_entry(35, true),
                        storage_layout_entry(36, false),
                        uniform_layout_entry(
                            37,
                            std::mem::size_of::<gpu_data::ScanUniformBuffer>(),
                        ),
                    ],
                },
            ));
            let dynamic_sort_count_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_count_bind_group_layout"),
                        entries: &[
                            uniform_layout_entry(
                                0,
                                std::mem::size_of::<gpu_data::SortUniformBuffer>(),
                            ),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, false),
                            storage_layout_entry(6, true),
                        ],
                    }),
            );
            let dynamic_sort_reduce_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_reduce_bind_group_layout"),
                        entries: &[
                            uniform_layout_entry(
                                0,
                                std::mem::size_of::<gpu_data::SortUniformBuffer>(),
                            ),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, false),
                            storage_layout_entry(6, true),
                        ],
                    }),
            );
            let dynamic_sort_scan_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_scan_bind_group_layout"),
                        entries: &[
                            uniform_layout_entry(
                                0,
                                std::mem::size_of::<gpu_data::SortUniformBuffer>(),
                            ),
                            storage_layout_entry(1, false),
                            storage_layout_entry(6, true),
                        ],
                    }),
            );
            let dynamic_sort_scan_add_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_scan_add_bind_group_layout"),
                        entries: &[
                            uniform_layout_entry(
                                0,
                                std::mem::size_of::<gpu_data::SortUniformBuffer>(),
                            ),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, false),
                            storage_layout_entry(6, true),
                        ],
                    }),
            );
            let dynamic_sort_scatter_bind_group_layout = Arc::new(
                ctx.device
                    .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("GaussianRenderer::dynamic_sort_scatter_bind_group_layout"),
                        entries: &[
                            uniform_layout_entry(
                                0,
                                std::mem::size_of::<gpu_data::SortUniformBuffer>(),
                            ),
                            storage_layout_entry(1, true),
                            storage_layout_entry(2, true),
                            storage_layout_entry(3, true),
                            storage_layout_entry(4, false),
                            storage_layout_entry(5, false),
                            storage_layout_entry(6, true),
                        ],
                    }),
            );
            let tile_offsets_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::tile_offsets_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(0, true),
                        storage_layout_entry(1, false),
                        storage_layout_entry(2, true),
                    ],
                },
            ));
            let raster_bind_group_layout = Arc::new(ctx.device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("GaussianRenderer::raster_bind_group_layout"),
                    entries: &[
                        storage_layout_entry(0, true),
                        storage_layout_entry(1, true),
                        storage_layout_entry(2, true),
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        uniform_layout_entry(
                            4,
                            std::mem::size_of::<gpu_data::RasterUniformBuffer>(),
                        ),
                    ],
                },
            ));

            let project_forward_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::project_forward_compute",
                &project_forward_shader,
                "project_forward_main",
                &[project_forward_bind_group_layout.as_ref()],
            );
            let project_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::project_compute",
                &project_shader,
                "project_main",
                &[project_bind_group_layout.as_ref()],
            );
            let map_intersections_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::map_intersections_compute",
                &map_shader,
                "map_main",
                &[map_intersections_bind_group_layout.as_ref()],
            );
            let sort_count_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::sort_count_compute",
                &sort_shader,
                "sort_count_main",
                &[sort_count_bind_group_layout.as_ref()],
            );
            let sort_reduce_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::sort_reduce_compute",
                &sort_shader,
                "sort_reduce_main",
                &[sort_reduce_bind_group_layout.as_ref()],
            );
            let sort_scan_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::sort_scan_compute",
                &sort_shader,
                "sort_scan_main",
                &[sort_scan_bind_group_layout.as_ref()],
            );
            let sort_scan_add_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::sort_scan_add_compute",
                &sort_shader,
                "sort_scan_add_main",
                &[sort_scan_add_bind_group_layout.as_ref()],
            );
            let sort_scatter_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::sort_scatter_compute",
                &sort_shader,
                "sort_scatter_main",
                &[sort_scatter_bind_group_layout.as_ref()],
            );
            let scan_blocks_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::scan_blocks_compute",
                &project_shader,
                "scan_blocks_main",
                &[scan_bind_group_layout.as_ref()],
            );
            let scan_block_sums_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::scan_block_sums_compute",
                &project_shader,
                "scan_block_sums_main",
                &[scan_block_sums_bind_group_layout.as_ref()],
            );
            let scatter_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::scatter_compute",
                &project_shader,
                "scatter_main",
                &[scatter_bind_group_layout.as_ref()],
            );
            let dynamic_sort_count_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::dynamic_sort_count_compute",
                &dynamic_sort_shader,
                "sort_count_main",
                &[dynamic_sort_count_bind_group_layout.as_ref()],
            );
            let dynamic_sort_reduce_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::dynamic_sort_reduce_compute",
                &dynamic_sort_shader,
                "sort_reduce_main",
                &[dynamic_sort_reduce_bind_group_layout.as_ref()],
            );
            let dynamic_sort_scan_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::dynamic_sort_scan_compute",
                &dynamic_sort_shader,
                "sort_scan_main",
                &[dynamic_sort_scan_bind_group_layout.as_ref()],
            );
            let dynamic_sort_scan_add_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::dynamic_sort_scan_add_compute",
                &dynamic_sort_shader,
                "sort_scan_add_main",
                &[dynamic_sort_scan_add_bind_group_layout.as_ref()],
            );
            let dynamic_sort_scatter_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::dynamic_sort_scatter_compute",
                &dynamic_sort_shader,
                "sort_scatter_main",
                &[dynamic_sort_scatter_bind_group_layout.as_ref()],
            );
            let tile_offsets_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::tile_offsets_compute",
                &tile_offsets_shader,
                "main",
                &[tile_offsets_bind_group_layout.as_ref()],
            );
            let raster_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::raster_compute",
                &raster_shader,
                "main",
                &[raster_bind_group_layout.as_ref()],
            );

            Some(ComputePipelines {
                project_forward_bind_group_layout,
                project_forward_pipeline,
                project_bind_group_layout,
                project_pipeline,
                map_intersections_bind_group_layout,
                map_intersections_pipeline,
                sort_count_bind_group_layout,
                sort_count_pipeline,
                sort_reduce_bind_group_layout,
                sort_reduce_pipeline,
                sort_scan_bind_group_layout,
                sort_scan_pipeline,
                sort_scan_add_bind_group_layout,
                sort_scan_add_pipeline,
                sort_scatter_bind_group_layout,
                sort_scatter_pipeline,
                scan_bind_group_layout,
                scan_blocks_pipeline,
                scan_block_sums_bind_group_layout,
                scan_block_sums_pipeline,
                scatter_bind_group_layout,
                scatter_pipeline,
                dynamic_sort_count_bind_group_layout,
                dynamic_sort_count_pipeline,
                dynamic_sort_reduce_bind_group_layout,
                dynamic_sort_reduce_pipeline,
                dynamic_sort_scan_bind_group_layout,
                dynamic_sort_scan_pipeline,
                dynamic_sort_scan_add_bind_group_layout,
                dynamic_sort_scan_add_pipeline,
                dynamic_sort_scatter_bind_group_layout,
                dynamic_sort_scatter_pipeline,
                tile_offsets_bind_group_layout,
                tile_offsets_pipeline,
                raster_bind_group_layout,
                raster_pipeline,
            })
        } else {
            None
        };

        {
            let mut shared_state = SHARED_RENDER_STATE.lock().unwrap();
            shared_state.renderer = RendererDiagnostics {
                renderer_path: if compute_enabled {
                    RendererPath::ComputeProjection
                } else {
                    RendererPath::CpuProjection
                },
                capability_tier: ctx.device_caps().tier.to_string(),
                backend_type: format!("{:?}", ctx.device_caps().backend_type),
                storage_buffers_per_shader_stage: storage_limit,
            };
        }

        Self {
            render_bind_group_layout,
            composite_bind_group_layout,
            render_pipeline_color,
            render_pipeline_composite,
            compute_pipelines,
            batch_cache: Mutex::new(HashMap::new()),
        }
    }

    fn draw(
        &self,
        render_pipelines: &re_renderer::GpuRenderPipelinePoolAccessor<'_>,
        phase: re_renderer::DrawPhase,
        pass: &mut wgpu::RenderPass<'_>,
        draw_instructions: &[DrawInstruction<'_, GaussianDrawData>],
    ) -> Result<(), DrawError> {
        debug_assert_eq!(phase, re_renderer::DrawPhase::Transparent);
        let draw_start = Instant::now();

        let color_pipeline = render_pipelines.get(self.render_pipeline_color)?;
        let composite_pipeline = render_pipelines.get(self.render_pipeline_composite)?;

        for instruction in draw_instructions {
            for drawable in instruction.drawables {
                let batch_index = drawable.draw_data_payload as usize;
                let Some(batch) = instruction.draw_data.batches.get(batch_index) else {
                    continue;
                };

                match &batch.payload {
                    GaussianBatchPayload::Instances {
                        render_bind_group,
                        instance_buffer,
                        instance_count,
                        indirect_draw_buffer,
                    } => {
                        pass.set_pipeline(color_pipeline);
                        pass.set_bind_group(1, render_bind_group.as_ref(), &[]);
                        pass.set_vertex_buffer(0, instance_buffer.slice(..));
                        if let Some(indirect_draw_buffer) = indirect_draw_buffer {
                            pass.draw_indirect(indirect_draw_buffer, 0);
                        } else {
                            pass.draw(0..6, 0..*instance_count);
                        }
                    }
                    GaussianBatchPayload::Composite {
                        composite_bind_group,
                    } => {
                        pass.set_pipeline(composite_pipeline);
                        pass.set_bind_group(1, composite_bind_group.as_ref(), &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
        }

        SHARED_RENDER_STATE
            .lock()
            .unwrap()
            .stats
            .timings
            .draw_submit_ms = draw_start.elapsed().as_secs_f32() * 1000.0;

        Ok(())
    }
}

fn create_filled_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    extra_usage: wgpu::BufferUsages,
    data: &[T],
) -> wgpu::Buffer {
    let bytes = bytemuck::cast_slice(data);
    let size = bytes.len().max(std::mem::size_of::<T>().max(16)) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: extra_usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    let mut mapped = buffer.slice(..).get_mapped_range_mut();
    mapped[..bytes.len()].copy_from_slice(bytes);
    drop(mapped);
    buffer.unmap();
    buffer
}

fn create_sized_buffer(
    device: &wgpu::Device,
    label: &str,
    size_bytes: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_bytes.max(16) as u64,
        usage,
        mapped_at_creation: false,
    })
}

fn create_raster_texture(
    device: &wgpu::Device,
    label: &str,
    extent: glam::UVec2,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: extent.x.max(1),
            height: extent.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_layout_entry(binding: u32, size_bytes: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(size_bytes as u64),
        },
        count: None,
    }
}

fn storage_buffer_entry(binding: u32, buffer: &Arc<wgpu::Buffer>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    bind_group_layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}::layout")),
        bind_group_layouts,
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module,
        entry_point: Some(entry_point),
        cache: None,
        compilation_options: Default::default(),
    })
}

fn pack_vec3s(values: impl Iterator<Item = Vec3>) -> Vec<[f32; 4]> {
    values
        .map(|value| [value.x, value.y, value.z, 0.0])
        .collect()
}

fn pack_quats(values: impl Iterator<Item = glam::Quat>) -> Vec<[f32; 4]> {
    values
        .map(|quat| [quat.x, quat.y, quat.z, quat.w])
        .collect()
}

fn pack_scales_opacity(cloud: &RenderGaussianCloud) -> Vec<[f32; 4]> {
    cloud
        .scales
        .iter()
        .zip(cloud.opacities.iter())
        .map(|(scale, opacity)| [scale.x, scale.y, scale.z, *opacity])
        .collect()
}

fn pack_rgb(values: impl Iterator<Item = [f32; 3]>) -> Vec<[f32; 4]> {
    values.map(|rgb| [rgb[0], rgb[1], rgb[2], 0.0]).collect()
}

fn pack_sh_coefficients(cloud: &RenderGaussianCloud) -> Vec<[f32; 4]> {
    cloud
        .sh_coeffs
        .as_ref()
        .map(|sh| {
            sh.coefficients
                .chunks_exact(3)
                .map(|coeff| [coeff[0], coeff[1], coeff[2], 0.0])
                .collect()
        })
        .unwrap_or_else(|| vec![[0.0, 0.0, 0.0, 0.0]])
}

fn sh_color_for_splat(
    sh: &RenderShCoefficients,
    splat_index: usize,
    view_direction: Vec3,
) -> Option<[f32; 3]> {
    let base = splat_index
        .checked_mul(sh.coeffs_per_channel)?
        .checked_mul(3)?;
    let end = base.checked_add(sh.coeffs_per_channel * 3)?;
    evaluate_sh_rgb(
        sh.coefficients.get(base..end)?,
        sh.coeffs_per_channel,
        view_direction,
    )
}

fn next_capacity(required: usize) -> usize {
    required.max(1).next_power_of_two().max(1024)
}

fn intersection_capacity_for_instances(instance_capacity: usize) -> usize {
    instance_capacity
        .max(1)
        .saturating_mul(INTERSECTION_CAPACITY_MULTIPLIER)
        .next_power_of_two()
}

fn compaction_block_count(required: usize) -> usize {
    required.max(1).div_ceil(COMPACTION_BLOCK_SIZE as usize)
}

fn next_block_capacity(required: usize) -> usize {
    compaction_block_count(required).next_power_of_two().max(1)
}

fn can_use_ordered_compaction(candidate_count: usize) -> bool {
    candidate_count > 0 && candidate_count <= MAX_COMPACTION_CANDIDATES
}

#[cfg(test)]
fn encode_descending_depth_key(camera_depth: f32) -> u32 {
    u32::MAX - camera_depth.to_bits()
}

fn dispatch_grid_1d(num_elements: u32, workgroup_size: u32) -> (u32, u32) {
    let total_workgroups = num_elements.div_ceil(workgroup_size).max(1);
    dispatch_grid_for_workgroups(total_workgroups)
}

fn calc_tile_bounds(viewport_size_px: glam::Vec2) -> glam::UVec2 {
    glam::uvec2(
        (viewport_size_px.x.max(1.0).ceil() as u32).div_ceil(TILE_WIDTH),
        (viewport_size_px.y.max(1.0).ceil() as u32).div_ceil(TILE_WIDTH),
    )
}

#[allow(dead_code)]
fn calc_raster_extent(viewport_size_px: glam::Vec2) -> glam::UVec2 {
    glam::uvec2(
        viewport_size_px.x.max(1.0).ceil() as u32,
        viewport_size_px.y.max(1.0).ceil() as u32,
    )
}

#[allow(dead_code)]
fn tile_count(tile_bounds: glam::UVec2) -> usize {
    (tile_bounds.x as usize).saturating_mul(tile_bounds.y as usize)
}

fn dispatch_grid_for_workgroups(total_workgroups: u32) -> (u32, u32) {
    if total_workgroups <= 65_535 {
        (total_workgroups, 1)
    } else {
        let wg_y = (total_workgroups as f64).sqrt().ceil() as u32;
        let wg_x = total_workgroups.div_ceil(wg_y);
        (wg_x, wg_y)
    }
}

fn register_embedded_shaders() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        use re_renderer::FileSystem as _;

        re_renderer::get_filesystem()
            .create_file(
                "shader/gaussian_splat.wgsl",
                include_str!("../shader/gaussian_splat.wgsl").into(),
            )
            .expect("failed to register gaussian_splat.wgsl");
        re_renderer::get_filesystem()
            .create_file(
                "shader/gaussian_composite.wgsl",
                include_str!("../shader/gaussian_composite.wgsl").into(),
            )
            .expect("failed to register gaussian_composite.wgsl");
    });
}
