use std::borrow::Cow;
use std::collections::HashMap;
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
}

pub struct GaussianRenderer {
    render_bind_group_layout: re_renderer::GpuBindGroupLayoutHandle,
    render_pipeline_color: re_renderer::GpuRenderPipelineHandle,
    compute_pipelines: Option<ComputePipelines>,
    batch_cache: Mutex<HashMap<String, CachedBatchResources>>,
}

struct ComputePipelines {
    project_bind_group_layout: Arc<wgpu::BindGroupLayout>,
    project_pipeline: wgpu::ComputePipeline,
}

#[derive(Clone)]
pub struct GaussianDrawData {
    batches: Vec<GaussianBatch>,
}

#[derive(Clone)]
struct GaussianBatch {
    render_bind_group: Arc<wgpu::BindGroup>,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_count: u32,
    farthest_depth: f32,
}

struct CachedBatchResources {
    render_uniform_buffer: Arc<wgpu::Buffer>,
    render_bind_group: Arc<wgpu::BindGroup>,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_capacity: usize,
    cpu_instances: Vec<gpu_data::InstanceData>,
    compute: Option<CachedComputeResources>,
}

struct CachedComputeResources {
    project_uniform_buffer: Arc<wgpu::Buffer>,
    project_bind_group: Arc<wgpu::BindGroup>,
    means_buffer: Arc<wgpu::Buffer>,
    quats_buffer: Arc<wgpu::Buffer>,
    scales_opacity_buffer: Arc<wgpu::Buffer>,
    colors_buffer: Arc<wgpu::Buffer>,
    sh_coeffs_buffer: Arc<wgpu::Buffer>,
    index_buffer: Arc<wgpu::Buffer>,
    index_capacity: usize,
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
            if batch.instance_count == 0 {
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
        if visible_indices.is_empty() {
            return 0.0;
        }

        let renderer = ctx.renderer::<GaussianRenderer>();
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

        if resources.instance_capacity < visible_indices.len() {
            self.grow_instance_buffer(ctx, label, resources, visible_indices.len());
        }
        let compute = resources
            .compute
            .as_mut()
            .expect("compute resources should exist when compute pipelines are enabled");
        if compute.index_capacity < visible_indices.len() {
            self.grow_index_buffer(ctx, label, resources, visible_indices.len());
        }
        let compute = resources
            .compute
            .as_mut()
            .expect("compute resources should exist when compute pipelines are enabled");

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
                visible_indices.len() as u32,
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

        compute.cpu_indices.clear();
        compute.cpu_indices.reserve(visible_indices.len());
        compute
            .cpu_indices
            .extend(visible_indices.iter().map(|visible| visible.splat_index));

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
            &compute.index_buffer,
            0,
            bytemuck::cast_slice(compute.cpu_indices.as_slice()),
        );

        {
            let mut encoder = ctx.active_frame.before_view_builder_encoder.lock();
            let mut compute_pass = encoder
                .get()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });

            let (project_x, project_y) =
                dispatch_grid_1d(visible_indices.len() as u32, PROJECT_WORKGROUP_SIZE);
            compute_pass.set_pipeline(&pipelines.project_pipeline);
            compute_pass.set_bind_group(0, compute.project_bind_group.as_ref(), &[]);
            compute_pass.dispatch_workgroups(project_x, project_y, 1);
        }

        (
            GaussianBatch {
                render_bind_group: resources.render_bind_group.clone(),
                instance_buffer: resources.instance_buffer.clone(),
                instance_count: visible_indices.len() as u32,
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
                render_bind_group: resources.render_bind_group.clone(),
                instance_buffer: resources.instance_buffer.clone(),
                instance_count: resources.cpu_instances.len() as u32,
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

        let index_capacity = next_capacity(initial_capacity);
        let index_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::indices"),
            index_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));

        let project_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &means_buffer,
            &quats_buffer,
            &scales_opacity_buffer,
            &colors_buffer,
            &sh_coeffs_buffer,
            &index_buffer,
            output_instance_buffer,
            &project_uniform_buffer,
        ));

        CachedComputeResources {
            project_uniform_buffer,
            project_bind_group,
            means_buffer,
            quats_buffer,
            scales_opacity_buffer,
            colors_buffer,
            sh_coeffs_buffer,
            index_buffer,
            index_capacity,
            cpu_indices: Vec::with_capacity(index_capacity),
        }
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
        project_uniform_buffer: &Arc<wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::project_bind_group")),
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
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: project_uniform_buffer.as_entire_binding(),
                },
            ],
        })
    }

    fn grow_index_buffer(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        resources: &mut CachedBatchResources,
        required_capacity: usize,
    ) {
        let Some(compute) = resources.compute.as_mut() else {
            return;
        };
        compute.index_capacity = next_capacity(required_capacity);
        compute.index_buffer = Arc::new(create_sized_buffer(
            &ctx.device,
            &format!("{label}::indices"),
            compute.index_capacity * std::mem::size_of::<u32>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        ));
        compute.project_bind_group = Arc::new(self.create_project_bind_group(
            ctx,
            label,
            &compute.means_buffer,
            &compute.quats_buffer,
            &compute.scales_opacity_buffer,
            &compute.colors_buffer,
            &compute.sh_coeffs_buffer,
            &compute.index_buffer,
            &resources.instance_buffer,
            &compute.project_uniform_buffer,
        ));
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
            compute.project_bind_group = Arc::new(self.create_project_bind_group(
                ctx,
                label,
                &compute.means_buffer,
                &compute.quats_buffer,
                &compute.scales_opacity_buffer,
                &compute.colors_buffer,
                &compute.sh_coeffs_buffer,
                &compute.index_buffer,
                &resources.instance_buffer,
                &compute.project_uniform_buffer,
            ));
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

        let pipeline_layout = ctx.gpu_resources.pipeline_layouts.get_or_create(
            ctx,
            &re_renderer::PipelineLayoutDesc {
                label: "GaussianRenderer".into(),
                entries: vec![ctx.global_bindings.layout, render_bind_group_layout],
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

        let storage_limit = ctx.device.limits().max_storage_buffers_per_shader_stage;
        let requested_renderer_path = *REQUESTED_RENDERER_PREFERENCE.lock().unwrap();
        let compute_enabled = match requested_renderer_path {
            RendererPreference::Cpu => false,
            RendererPreference::Auto | RendererPreference::Compute => storage_limit >= 7,
        };
        if requested_renderer_path == RendererPreference::Compute && !compute_enabled {
            re_log::warn_once!(
                "Gaussian compute path was requested, but this backend only exposes {} storage buffers per shader stage. Falling back to CPU projection.",
                storage_limit
            );
        } else if requested_renderer_path != RendererPreference::Cpu && !compute_enabled {
            re_log::warn_once!(
                "Gaussian compute path disabled on this backend: max_storage_buffers_per_shader_stage={} < 7. Falling back to CPU projection.",
                storage_limit
            );
        }
        let compute_pipelines = if compute_enabled {
            let project_shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("GaussianRenderer::project_compute"),
                    source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!(
                        "../shader/gaussian_project.wgsl"
                    ))),
                });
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
                        uniform_layout_entry(
                            7,
                            std::mem::size_of::<gpu_data::ProjectUniformBuffer>(),
                        ),
                    ],
                },
            ));

            let project_pipeline = create_compute_pipeline(
                &ctx.device,
                "GaussianRenderer::project_compute",
                &project_shader,
                "project_main",
                &[project_bind_group_layout.as_ref()],
            );

            Some(ComputePipelines {
                project_bind_group_layout,
                project_pipeline,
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
            render_pipeline_color,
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

        let pipeline = render_pipelines.get(self.render_pipeline_color)?;
        pass.set_pipeline(pipeline);

        for instruction in draw_instructions {
            for drawable in instruction.drawables {
                let batch_index = drawable.draw_data_payload as usize;
                let Some(batch) = instruction.draw_data.batches.get(batch_index) else {
                    continue;
                };

                pass.set_bind_group(1, batch.render_bind_group.as_ref(), &[]);
                pass.set_vertex_buffer(0, batch.instance_buffer.slice(..));
                pass.draw(0..6, 0..batch.instance_count);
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

fn dispatch_grid_1d(num_elements: u32, workgroup_size: u32) -> (u32, u32) {
    let total_workgroups = num_elements.div_ceil(workgroup_size).max(1);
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
    });
}
