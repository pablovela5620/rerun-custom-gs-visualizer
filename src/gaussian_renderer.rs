use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use re_renderer::external::smallvec::smallvec;
use re_renderer::external::wgpu;
use re_renderer::renderer::{DrawData, DrawDataDrawable, DrawError, DrawInstruction, Renderer};

use crate::model::{PreparedSplat, RenderControls, SHARED_RENDER_STATE};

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
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct InstanceData {
        pub center_ndc: [f32; 2],
        pub ndc_depth: f32,
        pub radius_ndc: f32,
        pub inv_cov_ndc_xx_xy_yy: [f32; 3],
        pub color_opacity: [f32; 4],
    }

    impl InstanceData {
        pub fn from_prepared(prepared: PreparedSplat) -> Self {
            Self {
                center_ndc: prepared.center_ndc.to_array(),
                ndc_depth: prepared.ndc_depth,
                radius_ndc: prepared.radius_ndc,
                inv_cov_ndc_xx_xy_yy: prepared.inv_cov_ndc_xx_xy_yy,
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
                attributes: re_renderer::VertexBufferLayout::attributes_from_formats(
                    0,
                    [
                        wgpu::VertexFormat::Float32x2,
                        wgpu::VertexFormat::Float32,
                        wgpu::VertexFormat::Float32,
                        wgpu::VertexFormat::Float32x3,
                        wgpu::VertexFormat::Float32x4,
                    ]
                    .into_iter(),
                ),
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
        assert_eq!(std::mem::offset_of!(InstanceData, inv_cov_ndc_xx_xy_yy), 16);
        assert_eq!(std::mem::offset_of!(InstanceData, color_opacity), 28);
        assert_eq!(std::mem::size_of::<InstanceData>(), 44);
    }
}

pub struct GaussianRenderer {
    bind_group_layout: re_renderer::GpuBindGroupLayoutHandle,
    render_pipeline_color: re_renderer::GpuRenderPipelineHandle,
    batch_cache: Mutex<HashMap<String, CachedBatchResources>>,
}

#[derive(Clone)]
pub struct GaussianDrawData {
    batches: Vec<GaussianBatch>,
}

#[derive(Clone)]
struct GaussianBatch {
    bind_group: Arc<wgpu::BindGroup>,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_count: u32,
    farthest_depth: f32,
}

struct CachedBatchResources {
    uniform_buffer: Arc<wgpu::Buffer>,
    bind_group: Arc<wgpu::BindGroup>,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_capacity: usize,
    cpu_instances: Vec<gpu_data::InstanceData>,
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

    pub fn add_batch(
        &mut self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        splats: &[PreparedSplat],
    ) -> f32 {
        if splats.is_empty() {
            return 0.0;
        }

        let renderer = ctx.renderer::<GaussianRenderer>();
        let (batch, upload_ms) = renderer.prepare_batch(ctx, label, controls, splats);
        self.batches.push(batch);
        upload_ms
    }
}

impl GaussianRenderer {
    fn prepare_batch(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        controls: &RenderControls,
        splats: &[PreparedSplat],
    ) -> (GaussianBatch, f32) {
        let upload_start = Instant::now();
        let farthest_depth = splats
            .iter()
            .map(|splat| splat.camera_depth)
            .fold(0.0, f32::max);

        let uniform = gpu_data::UniformBuffer {
            radius_scale: controls.radius_scale,
            opacity_scale: controls.opacity_scale,
            alpha_discard_threshold: controls.alpha_discard_threshold,
            _pad0: 0.0,
            end_padding: [re_renderer::wgpu_buffer_types::PaddingRow::default(); 15],
        };

        let mut cache = self.batch_cache.lock().unwrap();
        let resources = cache
            .entry(label.to_owned())
            .or_insert_with(|| self.create_batch_resources(ctx, label, splats.len().max(1)));

        if resources.instance_capacity < splats.len() {
            self.grow_instance_buffer(ctx, label, resources, splats.len());
        }

        resources.cpu_instances.clear();
        resources.cpu_instances.reserve(splats.len());
        resources.cpu_instances.extend(
            splats
                .iter()
                .copied()
                .map(gpu_data::InstanceData::from_prepared),
        );

        ctx.queue
            .write_buffer(&resources.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        ctx.queue.write_buffer(
            &resources.instance_buffer,
            0,
            bytemuck::cast_slice(resources.cpu_instances.as_slice()),
        );

        (
            GaussianBatch {
                bind_group: resources.bind_group.clone(),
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
        instance_capacity: usize,
    ) -> CachedBatchResources {
        let uniform_buffer = Arc::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}::uniform")),
            size: std::mem::size_of::<gpu_data::UniformBuffer>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));

        let bind_group_layouts = ctx.gpu_resources.bind_group_layouts.resources();
        let bind_group_layout = bind_group_layouts
            .get(self.bind_group_layout)
            .expect("gaussian bind-group layout should exist");
        let bind_group = Arc::new(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}::bind_group")),
            layout: bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        }));

        let instance_capacity = next_instance_capacity(instance_capacity);
        let instance_buffer = Arc::new(create_instance_buffer(ctx, label, instance_capacity));

        CachedBatchResources {
            uniform_buffer,
            bind_group,
            instance_buffer,
            instance_capacity,
            cpu_instances: Vec::with_capacity(instance_capacity),
        }
    }

    fn grow_instance_buffer(
        &self,
        ctx: &re_renderer::RenderContext,
        label: &str,
        resources: &mut CachedBatchResources,
        required_capacity: usize,
    ) {
        let next_capacity = next_instance_capacity(required_capacity);
        resources.instance_buffer = Arc::new(create_instance_buffer(ctx, label, next_capacity));
        resources.instance_capacity = next_capacity;
        resources
            .cpu_instances
            .reserve(next_capacity.saturating_sub(resources.cpu_instances.capacity()));
    }
}

fn create_instance_buffer(
    ctx: &re_renderer::RenderContext,
    label: &str,
    instance_capacity: usize,
) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(&format!("{label}::instances")),
        size: (instance_capacity.max(1) * std::mem::size_of::<gpu_data::InstanceData>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn next_instance_capacity(required_capacity: usize) -> usize {
    required_capacity.max(1).next_power_of_two().max(1024)
}

impl Renderer for GaussianRenderer {
    type RendererDrawData = GaussianDrawData;

    fn create_renderer(ctx: &re_renderer::RenderContext) -> Self {
        register_embedded_shader();

        let shader_module = ctx.gpu_resources.shader_modules.get_or_create(
            ctx,
            &re_renderer::ShaderModuleDesc {
                label: "gaussian_splat".into(),
                source: "shader/gaussian_splat.wgsl".into(),
                extra_workaround_replacements: Vec::new(),
            },
        );

        let bind_group_layout = ctx.gpu_resources.bind_group_layouts.get_or_create(
            &ctx.device,
            &re_renderer::BindGroupLayoutDesc {
                label: "GaussianRenderer::bind_group_layout".into(),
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
                entries: vec![ctx.global_bindings.layout, bind_group_layout],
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

        Self {
            bind_group_layout,
            render_pipeline_color,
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

                pass.set_bind_group(1, batch.bind_group.as_ref(), &[]);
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

fn register_embedded_shader() {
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
