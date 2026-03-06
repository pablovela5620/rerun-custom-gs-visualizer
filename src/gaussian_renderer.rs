use std::sync::Arc;
use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use re_renderer::external::smallvec::smallvec;
use re_renderer::external::wgpu;
use re_renderer::renderer::{DrawData, DrawDataDrawable, DrawError, DrawInstruction, Renderer};

use crate::model::{PreparedSplat, RenderControls};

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
}

#[derive(Clone)]
pub struct GaussianDrawData {
    batches: Vec<GaussianBatch>,
}

#[derive(Clone)]
struct GaussianBatch {
    bind_group: re_renderer::GpuBindGroup,
    instance_buffer: Arc<wgpu::Buffer>,
    instance_count: u32,
    farthest_depth: f32,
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
    ) {
        if splats.is_empty() {
            return;
        }

        let renderer = ctx.renderer::<GaussianRenderer>();
        let instances: Vec<gpu_data::InstanceData> = splats
            .iter()
            .copied()
            .map(gpu_data::InstanceData::from_prepared)
            .collect();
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
        let uniform_buffer_entry =
            re_renderer::create_and_fill_uniform_buffer(ctx, label.into(), uniform);

        let bind_group = ctx.gpu_resources.bind_groups.alloc(
            &ctx.device,
            &ctx.gpu_resources,
            &re_renderer::BindGroupDesc {
                label: label.into(),
                entries: smallvec![uniform_buffer_entry],
                layout: renderer.bind_group_layout,
            },
        );

        let bytes = bytemuck::cast_slice(&instances);
        let instance_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: true,
        });
        instance_buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytes);
        instance_buffer.unmap();

        self.batches.push(GaussianBatch {
            bind_group,
            instance_buffer: Arc::new(instance_buffer),
            instance_count: instances.len() as u32,
            farthest_depth,
        });
    }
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

        let pipeline = render_pipelines.get(self.render_pipeline_color)?;
        pass.set_pipeline(pipeline);

        for instruction in draw_instructions {
            for drawable in instruction.drawables {
                let batch_index = drawable.draw_data_payload as usize;
                let Some(batch) = instruction.draw_data.batches.get(batch_index) else {
                    continue;
                };

                pass.set_bind_group(1, &*batch.bind_group, &[]);
                pass.set_vertex_buffer(0, batch.instance_buffer.slice(..));
                pass.draw(0..6, 0..batch.instance_count);
            }
        }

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
