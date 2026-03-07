//! GPU buffer layouts shared by the splat draw and compute passes.
//!
//! These structs mirror the WGSL storage/uniform layouts. Keep them tightly packed and covered by
//! the regression tests below.

use bytemuck::{Pod, Zeroable};
use re_renderer::external::smallvec::smallvec;
use re_renderer::external::wgpu;

use crate::projection::PreparedSplat;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct UniformBuffer {
    /// User-facing radius multiplier.
    pub radius_scale: f32,
    /// User-facing opacity multiplier.
    pub opacity_scale: f32,
    /// Fragment alpha discard threshold.
    pub alpha_discard_threshold: f32,
    pub _pad0: f32,
    pub end_padding: [re_renderer::wgpu_buffer_types::PaddingRow; 15],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ProjectUniformBuffer {
    /// Camera view matrix.
    pub view_from_world: [[f32; 4]; 4],
    /// Camera projection matrix.
    pub projection_from_view: [[f32; 4]; 4],
    /// Camera position in world space.
    pub camera_world_position: [f32; 4],
    /// Viewport size plus near-plane / min-radius payload.
    pub viewport_and_near: [f32; 4],
    /// Sigma coverage, selected count, and SH metadata packed for WGSL.
    pub sigma_and_counts: [u32; 4],
    pub _pad: [[u32; 4]; 1],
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
pub struct SortUniformBuffer {
    pub shift: u32,
    pub total_keys_unused: u32,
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
    /// Number of vertices emitted by the draw.
    pub vertex_count: u32,
    /// Number of instances emitted by the draw.
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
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

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TileProjectedSplat {
    pub xy_px: [f32; 2],
    pub _pad0: [f32; 2],
    pub conic_xyy_opacity: [f32; 4],
    pub color_rgba: [f32; 4],
    pub tile_bbox_min_max: [u32; 4],
}

impl InstanceData {
    pub fn from_prepared(prepared: PreparedSplat) -> Self {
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

#[cfg(test)]
mod tests {
    use super::{InstanceData, TileProjectedSplat};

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
    fn tile_projected_splat_layout_matches_wgsl_storage_stride() {
        assert_eq!(std::mem::offset_of!(TileProjectedSplat, xy_px), 0);
        assert_eq!(
            std::mem::offset_of!(TileProjectedSplat, conic_xyy_opacity),
            16
        );
        assert_eq!(std::mem::offset_of!(TileProjectedSplat, color_rgba), 32);
        assert_eq!(
            std::mem::offset_of!(TileProjectedSplat, tile_bbox_min_max),
            48
        );
        assert_eq!(std::mem::size_of::<TileProjectedSplat>(), 64);
    }
}
