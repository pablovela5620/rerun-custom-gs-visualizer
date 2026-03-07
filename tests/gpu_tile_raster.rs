//! GPU regression tests for the tile raster stage.

use std::num::NonZeroU32;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectedTileSplat {
    xy_px: [f32; 2],
    _pad0: [f32; 2],
    conic_xyy_opacity: [f32; 4],
    color_rgba: [f32; 4],
    tile_bbox_min_max: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RasterUniformBuffer {
    tile_bounds: [u32; 2],
    img_size: [u32; 2],
}

const RASTER_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

async fn request_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .ok()?;

    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_tile_raster_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
        })
        .await
        .ok()
}

fn read_buffer_blocking(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        tx.send(result).expect("map callback send should succeed");
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll should succeed");
    rx.recv()
        .expect("map callback receive should succeed")
        .expect("buffer mapping should succeed");
    let data = slice.get_mapped_range().to_vec();
    buffer.unmap();
    data
}

#[tokio::test]
async fn gaussian_tile_raster_shader_draws_center_brighter_than_edges() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu tile raster test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_raster_tiles_test_shader"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../shader/gaussian_raster_tiles.wgsl").into(),
        ),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_raster_tiles_test_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: RASTER_TEXTURE_FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_raster_tiles_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_raster_tiles_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let compact_gid_from_isect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("compact_gid_from_isect"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tile_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_offsets"),
        contents: bytemuck::cast_slice(&[0u32, 1u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let projected = ProjectedTileSplat {
        xy_px: [8.0, 8.0],
        _pad0: [0.0, 0.0],
        conic_xyy_opacity: [0.08, 0.0, 0.08, 0.95],
        color_rgba: [1.0, 0.2, 0.1, 0.95],
        tile_bbox_min_max: [0, 0, 1, 1],
    };
    let projected_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projected_tile_splats"),
        contents: bytemuck::bytes_of(&projected),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let uniforms = RasterUniformBuffer {
        tile_bounds: [1, 1],
        img_size: [16, 16],
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("raster_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raster_output"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: RASTER_TEXTURE_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_raster_tiles_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: compact_gid_from_isect.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tile_offsets.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: projected_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_raster_tiles_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_raster_tiles_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let padded_bytes_per_row = 256;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raster_output_readback"),
        size: (padded_bytes_per_row * 16) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &output_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(
                    NonZeroU32::new(padded_bytes_per_row)
                        .expect("nonzero bytes_per_row")
                        .into(),
                ),
                rows_per_image: Some(NonZeroU32::new(16).expect("nonzero rows").into()),
            },
        },
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
    );

    queue.submit(Some(encoder.finish()));
    let bytes = read_buffer_blocking(&device, &output_buffer);

    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let base = y * padded_bytes_per_row as usize + x * 4;
        [
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]
    };

    let center = pixel(8, 8);
    let edge = pixel(8, 1);
    let corner = pixel(0, 0);

    assert!(
        center[0] > edge[0],
        "center red should exceed edge red: {center:?} vs {edge:?}"
    );
    assert!(
        edge[0] >= corner[0],
        "edge red should be at least corner red: {edge:?} vs {corner:?}"
    );
    assert!(center[3] > 0, "center alpha should be nonzero: {center:?}");
}

#[tokio::test]
async fn gaussian_tile_raster_shader_handles_multiple_batches_in_one_tile() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu tile raster test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_shader"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../shader/gaussian_raster_tiles.wgsl").into(),
        ),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_bgl"),
        entries: &[
            storage_ro_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            texture_rw_entry(3),
            uniform_entry(4),
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let splat_count = 320u32;
    let compact_gid_from_isect_data: Vec<u32> = (0..splat_count).collect();
    let tile_offsets_data = [0u32, splat_count];
    let projected_data = vec![
        ProjectedTileSplat {
            xy_px: [8.0, 8.0],
            _pad0: [0.0, 0.0],
            conic_xyy_opacity: [0.12, 0.0, 0.12, 0.02],
            color_rgba: [0.85, 0.35, 0.15, 0.02],
            tile_bbox_min_max: [0, 0, 1, 1],
        };
        splat_count as usize
    ];

    let compact_gid_from_isect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("compact_gid_from_isect_multi_batch"),
        contents: bytemuck::cast_slice(&compact_gid_from_isect_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tile_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_offsets_multi_batch"),
        contents: bytemuck::cast_slice(&tile_offsets_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let projected_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projected_tile_splats_multi_batch"),
        contents: bytemuck::cast_slice(&projected_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let uniforms = RasterUniformBuffer {
        tile_bounds: [1, 1],
        img_size: [16, 16],
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("raster_uniforms_multi_batch"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raster_output_multi_batch"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: RASTER_TEXTURE_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: compact_gid_from_isect.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tile_offsets.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: projected_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&texture_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_raster_tiles_multi_batch_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_raster_tiles_multi_batch_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let padded_bytes_per_row = 256;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("raster_output_multi_batch_readback"),
        size: (padded_bytes_per_row * 16) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &output_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(
                    NonZeroU32::new(padded_bytes_per_row)
                        .expect("nonzero bytes_per_row")
                        .into(),
                ),
                rows_per_image: Some(NonZeroU32::new(16).expect("nonzero rows").into()),
            },
        },
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
    );

    queue.submit(Some(encoder.finish()));
    let bytes = read_buffer_blocking(&device, &output_buffer);

    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let base = y * padded_bytes_per_row as usize + x * 4;
        [
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ]
    };

    let center = pixel(8, 8);
    let near_center = pixel(7, 8);
    let edge = pixel(8, 1);
    let corner = pixel(0, 0);

    assert!(
        center[0] > 200,
        "dense multi-batch center red should accumulate strongly: {center:?}"
    );
    assert!(
        center[3] > 200,
        "dense multi-batch center alpha should accumulate strongly: {center:?}"
    );
    assert!(
        near_center[0] > edge[0],
        "near-center should remain brighter than edge: {near_center:?} vs {edge:?}"
    );
    assert!(
        edge[0] >= corner[0],
        "edge should be at least as bright as corner: {edge:?} vs {corner:?}"
    );
}

fn storage_ro_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: RASTER_TEXTURE_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
