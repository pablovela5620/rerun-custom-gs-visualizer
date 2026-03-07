//! GPU regression tests for mapping projected splats to tile intersections.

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
struct MapUniformBuffer {
    total_selected: u32,
    intersection_capacity: u32,
    tile_bounds_x: u32,
    tile_bounds_y: u32,
}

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

    let limits = adapter.limits();
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gpu_map_intersections_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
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
async fn gaussian_map_intersections_outputs_expected_tile_ids() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu map intersections test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_map_intersections_test_shader"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../shader/gaussian_map_intersections.wgsl").into(),
        ),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_map_intersections_test_bgl"),
        entries: &[
            storage_ro_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            storage_ro_entry(3),
            storage_rw_entry(4),
            storage_rw_entry(5),
            uniform_entry(6),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_map_intersections_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_map_intersections_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("map_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let projected = [
        ProjectedTileSplat {
            xy_px: [8.0, 8.0],
            _pad0: [0.0, 0.0],
            conic_xyy_opacity: [0.08, 0.0, 0.08, 0.95],
            color_rgba: [1.0, 0.2, 0.1, 0.95],
            tile_bbox_min_max: [0, 0, 1, 1],
        },
        ProjectedTileSplat {
            xy_px: [24.0, 8.0],
            _pad0: [0.0, 0.0],
            conic_xyy_opacity: [0.08, 0.0, 0.08, 0.95],
            color_rgba: [0.1, 0.8, 0.2, 0.95],
            tile_bbox_min_max: [1, 0, 2, 1],
        },
    ];
    let projected_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projected_tile_splats"),
        contents: bytemuck::cast_slice(&projected),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_offsets"),
        contents: bytemuck::cast_slice(&[0u32, 1u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_counts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_counts"),
        contents: bytemuck::cast_slice(&[1u32, 1u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let block_offsets = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_block_offsets"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tile_ids = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_ids"),
        size: (2 * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let compact_gids = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compact_gids"),
        size: (2 * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("map_uniforms"),
        contents: bytemuck::bytes_of(&MapUniformBuffer {
            total_selected: 2,
            intersection_capacity: 2,
            tile_bounds_x: 2,
            tile_bounds_y: 1,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_map_intersections_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            storage_binding(0, &projected_buffer),
            storage_binding(1, &hit_offsets),
            storage_binding(2, &hit_counts),
            storage_binding(3, &block_offsets),
            storage_binding(4, &tile_ids),
            storage_binding(5, &compact_gids),
            uniform_binding(6, &uniforms),
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_map_intersections_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_map_intersections_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let tile_ids_readback = readback_buffer(&device, &mut encoder, &tile_ids, 2 * 4);
    let compact_gids_readback = readback_buffer(&device, &mut encoder, &compact_gids, 2 * 4);
    queue.submit(Some(encoder.finish()));

    let tile_ids: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &tile_ids_readback))
            .iter()
            .copied()
            .take(2)
            .collect();
    let compact_gids: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &compact_gids_readback))
            .iter()
            .copied()
            .take(2)
            .collect();

    assert_eq!(tile_ids, vec![0, 1]);
    assert_eq!(compact_gids, vec![0, 1]);
}

#[tokio::test]
async fn gaussian_map_intersections_applies_block_prefix_offsets() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu map intersections test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_shader"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../shader/gaussian_map_intersections.wgsl").into(),
        ),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_bgl"),
        entries: &[
            storage_ro_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            storage_ro_entry(3),
            storage_rw_entry(4),
            storage_rw_entry(5),
            uniform_entry(6),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("map_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let selected = 513u32;
    let projected = vec![
        ProjectedTileSplat {
            xy_px: [8.0, 8.0],
            _pad0: [0.0, 0.0],
            conic_xyy_opacity: [0.08, 0.0, 0.08, 0.95],
            color_rgba: [1.0, 0.2, 0.1, 0.95],
            tile_bbox_min_max: [0, 0, 1, 1],
        };
        selected as usize
    ];
    let hit_offsets: Vec<u32> = (0..selected).map(|i| i % 512).collect();
    let hit_counts = vec![1u32; selected as usize];
    let block_offsets = [0u32, 512u32];

    let projected_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("projected_tile_splats_block_prefix"),
        contents: bytemuck::cast_slice(&projected),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_offsets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_offsets_block_prefix"),
        contents: bytemuck::cast_slice(&hit_offsets),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hit_counts_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_counts_block_prefix"),
        contents: bytemuck::cast_slice(&hit_counts),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let block_offsets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tile_hit_block_offsets_block_prefix"),
        contents: bytemuck::cast_slice(&block_offsets),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tile_ids = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_ids_block_prefix"),
        size: (selected as usize * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let compact_gids = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compact_gids_block_prefix"),
        size: (selected as usize * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("map_uniforms_block_prefix"),
        contents: bytemuck::bytes_of(&MapUniformBuffer {
            total_selected: selected,
            intersection_capacity: selected,
            tile_bounds_x: 1,
            tile_bounds_y: 1,
        }),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            storage_binding(0, &projected_buffer),
            storage_binding(1, &hit_offsets_buffer),
            storage_binding(2, &hit_counts_buffer),
            storage_binding(3, &block_offsets_buffer),
            storage_binding(4, &tile_ids),
            storage_binding(5, &compact_gids),
            uniform_binding(6, &uniforms),
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_map_intersections_block_prefix_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_map_intersections_block_prefix_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(selected.div_ceil(128), 1, 1);
    }

    let tile_ids_readback =
        readback_buffer(&device, &mut encoder, &tile_ids, selected as usize * 4);
    let compact_gids_readback =
        readback_buffer(&device, &mut encoder, &compact_gids, selected as usize * 4);
    queue.submit(Some(encoder.finish()));

    let tile_ids: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &tile_ids_readback))
            .iter()
            .copied()
            .take(selected as usize)
            .collect();
    let compact_gids: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &compact_gids_readback))
            .iter()
            .copied()
            .take(selected as usize)
            .collect();

    assert!(tile_ids.iter().all(|tile_id| *tile_id == 0));
    assert_eq!(compact_gids[0], 0);
    assert_eq!(compact_gids[511], 511);
    assert_eq!(compact_gids[512], 512);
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

fn storage_rw_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn storage_binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn readback_buffer(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
    size: usize,
) -> wgpu::Buffer {
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("map_readback"),
        size: size as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(src, 0, &dst, 0, size as u64);
    dst
}
