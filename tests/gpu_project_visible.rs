//! GPU regression tests for the exact projection/visibility pass.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use gsplat_rerun::sh::{evaluate_sh_rgb, rgb_to_sh_dc};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectUniformBuffer {
    view_from_world: [[f32; 4]; 4],
    projection_from_view: [[f32; 4]; 4],
    camera_world_position: [f32; 4],
    viewport_and_near: [f32; 4],
    sigma_and_counts: [u32; 4],
    pad: [[u32; 4]; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceData {
    center_ndc: [f32; 2],
    ndc_depth: f32,
    radius_ndc: f32,
    inv_cov_ndc_xx_xy_yy_pad: [f32; 4],
    color_opacity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectedTileSplat {
    xy_px: [f32; 2],
    _pad0: [f32; 2],
    conic_xyy_opacity: [f32; 4],
    color_rgba: [f32; 4],
    tile_bbox_min_max: [u32; 4],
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
            label: Some("gpu_project_visible_test_device"),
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
async fn gaussian_project_shader_projects_centered_splat() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu project visible test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_project_test_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/gaussian_project.wgsl").into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_project_test_bgl"),
        entries: &[
            storage_ro_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            storage_ro_entry(3),
            storage_ro_entry(4),
            storage_ro_entry(5),
            storage_rw_entry(6),
            storage_rw_entry(7),
            uniform_entry(8),
            storage_rw_entry(9),
            storage_rw_entry(10),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_project_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_project_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("project_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let means = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("means"),
        contents: bytemuck::cast_slice(&[[0.0f32, 0.0, -3.0, 0.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let quats = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("quats"),
        contents: bytemuck::cast_slice(&[[0.0f32, 0.0, 0.0, 1.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let scales_opacity = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scales_opacity"),
        contents: bytemuck::cast_slice(&[[0.1f32, 0.1, 0.1, 0.95]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let colors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("colors"),
        contents: bytemuck::cast_slice(&[[1.0f32, 0.2, 0.1, 0.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sh_coeffs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_coeffs"),
        contents: bytemuck::cast_slice(&[[0.0f32, 0.0, 0.0, 0.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sorted_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sorted_indices"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_instances = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output_instances"),
        size: std::mem::size_of::<InstanceData>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let visibility_flags = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visibility_flags"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let projected_tile_splats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("projected_tile_splats"),
        size: std::mem::size_of::<ProjectedTileSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let hit_counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_hit_counts"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let viewport = glam::Vec2::new(400.0, 400.0);
    let projection = glam::Mat4::perspective_infinite_rh(55.0f32.to_radians(), 1.0, 0.01);
    let uniforms = ProjectUniformBuffer {
        view_from_world: glam::Mat4::IDENTITY.to_cols_array_2d(),
        projection_from_view: projection.to_cols_array_2d(),
        camera_world_position: [0.0, 0.0, 0.0, 0.0],
        viewport_and_near: [viewport.x, viewport.y, 0.01, 0.35],
        sigma_and_counts: [3.0f32.to_bits(), 1, 0, 0],
        pad: [[0, 1.0f32.to_bits(), 0, 0]],
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("project_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_project_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            storage_binding(0, &means),
            storage_binding(1, &quats),
            storage_binding(2, &scales_opacity),
            storage_binding(3, &colors),
            storage_binding(4, &sh_coeffs),
            storage_binding(5, &sorted_indices),
            storage_binding(6, &output_instances),
            storage_binding(7, &visibility_flags),
            uniform_binding(8, &uniform_buffer),
            storage_binding(9, &projected_tile_splats),
            storage_binding(10, &hit_counts),
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_project_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_project_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let instance_readback = readback_buffer(
        &device,
        &mut encoder,
        &output_instances,
        std::mem::size_of::<InstanceData>(),
    );
    let visibility_readback = readback_buffer(
        &device,
        &mut encoder,
        &visibility_flags,
        std::mem::size_of::<u32>(),
    );
    let tile_readback = readback_buffer(
        &device,
        &mut encoder,
        &projected_tile_splats,
        std::mem::size_of::<ProjectedTileSplat>(),
    );
    let hit_count_readback = readback_buffer(
        &device,
        &mut encoder,
        &hit_counts,
        std::mem::size_of::<u32>(),
    );
    queue.submit(Some(encoder.finish()));

    let visibility: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &visibility_readback)).to_vec();
    let instances: Vec<InstanceData> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &instance_readback)).to_vec();
    let tile_splats: Vec<ProjectedTileSplat> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &tile_readback)).to_vec();
    let hit_counts: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &hit_count_readback)).to_vec();

    assert_eq!(visibility[0], 1);
    assert!(instances[0].center_ndc[0].abs() < 1e-3);
    assert!(instances[0].center_ndc[1].abs() < 1e-3);
    assert!(instances[0].radius_ndc > 0.0);
    assert!((tile_splats[0].xy_px[0] - 200.0).abs() < 2.0);
    assert!((tile_splats[0].xy_px[1] - 200.0).abs() < 2.0);
    assert!(hit_counts[0] > 0);
}

#[tokio::test]
async fn gaussian_project_shader_shading_matches_cpu_reference() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu SH parity test: no compatible adapter/device");
        return;
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_project_sh_test_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/gaussian_project.wgsl").into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gaussian_project_sh_test_bgl"),
        entries: &[
            storage_ro_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            storage_ro_entry(3),
            storage_ro_entry(4),
            storage_ro_entry(5),
            storage_rw_entry(6),
            storage_rw_entry(7),
            uniform_entry(8),
            storage_rw_entry(9),
            storage_rw_entry(10),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gaussian_project_sh_test_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_project_sh_test_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("project_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let mean_world = [1.0f32, 0.0, -3.0, 0.0];
    let means = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("means"),
        contents: bytemuck::cast_slice(&[mean_world]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let quats = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("quats"),
        contents: bytemuck::cast_slice(&[[0.0f32, 0.0, 0.0, 1.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let scales_opacity = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("scales_opacity"),
        contents: bytemuck::cast_slice(&[[0.1f32, 0.1, 0.1, 0.95]]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let colors = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("colors"),
        contents: bytemuck::cast_slice(&[[0.1f32, 0.1, 0.1, 0.0]]),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let dc = rgb_to_sh_dc([0.45, 0.5, 0.55]);
    let coefficients = vec![
        dc[0], dc[1], dc[2], //
        0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, //
        0.6, -0.15, 0.2,
    ];
    let sh_coeffs_payload: Vec<[f32; 4]> = coefficients
        .chunks_exact(3)
        .map(|coeff| [coeff[0], coeff[1], coeff[2], 0.0])
        .collect();
    let sh_coeffs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sh_coeffs"),
        contents: bytemuck::cast_slice(&sh_coeffs_payload),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sorted_indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sorted_indices"),
        contents: bytemuck::cast_slice(&[0u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_instances = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output_instances"),
        size: std::mem::size_of::<InstanceData>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let visibility_flags = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visibility_flags"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let projected_tile_splats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("projected_tile_splats"),
        size: std::mem::size_of::<ProjectedTileSplat>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let hit_counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_hit_counts"),
        size: std::mem::size_of::<u32>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let viewport = glam::Vec2::new(400.0, 400.0);
    let projection = glam::Mat4::perspective_infinite_rh(55.0f32.to_radians(), 1.0, 0.01);
    let uniforms = ProjectUniformBuffer {
        view_from_world: glam::Mat4::IDENTITY.to_cols_array_2d(),
        projection_from_view: projection.to_cols_array_2d(),
        camera_world_position: [0.0, 0.0, 0.0, 0.0],
        viewport_and_near: [viewport.x, viewport.y, 0.01, 0.35],
        sigma_and_counts: [3.0f32.to_bits(), 1, 0, 1],
        pad: [[1, 1.0f32.to_bits(), 0, 0]],
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("project_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian_project_sh_test_bg"),
        layout: &bind_group_layout,
        entries: &[
            storage_binding(0, &means),
            storage_binding(1, &quats),
            storage_binding(2, &scales_opacity),
            storage_binding(3, &colors),
            storage_binding(4, &sh_coeffs),
            storage_binding(5, &sorted_indices),
            storage_binding(6, &output_instances),
            storage_binding(7, &visibility_flags),
            uniform_binding(8, &uniform_buffer),
            storage_binding(9, &projected_tile_splats),
            storage_binding(10, &hit_counts),
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_project_sh_test_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian_project_sh_test_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    let instance_readback = readback_buffer(
        &device,
        &mut encoder,
        &output_instances,
        std::mem::size_of::<InstanceData>(),
    );
    let visibility_readback = readback_buffer(
        &device,
        &mut encoder,
        &visibility_flags,
        std::mem::size_of::<u32>(),
    );
    queue.submit(Some(encoder.finish()));

    let visibility: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &visibility_readback)).to_vec();
    let instances: Vec<InstanceData> =
        bytemuck::cast_slice(&read_buffer_blocking(&device, &instance_readback)).to_vec();

    assert_eq!(visibility[0], 1);

    let expected = evaluate_sh_rgb(
        &coefficients,
        4,
        glam::Vec3::new(mean_world[0], mean_world[1], mean_world[2]),
    )
    .expect("cpu sh");
    assert!((instances[0].color_opacity[0] - expected[0]).abs() < 1e-5);
    assert!((instances[0].color_opacity[1] - expected[1]).abs() < 1e-5);
    assert!((instances[0].color_opacity[2] - expected[2]).abs() < 1e-5);
    assert!((instances[0].color_opacity[3] - 0.95).abs() < 1e-5);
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
        label: Some("project_readback"),
        size: size as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(src, 0, &dst, 0, size as u64);
    dst
}
