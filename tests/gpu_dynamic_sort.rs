//! GPU regression tests for the dynamic radix-sort stage.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SortUniformBuffer {
    shift: u32,
    total_keys_unused: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanUniformBuffer {
    total_selected: u32,
    block_count: u32,
    pad: [u32; 2],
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
            label: Some("gpu_dynamic_sort_test_device"),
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
async fn gaussian_dynamic_sort_orders_keys_and_preserves_value_order() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu dynamic sort test: no compatible adapter/device");
        return;
    };

    let (sorted_keys, sorted_values) = run_dynamic_sort(
        &device,
        &queue,
        &[3u32, 1, 2, 1, 0, 3],
        &[30u32, 10, 20, 11, 0, 31],
    );

    assert_eq!(sorted_keys, vec![0, 1, 1, 2, 3, 3]);
    assert_eq!(sorted_values, vec![0, 10, 11, 20, 30, 31]);
}

#[tokio::test]
async fn gaussian_dynamic_sort_handles_multiple_workgroups() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu dynamic sort test: no compatible adapter/device");
        return;
    };

    let keys: Vec<u32> = (0..700).map(|i| ((i * 37) % 29) as u32).collect();
    let values: Vec<u32> = (0..700).map(|i| i as u32).collect();
    let (sorted_keys, sorted_values) = run_dynamic_sort(&device, &queue, &keys, &values);

    let mut expected: Vec<(u32, u32)> = keys.into_iter().zip(values).collect();
    expected.sort_by_key(|(key, value)| (*key, *value));
    let expected_keys: Vec<u32> = expected.iter().map(|(key, _)| *key).collect();
    let expected_values: Vec<u32> = expected.iter().map(|(_, value)| *value).collect();

    assert_eq!(sorted_keys, expected_keys);
    assert_eq!(sorted_values, expected_values);
}

#[tokio::test]
async fn gaussian_dynamic_sort_handles_large_reduce_scan_workloads() {
    let Some((device, queue)) = request_test_device().await else {
        eprintln!("Skipping gpu dynamic sort test: no compatible adapter/device");
        return;
    };

    let len = 1_100_000usize;
    let keys: Vec<u32> = (0..len)
        .map(|i| (((i as u32).wrapping_mul(48271)) ^ ((i as u32) >> 3)) & 0x7ff)
        .collect();
    let values: Vec<u32> = (0..len as u32).collect();
    let (sorted_keys, sorted_values) = run_dynamic_sort(&device, &queue, &keys, &values);

    let mut expected: Vec<(u32, u32)> = keys.into_iter().zip(values).collect();
    expected.sort_by_key(|(key, value)| (*key, *value));
    let expected_keys: Vec<u32> = expected.iter().map(|(key, _)| *key).collect();
    let expected_values: Vec<u32> = expected.iter().map(|(_, value)| *value).collect();

    assert_eq!(sorted_keys, expected_keys);
    assert_eq!(sorted_values, expected_values);
}

fn run_dynamic_sort(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    keys: &[u32],
    values: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    assert_eq!(keys.len(), values.len());
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_dynamic_sort_test_shader"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!("../shader/gaussian_dynamic_sort.wgsl").into(),
        ),
    });
    let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gaussian_dynamic_sort_scan_test_shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shader/gaussian_project.wgsl").into()),
    });

    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sort_uniforms"),
        contents: bytemuck::bytes_of(&SortUniformBuffer {
            shift: 0,
            total_keys_unused: 0,
            pad: [0, 0],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let total_keys = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sort_total_keys"),
        contents: bytemuck::cast_slice(&[keys.len() as u32]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let src_keys = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sort_src_keys"),
        contents: bytemuck::cast_slice(keys),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let src_values = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sort_src_values"),
        contents: bytemuck::cast_slice(values),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let num_wgs = (keys.len() as u32).div_ceil(256).max(1);
    let num_reduce_wgs = 16 * num_wgs.div_ceil(256).max(1);
    let num_reduce_blocks = compaction_block_count(num_reduce_wgs as usize) as u32;
    let counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_counts"),
        size: (16 * num_wgs as usize * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let reduced = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_reduced"),
        size: (num_reduce_wgs as usize * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let reduced_offsets = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_reduced_offsets"),
        size: (num_reduce_wgs as usize * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let reduced_block_offsets = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_reduced_block_offsets"),
        size: (next_block_capacity(num_reduce_wgs as usize) * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let reduced_totals = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_reduced_totals"),
        size: (4 * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let count_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_count_bgl"),
        entries: &[
            uniform_entry(0),
            storage_ro_entry(1),
            storage_rw_entry(2),
            storage_ro_entry(6),
        ],
    });
    let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_reduce_bgl"),
        entries: &[
            uniform_entry(0),
            storage_ro_entry(1),
            storage_rw_entry(2),
            storage_ro_entry(6),
        ],
    });
    let scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_scan_bgl"),
        entries: &[
            storage_ro_entry(16),
            storage_rw_entry(17),
            storage_rw_entry(18),
            uniform_entry(19),
        ],
    });
    let scan_block_sums_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_scan_block_sums_bgl"),
        entries: &[
            storage_rw_entry(24),
            storage_rw_entry(25),
            uniform_entry(26),
        ],
    });
    let scan_compose_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_scan_compose_bgl"),
        entries: &[
            storage_ro_entry(8),
            storage_ro_entry(9),
            storage_rw_entry(10),
            uniform_entry(11),
        ],
    });
    let scan_add_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_scan_add_bgl"),
        entries: &[
            uniform_entry(0),
            storage_ro_entry(1),
            storage_rw_entry(2),
            storage_ro_entry(6),
        ],
    });
    let scatter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sort_scatter_bgl"),
        entries: &[
            uniform_entry(0),
            storage_ro_entry(1),
            storage_ro_entry(2),
            storage_ro_entry(3),
            storage_rw_entry(4),
            storage_rw_entry(5),
            storage_ro_entry(6),
        ],
    });

    let count_pipeline = create_compute_pipeline(
        device,
        &shader,
        "sort_count_main",
        &[&count_bgl],
        "sort_count_layout",
    );
    let reduce_pipeline = create_compute_pipeline(
        device,
        &shader,
        "sort_reduce_main",
        &[&reduce_bgl],
        "sort_reduce_layout",
    );
    let scan_pipeline = create_compute_pipeline(
        device,
        &project_shader,
        "scan_blocks_main",
        &[&scan_bgl],
        "sort_scan_layout",
    );
    let scan_block_sums_pipeline = create_compute_pipeline(
        device,
        &project_shader,
        "scan_block_sums_main",
        &[&scan_block_sums_bgl],
        "sort_scan_block_sums_layout",
    );
    let scan_compose_pipeline = create_compute_pipeline(
        device,
        &shader,
        "sort_scan_compose_main",
        &[&scan_compose_bgl],
        "sort_scan_compose_layout",
    );
    let scan_add_pipeline = create_compute_pipeline(
        device,
        &shader,
        "sort_scan_add_main",
        &[&scan_add_bgl],
        "sort_scan_add_layout",
    );
    let scatter_pipeline = create_compute_pipeline(
        device,
        &shader,
        "sort_scatter_main",
        &[&scatter_bgl],
        "sort_scatter_layout",
    );

    let count_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sort_count_bg"),
        layout: &count_bgl,
        entries: &[
            uniform_binding(0, &uniform_buffer),
            storage_binding(1, &src_keys),
            storage_binding(2, &counts),
            storage_binding(6, &total_keys),
        ],
    });
    let reduce_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sort_reduce_bg"),
        layout: &reduce_bgl,
        entries: &[
            uniform_binding(0, &uniform_buffer),
            storage_binding(1, &counts),
            storage_binding(2, &reduced),
            storage_binding(6, &total_keys),
        ],
    });
    let alt_keys = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_alt_keys"),
        size: std::mem::size_of_val(keys) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let alt_values = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort_alt_values"),
        size: std::mem::size_of_val(values) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let scatter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sort_scatter_bg"),
        layout: &scatter_bgl,
        entries: &[
            uniform_binding(0, &uniform_buffer),
            storage_binding(1, &src_keys),
            storage_binding(2, &src_values),
            storage_binding(3, &counts),
            storage_binding(4, &alt_keys),
            storage_binding(5, &alt_values),
            storage_binding(6, &total_keys),
        ],
    });

    let bits = (u32::BITS - keys.iter().copied().max().unwrap_or(0).leading_zeros()).max(1);
    let pass_count = bits.div_ceil(4).max(1);
    let scatter_bg_alt = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sort_scatter_bg_alt"),
        layout: &scatter_bgl,
        entries: &[
            uniform_binding(0, &uniform_buffer),
            storage_binding(1, &alt_keys),
            storage_binding(2, &alt_values),
            storage_binding(3, &counts),
            storage_binding(4, &src_keys),
            storage_binding(5, &src_values),
            storage_binding(6, &total_keys),
        ],
    });

    let count_bg_alt = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sort_count_bg_alt"),
        layout: &count_bgl,
        entries: &[
            uniform_binding(0, &uniform_buffer),
            storage_binding(1, &alt_keys),
            storage_binding(2, &counts),
            storage_binding(6, &total_keys),
        ],
    });

    for pass_index in 0..pass_count {
        queue.write_buffer(
            &uniform_buffer,
            0,
            bytemuck::bytes_of(&SortUniformBuffer {
                shift: pass_index * 4,
                total_keys_unused: 0,
                pad: [0, 0],
            }),
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_dynamic_sort_test_encoder"),
        });
        let (count_bg_for_pass, scatter_bg_for_pass, count_dispatch, reduce_dispatch) =
            if pass_index % 2 == 0 {
                (&count_bg, &scatter_bg, num_wgs, num_reduce_wgs)
            } else {
                (&count_bg_alt, &scatter_bg_alt, num_wgs, num_reduce_wgs)
            };
        let scan_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sort_scan_uniform"),
            contents: bytemuck::bytes_of(&ScanUniformBuffer {
                total_selected: num_reduce_wgs,
                block_count: num_reduce_blocks,
                pad: [0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let scan_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort_scan_bg"),
            layout: &scan_bgl,
            entries: &[
                storage_binding(16, &reduced),
                storage_binding(17, &reduced_offsets),
                storage_binding(18, &reduced_block_offsets),
                uniform_binding(19, &scan_uniform_buffer),
            ],
        });
        let scan_block_sums_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort_scan_block_sums_bg"),
            layout: &scan_block_sums_bgl,
            entries: &[
                storage_binding(24, &reduced_block_offsets),
                storage_binding(25, &reduced_totals),
                uniform_binding(26, &scan_uniform_buffer),
            ],
        });
        let scan_compose_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort_scan_compose_bg"),
            layout: &scan_compose_bgl,
            entries: &[
                storage_binding(8, &reduced_offsets),
                storage_binding(9, &reduced_block_offsets),
                storage_binding(10, &reduced),
                uniform_binding(11, &scan_uniform_buffer),
            ],
        });
        let scan_add_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort_scan_add_bg"),
            layout: &scan_add_bgl,
            entries: &[
                uniform_binding(0, &uniform_buffer),
                storage_binding(1, &reduced),
                storage_binding(2, &counts),
                storage_binding(6, &total_keys),
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_dynamic_sort_test_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&count_pipeline);
            pass.set_bind_group(0, count_bg_for_pass, &[]);
            pass.dispatch_workgroups(count_dispatch, 1, 1);

            pass.set_pipeline(&reduce_pipeline);
            pass.set_bind_group(0, &reduce_bg, &[]);
            pass.dispatch_workgroups(reduce_dispatch, 1, 1);

            pass.set_pipeline(&scan_pipeline);
            pass.set_bind_group(0, &scan_bg, &[]);
            pass.dispatch_workgroups(num_reduce_blocks, 1, 1);

            pass.set_pipeline(&scan_block_sums_pipeline);
            pass.set_bind_group(0, &scan_block_sums_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&scan_compose_pipeline);
            pass.set_bind_group(0, &scan_compose_bg, &[]);
            pass.dispatch_workgroups(num_reduce_wgs.div_ceil(256).max(1), 1, 1);

            pass.set_pipeline(&scan_add_pipeline);
            pass.set_bind_group(0, &scan_add_bg, &[]);
            pass.dispatch_workgroups(reduce_dispatch, 1, 1);

            pass.set_pipeline(&scatter_pipeline);
            pass.set_bind_group(0, scatter_bg_for_pass, &[]);
            pass.dispatch_workgroups(count_dispatch, 1, 1);
        }
        queue.submit(Some(encoder.finish()));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll should succeed");
    }

    let final_keys = if pass_count % 2 == 1 {
        &alt_keys
    } else {
        &src_keys
    };
    let final_values = if pass_count % 2 == 1 {
        &alt_values
    } else {
        &src_values
    };
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gaussian_dynamic_sort_test_readback_encoder"),
    });
    let out_keys_readback = readback_buffer(
        device,
        &mut encoder,
        final_keys,
        std::mem::size_of_val(keys),
    );
    let out_values_readback = readback_buffer(
        device,
        &mut encoder,
        final_values,
        std::mem::size_of_val(values),
    );
    queue.submit(Some(encoder.finish()));

    let sorted_keys: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(device, &out_keys_readback)).to_vec();
    let sorted_values: Vec<u32> =
        bytemuck::cast_slice(&read_buffer_blocking(device, &out_values_readback)).to_vec();
    (sorted_keys, sorted_values)
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    bind_group_layouts: &[&wgpu::BindGroupLayout],
    label: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts,
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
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
        label: Some("sort_readback"),
        size: size as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(src, 0, &dst, 0, size as u64);
    dst
}

fn compaction_block_count(required: usize) -> usize {
    required.max(1).div_ceil(512)
}

fn next_block_capacity(required: usize) -> usize {
    compaction_block_count(required).next_power_of_two().max(1)
}
