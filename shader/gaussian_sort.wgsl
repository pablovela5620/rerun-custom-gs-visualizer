struct SortUniformBuffer {
    shift: u32,
    total_keys: u32,
    pad: vec2u,
};

@group(0) @binding(0) var<uniform> sort_uniforms: SortUniformBuffer;

const WG: u32 = 256u;
const BITS_PER_PASS: u32 = 4u;
const BIN_COUNT: u32 = 1u << BITS_PER_PASS;
const ELEMENTS_PER_THREAD: u32 = 4u;
const BLOCK_SIZE: u32 = WG * ELEMENTS_PER_THREAD;

fn div_ceil(a: u32, b: u32) -> u32 {
    return (a + b - 1u) / b;
}

fn get_workgroup_id(wid: vec3u, num_wgs: vec3u) -> u32 {
    return wid.x + wid.y * num_wgs.x;
}

@group(0) @binding(1) var<storage, read> sort_src_keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> sort_counts: array<u32>;

var<workgroup> histogram: array<atomic<u32>, BIN_COUNT>;

@compute
@workgroup_size(WG, 1, 1)
fn sort_count_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let num_keys = sort_uniforms.total_keys;
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let group_id = get_workgroup_id(wid, num_workgroups);

    if group_id >= num_wgs {
        return;
    }

    if local_id.x < BIN_COUNT {
        histogram[local_id.x] = 0u;
    }
    workgroupBarrier();

    let wg_block_start = BLOCK_SIZE * group_id;
    var data_index = wg_block_start + local_id.x;

    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        if data_index < num_keys {
            let local_key = (sort_src_keys[data_index] >> sort_uniforms.shift) & 0xfu;
            atomicAdd(&histogram[local_key], 1u);
        }
        data_index += WG;
    }

    workgroupBarrier();
    if local_id.x < BIN_COUNT {
        sort_counts[local_id.x * num_wgs + group_id] = histogram[local_id.x];
    }
}

@group(0) @binding(1) var<storage, read> reduce_counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> reduce_out: array<u32>;

var<workgroup> reduce_sums: array<u32, WG>;

@compute
@workgroup_size(WG, 1, 1)
fn sort_reduce_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let num_keys = sort_uniforms.total_keys;
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);
    let group_id = get_workgroup_id(wid, num_workgroups);

    if group_id >= num_reduce_wgs {
        return;
    }

    let num_reduce_wg_per_bin = num_reduce_wgs / BIN_COUNT;
    let bin_id = group_id / num_reduce_wg_per_bin;
    let bin_offset = bin_id * num_wgs;
    let base_index = (group_id % num_reduce_wg_per_bin) * BLOCK_SIZE;
    var sum = 0u;
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let data_index = base_index + i * WG + local_id.x;
        if data_index < num_wgs {
            sum += reduce_counts[bin_offset + data_index];
        }
    }
    reduce_sums[local_id.x] = sum;
    for (var i = 0u; i < 8u; i++) {
        workgroupBarrier();
        if local_id.x < ((WG / 2u) >> i) {
            sum += reduce_sums[local_id.x + ((WG / 2u) >> i)];
            reduce_sums[local_id.x] = sum;
        }
    }
    if local_id.x == 0u {
        reduce_out[group_id] = sum;
    }
}

@group(0) @binding(1) var<storage, read_write> scan_reduced: array<u32>;

var<workgroup> scan_sums: array<u32, WG>;
var<workgroup> scan_lds: array<array<u32, WG>, ELEMENTS_PER_THREAD>;

@compute
@workgroup_size(WG, 1, 1)
fn sort_scan_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let num_keys = sort_uniforms.total_keys;
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);

    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let data_index = i * WG + local_id.x;
        let col = (i * WG + local_id.x) / ELEMENTS_PER_THREAD;
        let row = (i * WG + local_id.x) % ELEMENTS_PER_THREAD;
        scan_lds[row][col] = select(0u, scan_reduced[data_index], data_index < num_reduce_wgs);
    }
    workgroupBarrier();

    var sum = 0u;
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let tmp = scan_lds[i][local_id.x];
        scan_lds[i][local_id.x] = sum;
        sum += tmp;
    }
    scan_sums[local_id.x] = sum;
    for (var i = 0u; i < 8u; i++) {
        workgroupBarrier();
        if local_id.x >= (1u << i) {
            sum += scan_sums[local_id.x - (1u << i)];
        }
        workgroupBarrier();
        scan_sums[local_id.x] = sum;
    }
    workgroupBarrier();

    sum = 0u;
    if local_id.x > 0u {
        sum = scan_sums[local_id.x - 1u];
    }
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        scan_lds[i][local_id.x] += sum;
    }
    workgroupBarrier();

    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let data_index = i * WG + local_id.x;
        let col = (i * WG + local_id.x) / ELEMENTS_PER_THREAD;
        let row = (i * WG + local_id.x) % ELEMENTS_PER_THREAD;
        if data_index < num_reduce_wgs {
            scan_reduced[data_index] = scan_lds[row][col];
        }
    }
}

@group(0) @binding(1) var<storage, read> scan_add_reduced: array<u32>;
@group(0) @binding(2) var<storage, read_write> scan_add_counts: array<u32>;

var<workgroup> scan_add_sums: array<u32, WG>;
var<workgroup> scan_add_lds: array<array<u32, WG>, ELEMENTS_PER_THREAD>;

@compute
@workgroup_size(WG, 1, 1)
fn sort_scan_add_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let num_keys = sort_uniforms.total_keys;
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let num_reduce_wgs = BIN_COUNT * div_ceil(num_wgs, BLOCK_SIZE);
    let group_id = get_workgroup_id(wid, num_workgroups);

    if group_id >= num_reduce_wgs {
        return;
    }

    let num_reduce_wg_per_bin = num_reduce_wgs / BIN_COUNT;
    let bin_id = group_id / num_reduce_wg_per_bin;
    let bin_offset = bin_id * num_wgs;
    let base_index = (group_id % num_reduce_wg_per_bin) * ELEMENTS_PER_THREAD * WG;

    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let data_index = base_index + i * WG + local_id.x;
        let col = (i * WG + local_id.x) / ELEMENTS_PER_THREAD;
        let row = (i * WG + local_id.x) % ELEMENTS_PER_THREAD;
        scan_add_lds[row][col] = scan_add_counts[bin_offset + data_index];
    }
    workgroupBarrier();

    var sum = 0u;
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let tmp = scan_add_lds[i][local_id.x];
        scan_add_lds[i][local_id.x] = sum;
        sum += tmp;
    }
    scan_add_sums[local_id.x] = sum;
    for (var i = 0u; i < 8u; i++) {
        workgroupBarrier();
        if local_id.x >= (1u << i) {
            sum += scan_add_sums[local_id.x - (1u << i)];
        }
        workgroupBarrier();
        scan_add_sums[local_id.x] = sum;
    }
    workgroupBarrier();

    sum = scan_add_reduced[group_id];
    if local_id.x > 0u {
        sum += scan_add_sums[local_id.x - 1u];
    }
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        scan_add_lds[i][local_id.x] += sum;
    }
    workgroupBarrier();

    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        let data_index = base_index + i * WG + local_id.x;
        let col = (i * WG + local_id.x) / ELEMENTS_PER_THREAD;
        let row = (i * WG + local_id.x) % ELEMENTS_PER_THREAD;
        if data_index < num_wgs {
            scan_add_counts[bin_offset + data_index] = scan_add_lds[row][col];
        }
    }
}

@group(0) @binding(1) var<storage, read> scatter_src_keys: array<u32>;
@group(0) @binding(2) var<storage, read> scatter_src_values: array<u32>;
@group(0) @binding(3) var<storage, read> scatter_counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> scatter_out_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> scatter_out_values: array<u32>;

var<workgroup> scatter_lds_sums: array<u32, WG>;
var<workgroup> scatter_lds_scratch: array<u32, WG>;
var<workgroup> scatter_bin_offset_cache: array<u32, WG>;
var<workgroup> scatter_local_histogram: array<atomic<u32>, BIN_COUNT>;

@compute
@workgroup_size(WG, 1, 1)
fn sort_scatter_main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let num_keys = sort_uniforms.total_keys;
    let num_wgs = div_ceil(num_keys, BLOCK_SIZE);
    let group_id = get_workgroup_id(wid, num_workgroups);
    if group_id >= num_wgs {
        return;
    }

    if local_id.x < BIN_COUNT {
        scatter_bin_offset_cache[local_id.x] = scatter_counts[local_id.x * num_wgs + group_id];
    }
    workgroupBarrier();

    let wg_block_start = BLOCK_SIZE * group_id;
    let block_index = wg_block_start + local_id.x;
    var data_index = block_index;
    for (var i = 0u; i < ELEMENTS_PER_THREAD; i++) {
        if local_id.x < BIN_COUNT {
            scatter_local_histogram[local_id.x] = 0u;
        }
        var local_key = 0xffffffffu;
        var local_value = 0xffffffffu;

        if data_index < num_keys {
            local_key = scatter_src_keys[data_index];
            local_value = scatter_src_values[data_index];
        }

        for (var bit_shift = 0u; bit_shift < BITS_PER_PASS; bit_shift += 2u) {
            let key_index = (local_key >> sort_uniforms.shift) & 0xfu;
            let bit_key = (key_index >> bit_shift) & 3u;
            var packed_histogram = 1u << (bit_key * 8u);
            var sum = packed_histogram;
            scatter_lds_scratch[local_id.x] = sum;
            for (var j = 0u; j < 8u; j++) {
                workgroupBarrier();
                if local_id.x >= (1u << j) {
                    sum += scatter_lds_scratch[local_id.x - (1u << j)];
                }
                workgroupBarrier();
                scatter_lds_scratch[local_id.x] = sum;
            }
            workgroupBarrier();
            packed_histogram = scatter_lds_scratch[WG - 1u];
            packed_histogram =
                (packed_histogram << 8u) + (packed_histogram << 16u) + (packed_histogram << 24u);
            var local_sum = packed_histogram;
            if local_id.x > 0u {
                local_sum += scatter_lds_scratch[local_id.x - 1u];
            }
            let key_offset = (local_sum >> (bit_key * 8u)) & 0xffu;

            scatter_lds_sums[key_offset] = local_key;
            workgroupBarrier();
            local_key = scatter_lds_sums[local_id.x];
            workgroupBarrier();

            scatter_lds_sums[key_offset] = local_value;
            workgroupBarrier();
            local_value = scatter_lds_sums[local_id.x];
            workgroupBarrier();
        }

        let key_index = (local_key >> sort_uniforms.shift) & 0xfu;
        atomicAdd(&scatter_local_histogram[key_index], 1u);
        workgroupBarrier();

        var histogram_local_sum = 0u;
        if local_id.x < BIN_COUNT {
            histogram_local_sum = scatter_local_histogram[local_id.x];
        }
        var histogram_prefix_sum = histogram_local_sum;
        if local_id.x < BIN_COUNT {
            scatter_lds_scratch[local_id.x] = histogram_prefix_sum;
        }
        for (var j = 0u; j < 4u; j++) {
            workgroupBarrier();
            if local_id.x >= (1u << j) && local_id.x < BIN_COUNT {
                histogram_prefix_sum += scatter_lds_scratch[local_id.x - (1u << j)];
            }
            workgroupBarrier();
            if local_id.x < BIN_COUNT {
                scatter_lds_scratch[local_id.x] = histogram_prefix_sum;
            }
        }

        let global_offset = scatter_bin_offset_cache[key_index];
        workgroupBarrier();
        var local_offset = local_id.x;
        if key_index > 0u {
            local_offset -= scatter_lds_scratch[key_index - 1u];
        }
        let total_offset = global_offset + local_offset;
        if total_offset < num_keys {
            scatter_out_keys[total_offset] = local_key;
            scatter_out_values[total_offset] = local_value;
        }
        if local_id.x < BIN_COUNT {
            scatter_bin_offset_cache[local_id.x] += scatter_local_histogram[local_id.x];
        }
        workgroupBarrier();
        data_index += WG;
    }
}
