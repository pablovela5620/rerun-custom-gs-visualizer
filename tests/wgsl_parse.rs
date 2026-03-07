#[test]
fn gaussian_project_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_project.wgsl"))
        .expect("gaussian_project.wgsl should parse");
}

#[test]
fn gaussian_map_intersections_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_map_intersections.wgsl"))
        .expect("gaussian_map_intersections.wgsl should parse");
}

#[test]
fn gaussian_project_forward_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_project_forward.wgsl"))
        .expect("gaussian_project_forward.wgsl should parse");
}

#[test]
fn gaussian_sort_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_sort.wgsl"))
        .expect("gaussian_sort.wgsl should parse");
}

#[test]
fn gaussian_dynamic_sort_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_dynamic_sort.wgsl"))
        .expect("gaussian_dynamic_sort.wgsl should parse");
}

#[test]
fn gaussian_tile_offsets_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_tile_offsets.wgsl"))
        .expect("gaussian_tile_offsets.wgsl should parse");
}

#[test]
fn gaussian_raster_tiles_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_raster_tiles.wgsl"))
        .expect("gaussian_raster_tiles.wgsl should parse");
}

#[test]
fn gaussian_composite_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_composite.wgsl"))
        .expect("gaussian_composite.wgsl should parse");
}
