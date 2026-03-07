struct VsOut {
    @builtin(position) position: vec4f,
};

@group(1) @binding(0) var raster_color: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f(-1.0, 3.0),
        vec2f(3.0, -1.0),
    );
    var out: VsOut;
    out.position = vec4f(positions[vertex_index], 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let dims = textureDimensions(raster_color, 0);
    let pixel = clamp(vec2i(position.xy), vec2i(0, 0), vec2i(dims) - vec2i(1, 1));
    return textureLoad(raster_color, pixel, 0);
}
