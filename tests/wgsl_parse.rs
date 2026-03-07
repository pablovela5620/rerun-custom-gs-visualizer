#[test]
fn gaussian_project_shader_parses() {
    naga::front::wgsl::parse_str(include_str!("../shader/gaussian_project.wgsl"))
        .expect("gaussian_project.wgsl should parse");
}
