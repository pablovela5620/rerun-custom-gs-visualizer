use std::path::{Path, PathBuf};

use anyhow::Context as _;
use brush_process::burn_init_setup;
use brush_render::{
    MainBackend, TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, render_splats},
};
use brush_serde::load_splat_from_ply;
use burn::Tensor;
use clap::Parser;
use glam::{Mat3, Quat, Vec2, Vec3};
use image::{Rgba, RgbaImage};
use serde::Deserialize;
use tokio::fs::File;

#[derive(Parser, Debug)]
#[command(about = "Render a Gaussian PLY offscreen using Brush's renderer")]
struct Args {
    #[arg(long)]
    ply: PathBuf,

    #[arg(long)]
    camera_preset: PathBuf,

    #[arg(long)]
    output: PathBuf,

    #[arg(long, default_value_t = 960)]
    width: u32,

    #[arg(long, default_value_t = 540)]
    height: u32,
}

#[derive(Deserialize)]
struct CameraPresetFile {
    position: [f32; 3],
    look_target: [f32; 3],
    up: [f32; 3],
    fov_y_degrees: f64,
}

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    let args = Args::parse();
    let preset = load_camera_preset(&args.camera_preset)?;
    let camera = brush_camera_from_preset(&preset, args.width, args.height);

    let device = burn_init_setup().await;
    let file = File::open(&args.ply)
        .await
        .with_context(|| format!("failed to open {}", args.ply.display()))?;
    let splat = load_splat_from_ply(file, None)
        .await
        .with_context(|| format!("failed to load {}", args.ply.display()))?;
    let render_mode = splat.meta.render_mode.unwrap_or(SplatRenderMode::Default);
    let splats = splat.data.into_splats::<MainBackend>(&device, render_mode);

    let (image, _aux) = render_splats(
        splats,
        &camera,
        glam::uvec2(args.width, args.height),
        Vec3::ZERO,
        None,
        TextureMode::Float,
    )
    .await;

    save_tensor_rgba_png(&args.output, args.width, args.height, image)
        .with_context(|| format!("failed to write {}", args.output.display()))?;

    println!(
        "Rendered {} to {} ({}x{})",
        args.ply.display(),
        args.output.display(),
        args.width,
        args.height
    );
    Ok(())
}

fn load_camera_preset(path: &Path) -> Result<CameraPresetFile, anyhow::Error> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read camera preset {}", path.display()))?;
    let preset: CameraPresetFile = serde_json::from_str(&contents)
        .with_context(|| format!("failed to parse camera preset {}", path.display()))?;

    let position = Vec3::from_array(preset.position);
    let look_target = Vec3::from_array(preset.look_target);
    let up = Vec3::from_array(preset.up);

    anyhow::ensure!(
        position.is_finite() && look_target.is_finite() && up.is_finite(),
        "camera preset {} contains non-finite values",
        path.display()
    );
    anyhow::ensure!(
        position.distance_squared(look_target) > 1e-6,
        "camera preset {} has identical position and look_target",
        path.display()
    );
    anyhow::ensure!(
        up.length_squared() > 1e-6,
        "camera preset {} has a zero up vector",
        path.display()
    );
    anyhow::ensure!(
        preset.fov_y_degrees > 1.0 && preset.fov_y_degrees < 179.0,
        "camera preset {} has an invalid fov_y_degrees",
        path.display()
    );

    Ok(preset)
}

fn brush_camera_from_preset(preset: &CameraPresetFile, width: u32, height: u32) -> Camera {
    let position = Vec3::from_array(preset.position);
    let look_target = Vec3::from_array(preset.look_target);
    let forward = (look_target - position).normalize_or_zero();
    let up_hint = Vec3::from_array(preset.up).normalize_or_zero();
    let right = forward.cross(up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let rotation = Quat::from_mat3(&Mat3::from_cols(right, -up, forward)).normalize();

    let fov_y = preset.fov_y_degrees.to_radians();
    let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
    let fov_x = 2.0 * (aspect * (fov_y * 0.5).tan()).atan();

    Camera::new(position, rotation, fov_x, fov_y, Vec2::splat(0.5))
}

fn save_tensor_rgba_png(
    output_path: &Path,
    width: u32,
    height: u32,
    image: Tensor<MainBackend, 3>,
) -> Result<(), anyhow::Error> {
    let [tensor_height, tensor_width, tensor_channels] = image.dims();
    anyhow::ensure!(
        tensor_width == width as usize && tensor_height == height as usize && tensor_channels == 4,
        "unexpected Brush image tensor shape: got [{tensor_height}, {tensor_width}, {tensor_channels}], expected [{height}, {width}, 4]",
    );

    let pixels = image
        .into_data()
        .into_vec::<f32>()
        .map_err(|_| anyhow::anyhow!("failed to read Brush image tensor as f32"))?;
    let mut out = RgbaImage::new(width, height);

    for (pixel, rgba) in out.pixels_mut().zip(pixels.chunks_exact(4)) {
        *pixel = Rgba([
            (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ]);
    }

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    out.save(output_path)?;
    Ok(())
}
