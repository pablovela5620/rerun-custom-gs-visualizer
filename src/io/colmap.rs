//! Minimal COLMAP text loader for camera and sparse-point overlays.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};

use crate::camera::normalize_quat_or_identity;

#[derive(Clone, Debug)]
pub struct ColmapCamera {
    pub id: u32,
    pub model: String,
    pub width: u32,
    pub height: u32,
    pub params: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ColmapImage {
    pub id: u32,
    pub camera_id: u32,
    pub name: String,
    pub world_from_camera_translation: Vec3,
    pub world_from_camera_rotation: Quat,
}

#[derive(Clone, Debug)]
pub struct ColmapPoint3D {
    pub id: u64,
    pub position: Vec3,
    pub color: [u8; 3],
}

#[derive(Clone, Debug, Default)]
pub struct ColmapScene {
    /// Parsed camera intrinsics by camera id.
    pub cameras: Vec<ColmapCamera>,
    /// Parsed image records, including world-space pose conversion.
    pub images: Vec<ColmapImage>,
    /// Sparse 3D points.
    pub points3d: Vec<ColmapPoint3D>,
    /// Image root used to locate source images for optional logging.
    pub image_root: Option<PathBuf>,
}

#[derive(Debug, thiserror::Error)]
pub enum ColmapLoadError {
    #[error("missing COLMAP file: {0}")]
    MissingFile(String),
    #[error("failed reading COLMAP file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("unsupported camera model `{0}`")]
    UnsupportedCameraModel(String),
    #[error("malformed COLMAP text file {0}")]
    Parse(String),
}

pub fn load_colmap_text(
    folder: impl AsRef<Path>,
    explicit_image_root: Option<PathBuf>,
) -> Result<ColmapScene, ColmapLoadError> {
    let folder = folder.as_ref();
    let cameras_path = folder.join("cameras.txt");
    let images_path = folder.join("images.txt");
    let points_path = folder.join("points3D.txt");

    if !cameras_path.is_file() {
        return Err(ColmapLoadError::MissingFile(
            cameras_path.display().to_string(),
        ));
    }
    if !images_path.is_file() {
        return Err(ColmapLoadError::MissingFile(
            images_path.display().to_string(),
        ));
    }
    if !points_path.is_file() {
        return Err(ColmapLoadError::MissingFile(
            points_path.display().to_string(),
        ));
    }

    let cameras = parse_cameras_txt(&cameras_path)?;
    let images = parse_images_txt(&images_path)?;
    let points3d = parse_points3d_txt(&points_path)?;

    let image_root = explicit_image_root.or_else(|| {
        let candidate = folder.join("images");
        candidate.is_dir().then_some(candidate)
    });

    Ok(ColmapScene {
        cameras,
        images,
        points3d,
        image_root,
    })
}

pub fn intrinsics_from_camera(
    camera: &ColmapCamera,
) -> Result<(glam::Vec2, glam::Vec2), ColmapLoadError> {
    let params = &camera.params;
    let (fx, fy, cx, cy) = match camera.model.as_str() {
        "SIMPLE_PINHOLE" => (params[0], params[0], params[1], params[2]),
        "PINHOLE" => (params[0], params[1], params[2], params[3]),
        "SIMPLE_RADIAL" => (params[0], params[0], params[1], params[2]),
        "RADIAL" => (params[0], params[0], params[1], params[2]),
        "OPENCV" => (params[0], params[1], params[2], params[3]),
        other => return Err(ColmapLoadError::UnsupportedCameraModel(other.to_owned())),
    };

    Ok((
        glam::vec2(fx as f32, fy as f32),
        glam::vec2(cx as f32, cy as f32),
    ))
}

pub fn cameras_by_id(scene: &ColmapScene) -> HashMap<u32, &ColmapCamera> {
    scene
        .cameras
        .iter()
        .map(|camera| (camera.id, camera))
        .collect()
}

fn parse_cameras_txt(path: &Path) -> Result<Vec<ColmapCamera>, ColmapLoadError> {
    let contents = fs::read_to_string(path).map_err(|source| ColmapLoadError::Io {
        path: path.display().to_string(),
        source,
    })?;

    let mut cameras = Vec::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 5 {
            return Err(ColmapLoadError::Parse(format!(
                "{}: not enough camera fields",
                path.display()
            )));
        }

        let id = parse(tokens[0], path)?;
        let model = tokens[1].to_owned();
        let width = parse(tokens[2], path)?;
        let height = parse(tokens[3], path)?;
        let mut params = Vec::with_capacity(tokens.len() - 4);
        for token in &tokens[4..] {
            params.push(parse(token, path)?);
        }

        cameras.push(ColmapCamera {
            id,
            model,
            width,
            height,
            params,
        });
    }

    Ok(cameras)
}

fn parse_images_txt(path: &Path) -> Result<Vec<ColmapImage>, ColmapLoadError> {
    let contents = fs::read_to_string(path).map_err(|source| ColmapLoadError::Io {
        path: path.display().to_string(),
        source,
    })?;

    let lines: Vec<&str> = contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();

    let mut images = Vec::new();
    for pair in lines.chunks(2) {
        let line = pair[0];
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 10 {
            return Err(ColmapLoadError::Parse(format!(
                "{}: malformed image line",
                path.display()
            )));
        }

        let id = parse(tokens[0], path)?;
        let qw: f32 = parse(tokens[1], path)?;
        let qx: f32 = parse(tokens[2], path)?;
        let qy: f32 = parse(tokens[3], path)?;
        let qz: f32 = parse(tokens[4], path)?;
        let tx: f32 = parse(tokens[5], path)?;
        let ty: f32 = parse(tokens[6], path)?;
        let tz: f32 = parse(tokens[7], path)?;
        let camera_id = parse(tokens[8], path)?;
        let name = tokens[9].to_owned();

        let camera_from_world_rotation =
            normalize_quat_or_identity(Quat::from_xyzw(qx, qy, qz, qw));
        let camera_from_world_translation = Vec3::new(tx, ty, tz);
        let world_from_camera_rotation = camera_from_world_rotation.inverse();
        let world_from_camera_translation =
            -(world_from_camera_rotation * camera_from_world_translation);

        images.push(ColmapImage {
            id,
            camera_id,
            name,
            world_from_camera_translation,
            world_from_camera_rotation,
        });
    }

    Ok(images)
}

fn parse_points3d_txt(path: &Path) -> Result<Vec<ColmapPoint3D>, ColmapLoadError> {
    let contents = fs::read_to_string(path).map_err(|source| ColmapLoadError::Io {
        path: path.display().to_string(),
        source,
    })?;

    let mut points = Vec::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 7 {
            return Err(ColmapLoadError::Parse(format!(
                "{}: malformed point line",
                path.display()
            )));
        }

        points.push(ColmapPoint3D {
            id: parse(tokens[0], path)?,
            position: Vec3::new(
                parse(tokens[1], path)?,
                parse(tokens[2], path)?,
                parse(tokens[3], path)?,
            ),
            color: [
                parse(tokens[4], path)?,
                parse(tokens[5], path)?,
                parse(tokens[6], path)?,
            ],
        });
    }

    Ok(points)
}

fn parse<T: std::str::FromStr>(token: &str, path: &Path) -> Result<T, ColmapLoadError> {
    token.parse::<T>().map_err(|_err| {
        ColmapLoadError::Parse(format!(
            "{}: failed parsing token `{}`",
            path.display(),
            token
        ))
    })
}
