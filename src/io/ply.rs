//! Static Gaussian `.ply` loader.
//!
//! The loader is intentionally format-specific: it supports the common GraphDECO / Brush layout
//! and converts everything into [`GaussianSet`].

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;

use glam::{Quat, Vec3};

use crate::camera::normalize_quat_or_identity;
use crate::scene::{GaussianMetadata, GaussianSet, ShCoefficients};
use crate::sh::sh_dc_to_rgb;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Debug, thiserror::Error)]
pub enum PlyLoadError {
    #[error("failed to read PLY file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid PLY header: {0}")]
    Header(String),
    #[error("unsupported PLY format: {0}")]
    Unsupported(String),
    #[error("malformed PLY data: {0}")]
    Data(String),
}

#[derive(Clone, Copy, Debug)]
enum PlyFormat {
    Ascii,
    BinaryLittleEndian,
}

#[derive(Clone, Copy, Debug)]
enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

#[derive(Clone, Debug)]
struct Property {
    name: String,
    scalar_type: ScalarType,
}

#[derive(Clone, Debug)]
struct PlyHeader {
    format: PlyFormat,
    vertex_count: usize,
    properties: Vec<Property>,
    data_offset: usize,
}

#[derive(Clone, Debug, Default)]
struct RowAccumulator {
    // Values are accumulated property-by-property before being decoded into the canonical scene
    // representation used by the rest of the app.
    position: Vec3,
    log_scale: Vec3,
    rotation_wxyz: [f32; 4],
    opacity: f32,
    color_rgb: Option<[f32; 3]>,
    dc_coeffs: Option<[f32; 3]>,
    sh_rest: BTreeMap<usize, f32>,
}

pub fn load_gaussian_ply(path: impl AsRef<Path>) -> Result<GaussianSet, PlyLoadError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|source| PlyLoadError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let header = parse_header(&bytes)?;

    let mut set = GaussianSet {
        metadata: GaussianMetadata {
            source_label: path.display().to_string(),
            decoded_log_scales: true,
            decoded_logit_opacity: true,
            property_names: header
                .properties
                .iter()
                .map(|property| property.name.clone())
                .collect(),
        },
        ..Default::default()
    };

    let mut sh_coefficients = Vec::new();
    let mut coeffs_per_channel = 1usize;

    match header.format {
        PlyFormat::Ascii => {
            // ASCII is slower but convenient for tiny fixtures and hand-authored test cases.
            let content = std::str::from_utf8(&bytes[header.data_offset..])
                .map_err(|err| PlyLoadError::Data(err.to_string()))?;
            for (row_index, line) in content
                .lines()
                .filter(|line| !line.trim().is_empty())
                .take(header.vertex_count)
                .enumerate()
            {
                let row = parse_ascii_row(row_index, line, &header.properties)?;
                push_row(&mut set, &mut sh_coefficients, &mut coeffs_per_channel, row)?;
            }
        }
        PlyFormat::BinaryLittleEndian => {
            // Real scenes are usually stored in binary little-endian form.
            let mut cursor = Cursor::new(&bytes[header.data_offset..]);
            for row_index in 0..header.vertex_count {
                let row = parse_binary_row(row_index, &mut cursor, &header.properties)?;
                push_row(&mut set, &mut sh_coefficients, &mut coeffs_per_channel, row)?;
            }
        }
    }

    if !sh_coefficients.is_empty() {
        set.sh_coeffs = Some(ShCoefficients {
            coeffs_per_channel,
            coefficients: sh_coefficients,
        });
    }

    set.validate()
        .map_err(|err| PlyLoadError::Data(err.to_string()))?;
    Ok(set)
}

fn parse_header(bytes: &[u8]) -> Result<PlyHeader, PlyLoadError> {
    // We only care about the vertex element. That keeps the loader small and matches the actual
    // Gaussian PLY files consumed by this repo.
    let header_end = bytes
        .windows("end_header\n".len())
        .position(|window| window == b"end_header\n")
        .map(|offset| offset + "end_header\n".len())
        .or_else(|| {
            bytes
                .windows("end_header\r\n".len())
                .position(|window| window == b"end_header\r\n")
                .map(|offset| offset + "end_header\r\n".len())
        })
        .ok_or_else(|| PlyLoadError::Header("missing end_header".to_owned()))?;

    let header_str = std::str::from_utf8(&bytes[..header_end])
        .map_err(|err| PlyLoadError::Header(err.to_string()))?;
    let mut lines = header_str.lines();
    let magic = lines
        .next()
        .ok_or_else(|| PlyLoadError::Header("missing magic".to_owned()))?;
    if magic.trim() != "ply" {
        return Err(PlyLoadError::Header("missing `ply` magic".to_owned()));
    }

    let mut format = None;
    let mut vertex_count = None;
    let mut properties = Vec::new();
    let mut in_vertex = false;

    for line in lines {
        let line = line.trim();
        if line.is_empty() || line == "end_header" || line.starts_with("comment") {
            continue;
        }

        let mut tokens = line.split_whitespace();
        let keyword = tokens.next().unwrap_or_default();
        match keyword {
            "format" => {
                format = Some(match tokens.next().unwrap_or_default() {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLittleEndian,
                    other => return Err(PlyLoadError::Unsupported(other.to_owned())),
                });
            }
            "element" => {
                in_vertex = tokens.next() == Some("vertex");
                if in_vertex {
                    let count = tokens
                        .next()
                        .ok_or_else(|| PlyLoadError::Header("vertex count missing".to_owned()))?;
                    vertex_count = Some(
                        count
                            .parse::<usize>()
                            .map_err(|err| PlyLoadError::Header(err.to_string()))?,
                    );
                }
            }
            "property" if in_vertex => {
                let scalar =
                    parse_scalar_type(tokens.next().ok_or_else(|| {
                        PlyLoadError::Header("property type missing".to_owned())
                    })?)?;
                let name = tokens
                    .next()
                    .ok_or_else(|| PlyLoadError::Header("property name missing".to_owned()))?
                    .to_owned();
                properties.push(Property {
                    name,
                    scalar_type: scalar,
                });
            }
            "property" => {}
            _ => {}
        }
    }

    Ok(PlyHeader {
        format: format.ok_or_else(|| PlyLoadError::Header("missing format".to_owned()))?,
        vertex_count: vertex_count
            .ok_or_else(|| PlyLoadError::Header("missing vertex element".to_owned()))?,
        properties,
        data_offset: header_end,
    })
}

fn parse_scalar_type(token: &str) -> Result<ScalarType, PlyLoadError> {
    match token {
        "char" | "int8" => Ok(ScalarType::I8),
        "uchar" | "uint8" => Ok(ScalarType::U8),
        "short" | "int16" => Ok(ScalarType::I16),
        "ushort" | "uint16" => Ok(ScalarType::U16),
        "int" | "int32" => Ok(ScalarType::I32),
        "uint" | "uint32" => Ok(ScalarType::U32),
        "float" | "float32" => Ok(ScalarType::F32),
        "double" | "float64" => Ok(ScalarType::F64),
        other => Err(PlyLoadError::Unsupported(other.to_owned())),
    }
}

fn parse_ascii_row(
    row_index: usize,
    line: &str,
    properties: &[Property],
) -> Result<RowAccumulator, PlyLoadError> {
    let values: Vec<&str> = line.split_whitespace().collect();
    if values.len() < properties.len() {
        return Err(PlyLoadError::Data(format!(
            "row {} has {} values, expected {}",
            row_index,
            values.len(),
            properties.len()
        )));
    }

    let mut row = RowAccumulator::default();
    row.rotation_wxyz[0] = 1.0;
    row.opacity = 1.0;
    row.color_rgb = Some([1.0, 1.0, 1.0]);

    for (property, token) in properties.iter().zip(values.into_iter()) {
        let value = token
            .parse::<f64>()
            .map_err(|err| PlyLoadError::Data(format!("row {}: {}", row_index, err)))?;
        apply_value(&mut row, property, value as f32);
    }

    Ok(row)
}

fn parse_binary_row(
    row_index: usize,
    cursor: &mut Cursor<&[u8]>,
    properties: &[Property],
) -> Result<RowAccumulator, PlyLoadError> {
    let mut row = RowAccumulator::default();
    row.rotation_wxyz[0] = 1.0;
    row.opacity = 1.0;
    row.color_rgb = Some([1.0, 1.0, 1.0]);

    for property in properties {
        let value = read_scalar(cursor, property.scalar_type).map_err(|err| {
            PlyLoadError::Data(format!(
                "row {}: failed reading {}: {}",
                row_index, property.name, err
            ))
        })?;
        apply_value(&mut row, property, value);
    }

    Ok(row)
}

fn read_scalar(cursor: &mut Cursor<&[u8]>, scalar_type: ScalarType) -> std::io::Result<f32> {
    let mut bytes = [0u8; 8];
    match scalar_type {
        ScalarType::I8 => {
            cursor.read_exact(&mut bytes[..1])?;
            Ok(i8::from_le_bytes([bytes[0]]) as f32)
        }
        ScalarType::U8 => {
            cursor.read_exact(&mut bytes[..1])?;
            Ok(bytes[0] as f32)
        }
        ScalarType::I16 => {
            cursor.read_exact(&mut bytes[..2])?;
            Ok(i16::from_le_bytes(bytes[..2].try_into().unwrap()) as f32)
        }
        ScalarType::U16 => {
            cursor.read_exact(&mut bytes[..2])?;
            Ok(u16::from_le_bytes(bytes[..2].try_into().unwrap()) as f32)
        }
        ScalarType::I32 => {
            cursor.read_exact(&mut bytes[..4])?;
            Ok(i32::from_le_bytes(bytes[..4].try_into().unwrap()) as f32)
        }
        ScalarType::U32 => {
            cursor.read_exact(&mut bytes[..4])?;
            Ok(u32::from_le_bytes(bytes[..4].try_into().unwrap()) as f32)
        }
        ScalarType::F32 => {
            cursor.read_exact(&mut bytes[..4])?;
            Ok(f32::from_le_bytes(bytes[..4].try_into().unwrap()))
        }
        ScalarType::F64 => {
            cursor.read_exact(&mut bytes[..8])?;
            Ok(f64::from_le_bytes(bytes).clamp(f32::MIN as f64, f32::MAX as f64) as f32)
        }
    }
}

fn apply_value(row: &mut RowAccumulator, property: &Property, value: f32) {
    // Property names follow the de-facto GraphDECO / Brush naming conventions rather than a formal
    // spec, so this mapping is intentionally explicit.
    match property.name.as_str() {
        "x" => row.position.x = value,
        "y" => row.position.y = value,
        "z" => row.position.z = value,
        "scale_0" => row.log_scale.x = value,
        "scale_1" => row.log_scale.y = value,
        "scale_2" => row.log_scale.z = value,
        "opacity" => row.opacity = value,
        "rot_0" => row.rotation_wxyz[0] = value,
        "rot_1" => row.rotation_wxyz[1] = value,
        "rot_2" => row.rotation_wxyz[2] = value,
        "rot_3" => row.rotation_wxyz[3] = value,
        "f_dc_0" => row.dc_coeffs.get_or_insert([0.0; 3])[0] = value,
        "f_dc_1" => row.dc_coeffs.get_or_insert([0.0; 3])[1] = value,
        "f_dc_2" => row.dc_coeffs.get_or_insert([0.0; 3])[2] = value,
        "red" | "r" => {
            row.color_rgb.get_or_insert([1.0; 3])[0] = normalize_color(value, property.scalar_type)
        }
        "green" | "g" => {
            row.color_rgb.get_or_insert([1.0; 3])[1] = normalize_color(value, property.scalar_type)
        }
        "blue" | "b" => {
            row.color_rgb.get_or_insert([1.0; 3])[2] = normalize_color(value, property.scalar_type)
        }
        other if other.starts_with("f_rest_") => {
            if let Ok(index) = other.trim_start_matches("f_rest_").parse::<usize>() {
                row.sh_rest.insert(index, value);
            }
        }
        _ => {}
    }
}

fn normalize_color(value: f32, scalar_type: ScalarType) -> f32 {
    match scalar_type {
        ScalarType::U8 => (value / 255.0).clamp(0.0, 1.0),
        ScalarType::U16 => (value / 65535.0).clamp(0.0, 1.0),
        _ => value.clamp(0.0, 1.0),
    }
}

fn push_row(
    set: &mut GaussianSet,
    sh_coefficients: &mut Vec<f32>,
    coeffs_per_channel: &mut usize,
    row: RowAccumulator,
) -> Result<(), PlyLoadError> {
    // Decode one raw row into the canonical Gaussian parameterization used everywhere else.
    let quat = normalize_quat_or_identity(Quat::from_xyzw(
        row.rotation_wxyz[1],
        row.rotation_wxyz[2],
        row.rotation_wxyz[3],
        row.rotation_wxyz[0],
    ));

    let scales = row.log_scale.exp();
    let color_rgb = if let Some(dc_coeffs) = row.dc_coeffs {
        sh_dc_to_rgb(dc_coeffs)
    } else {
        row.color_rgb.unwrap_or([1.0, 1.0, 1.0])
    };

    set.means_world.push(row.position);
    set.quats.push(quat);
    set.scales.push(scales);
    set.opacities.push(sigmoid(row.opacity).clamp(0.0, 1.0));
    set.colors_dc.push(color_rgb);

    if !row.sh_rest.is_empty() || row.dc_coeffs.is_some() {
        // SH coefficients are stored channel-major to match the Brush-style evaluation code used
        // by both the CPU and GPU paths.
        let extra_coeffs = row.sh_rest.len() / 3;
        let row_coeffs_per_channel = extra_coeffs + 1;
        *coeffs_per_channel = (*coeffs_per_channel).max(row_coeffs_per_channel);

        let dc = row.dc_coeffs.unwrap_or([0.0, 0.0, 0.0]);
        sh_coefficients.extend_from_slice(&dc);
        for coeff_index in 0..extra_coeffs {
            let red_index = coeff_index;
            let green_index = extra_coeffs + coeff_index;
            let blue_index = extra_coeffs * 2 + coeff_index;
            sh_coefficients.push(*row.sh_rest.get(&red_index).unwrap_or(&0.0));
            sh_coefficients.push(*row.sh_rest.get(&green_index).unwrap_or(&0.0));
            sh_coefficients.push(*row.sh_rest.get(&blue_index).unwrap_or(&0.0));
        }
    }

    Ok(())
}
