//! Crate entry point for the Rerun-based Gaussian splat viewer.
//!
//! The main data flow is:
//!
//! - [`scene`]: canonical in-memory Gaussian data
//! - [`gaussian_archetype`]: logging format stored in Rerun
//! - [`gaussian_visualizer`]: query + candidate building in `Spatial3DView`
//! - [`gaussian_renderer`]: compute tile path or CPU fallback

pub mod app;
pub mod camera;
pub mod camera_preset;
pub mod gaussian_archetype;
pub mod gaussian_renderer;
pub mod gaussian_visualizer;
pub mod io;
pub mod projection;
pub mod render_state;
pub mod scene;
pub mod sh;
