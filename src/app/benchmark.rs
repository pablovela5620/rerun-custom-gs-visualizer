//! Benchmark helpers and reporting for the stable reference tasks.

use std::path::{Path, PathBuf};
use std::time::Instant;

use re_viewer::external::egui;
use serde::Serialize;

use super::GsplatApp;
use crate::render_state::{RendererDiagnostics, SHARED_RENDER_STATE};

pub(super) struct BenchmarkRun {
    /// Start time of the benchmark window.
    pub started_at: Instant,
    /// Initial period ignored while pipelines and caches settle.
    pub warmup_seconds: f32,
    /// Total benchmark duration, including warmup.
    pub total_seconds: f32,
    pub output_json: Option<PathBuf>,
    pub samples: u64,
    pub cpu_total_ms_sum: f64,
    pub visible_splats_sum: u64,
    pub drawn_splats_sum: u64,
    pub tile_intersections_sum: u64,
    pub intersection_capacity_sum: u64,
    pub saturation_samples: u64,
    pub finished: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct BenchmarkReport {
    /// Active renderer path for the benchmarked run.
    pub renderer_path: String,
    pub capability_tier: String,
    pub backend_type: String,
    pub storage_buffers_per_shader_stage: u32,
    pub samples: u64,
    pub sample_duration_seconds: f32,
    pub average_cpu_total_ms: f32,
    pub average_visible_splats: f32,
    pub average_drawn_splats: f32,
    pub average_tile_intersections: f32,
    pub average_intersection_capacity: f32,
    pub saturation_sample_ratio: f32,
    pub observed_fps: f32,
    pub cpu_submit_fps_estimate: f32,
}

impl BenchmarkRun {
    /// Creates a benchmark session for the runtime app loop.
    pub(super) fn new(
        total_seconds: f32,
        warmup_seconds: f32,
        output_json: Option<PathBuf>,
    ) -> Self {
        Self {
            started_at: Instant::now(),
            warmup_seconds: warmup_seconds.clamp(0.0, total_seconds.max(0.0)),
            total_seconds: total_seconds.max(0.1),
            output_json,
            samples: 0,
            cpu_total_ms_sum: 0.0,
            visible_splats_sum: 0,
            drawn_splats_sum: 0,
            tile_intersections_sum: 0,
            intersection_capacity_sum: 0,
            saturation_samples: 0,
            finished: false,
        }
    }

    pub(super) fn report(&self, renderer: &RendererDiagnostics) -> BenchmarkReport {
        let sample_duration_seconds = (self.total_seconds - self.warmup_seconds).max(0.001);
        let samples = self.samples.max(1) as f32;
        let average_cpu_total_ms = if self.samples == 0 {
            0.0
        } else {
            (self.cpu_total_ms_sum / self.samples as f64) as f32
        };

        BenchmarkReport {
            renderer_path: renderer.renderer_path.label().to_owned(),
            capability_tier: renderer.capability_tier.clone(),
            backend_type: renderer.backend_type.clone(),
            storage_buffers_per_shader_stage: renderer.storage_buffers_per_shader_stage,
            samples: self.samples,
            sample_duration_seconds,
            average_cpu_total_ms,
            average_visible_splats: self.visible_splats_sum as f32 / samples,
            average_drawn_splats: self.drawn_splats_sum as f32 / samples,
            average_tile_intersections: self.tile_intersections_sum as f32 / samples,
            average_intersection_capacity: self.intersection_capacity_sum as f32 / samples,
            saturation_sample_ratio: self.saturation_samples as f32 / samples,
            observed_fps: self.samples as f32 / sample_duration_seconds,
            cpu_submit_fps_estimate: if average_cpu_total_ms > 0.0 {
                1000.0 / average_cpu_total_ms
            } else {
                0.0
            },
        }
    }
}

impl GsplatApp {
    pub(super) fn update_benchmark(&mut self, ctx: &egui::Context) {
        let Some(benchmark) = self.benchmark.as_mut() else {
            return;
        };

        if benchmark.finished {
            return;
        }

        ctx.request_repaint();

        let elapsed_seconds = benchmark.started_at.elapsed().as_secs_f32();
        let (stats, renderer) = {
            let shared = SHARED_RENDER_STATE.lock().unwrap();
            (shared.stats.clone(), shared.renderer.clone())
        };

        if elapsed_seconds >= benchmark.warmup_seconds && stats.timings.cpu_total_ms > 0.0 {
            benchmark.samples += 1;
            benchmark.cpu_total_ms_sum += f64::from(stats.timings.cpu_total_ms);
            benchmark.visible_splats_sum += stats.visible_splats as u64;
            benchmark.drawn_splats_sum += stats.drawn_splats as u64;
            benchmark.tile_intersections_sum += stats.tile_intersections as u64;
            benchmark.intersection_capacity_sum += stats.intersection_capacity as u64;
            benchmark.saturation_samples += u64::from(stats.intersection_capacity_saturated);
        }

        if elapsed_seconds < benchmark.total_seconds {
            return;
        }

        benchmark.finished = true;
        let report = benchmark.report(&renderer);
        println!(
            "BENCHMARK renderer_path={} observed_fps={:.2} cpu_submit_fps={:.2} avg_cpu_ms={:.2} samples={} storage_buffers_per_shader_stage={}",
            report.renderer_path,
            report.observed_fps,
            report.cpu_submit_fps_estimate,
            report.average_cpu_total_ms,
            report.samples,
            report.storage_buffers_per_shader_stage,
        );
        if let Some(path) = &benchmark.output_json {
            if let Err(err) = write_benchmark_report(path, &report) {
                re_log::error!(
                    "failed to write benchmark report to {}: {err}",
                    path.display()
                );
            } else {
                println!("BENCHMARK_JSON {}", path.display());
            }
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

pub(super) fn write_benchmark_report(path: &Path, report: &BenchmarkReport) -> anyhow::Result<()> {
    // The JSON shape is part of the regression tooling contract, so keep the writer simple.
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(report)?;
    std::fs::write(path, json)?;
    Ok(())
}
