//! Hardware-Accelerated WGSL GPU Compute Thermal Solver (`wgpu 29`):
//! Solves a 3D 7-point FVM steady-state conduction benchmark on the GPU by red-black successive
//! over-relaxation (`@compute @workgroup_size(4, 4, 4)`, updated in place), with a residual computed from the
//! read-back field so the reported peak temperature can be told apart from an unfinished iteration.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Temperature of the cooled top cell layer [K].
const T_SINK_K: f32 = 298.15;
/// Heat released in each source cell, as the temperature step it would drive across one cell face [K].
const HEAT_SRC_K: f32 = 1.45;
/// Cell updates submitted per command buffer: keeps a single submission far below the OS GPU watchdog.
const MAX_UPDATES_PER_SUBMIT: u64 = 32_000_000;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    color: u32,
    heat_src_k: f32,
    omega: f32,
    _pad: [f32; 2],
}

const COMPUTE_WGSL: &str = r#"
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    color: u32,
    heat_src_k: f32,
    omega: f32,
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_cfg: GridParams;
// Temperature rise above the sink. One color only reads the other, so updating in place is race-free.
@group(0) @binding(1) var<storage, read_write> t: array<f32>;

// Whether the centre of cell `i` lies in the middle half of `n` cells. In integers, because a GPU may
// round a division either way, which would drop cells lying exactly on the edge of the source.
fn in_source(i: u32, n: u32) -> bool {
    return abs(4 * i32(i) + 2 - 2 * i32(n)) <= i32(n);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let iz = gid.z;
    let nx = u_cfg.nx;
    let ny = u_cfg.ny;
    let nz = u_cfg.nz;
    // Outside the grid, in the cooled top layer (fixed at the sink), or of the other color.
    if ix >= nx || iy >= ny || iz + 1u >= nz || ((ix + iy + iz) & 1u) != u_cfg.color {
        return;
    }
    let idx = ix + iy * nx + iz * nx * ny;

    // Adiabatic faces simply have no neighbour.
    var sum = t[idx + nx * ny];
    var n = 1.0;
    if ix > 0u { sum += t[idx - 1u]; n += 1.0; }
    if ix + 1u < nx { sum += t[idx + 1u]; n += 1.0; }
    if iy > 0u { sum += t[idx - nx]; n += 1.0; }
    if iy + 1u < ny { sum += t[idx + nx]; n += 1.0; }
    if iz > 0u { sum += t[idx - nx * ny]; n += 1.0; }

    // Bottom-center volumetric die heat source
    if iz <= 1u && in_source(ix, nx) && in_source(iy, ny) {
        sum += u_cfg.heat_src_k;
    }

    t[idx] = mix(t[idx], sum / n, u_cfg.omega);
}
"#;

/// Telemetry returned by the WGSL GPU Compute 3D thermal relaxation benchmark.
#[derive(Clone, Debug)]
pub struct GpuComputeBenchmark {
    pub dims: [u32; 3],
    pub total_cells: usize,
    /// Full sweeps performed (each updates every cell once).
    pub iterations: u32,
    /// Wall time from first submission to the field being readable on the CPU.
    pub elapsed_ms: f64,
    pub throughput_mcells_per_s: f64,
    pub t_max_c: f32,
    pub t_min_c: f32,
    /// Estimated distance of `t_max_c` from the steady state [K], from the residual of the read-back field.
    pub error_estimate_k: f32,
    pub adapter_info: String,
}

impl GpuComputeBenchmark {
    /// Whether the field is steady to within 1 % of its temperature rise.
    pub fn is_converged(&self) -> bool {
        self.error_estimate_k <= 0.01 * (self.t_max_c - self.t_min_c)
    }
}

/// Spectral radius of the Jacobi iteration on this problem (slowest mode: a quarter cosine along `z`).
fn jacobi_spectral_radius(nz: u32) -> f64 {
    let theta = std::f64::consts::PI / (2.0 * f64::from(nz) - 1.0);
    (4.0 + 2.0 * theta.cos()) / 6.0
}

/// Over-relaxation factor minimizing the SOR spectral radius, which it equals plus one.
fn optimal_omega(nz: u32) -> f64 {
    let rho = jacobi_spectral_radius(nz);
    2.0 / (1.0 + (1.0 - rho * rho).sqrt())
}

/// Sweeps that shrink the initial error by about four orders of magnitude on a grid `nz` cells deep.
pub fn sweeps_to_steady_state(nz: u32) -> u32 {
    let shrink_per_sweep = optimal_omega(nz) - 1.0;
    ((1e-4_f64).ln() / shrink_per_sweep.ln()).ceil() as u32 + 16
}

/// Largest update one more (unrelaxed) sweep would make: `max |mean(neighbours) + source - t|`.
fn max_residual_k(rise: &[f32], nx: usize, ny: usize, nz: usize) -> f32 {
    let source = |i: usize, n: usize| (4 * i + 2).abs_diff(2 * n) <= n;
    let layer = nx * ny;
    let mut worst = 0.0_f32;
    for iz in 0..nz - 1 {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = ix + nx * iy + layer * iz;
                let mut sum = rise[i + layer];
                let mut n = 1.0_f32;
                let mut add = |j: usize| {
                    sum += rise[j];
                    n += 1.0;
                };
                if ix > 0 {
                    add(i - 1);
                }
                if ix + 1 < nx {
                    add(i + 1);
                }
                if iy > 0 {
                    add(i - nx);
                }
                if iy + 1 < ny {
                    add(i + nx);
                }
                if iz > 0 {
                    add(i - layer);
                }
                if iz <= 1 && source(ix, nx) && source(iy, ny) {
                    sum += HEAT_SRC_K;
                }
                worst = worst.max((sum / n - rise[i]).abs());
            }
        }
    }
    worst
}

/// Why this device cannot run the compute shader, if it cannot (e.g. an OpenGL ES 3.0 fallback adapter).
/// Creating the pipeline there would be a fatal validation error instead of a message.
fn missing_compute_support(limits: &wgpu::Limits, byte_len: u64) -> Option<String> {
    let ok = limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_compute_workgroup_size_x >= 4
        && limits.max_compute_workgroup_size_y >= 4
        && limits.max_compute_workgroup_size_z >= 4
        && limits.max_compute_workgroups_per_dimension >= 32
        && limits.max_storage_buffers_per_shader_stage >= 1;
    if !ok {
        return Some("this graphics adapter does not support compute shaders".into());
    }
    let max_bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    (byte_len > max_bytes).then(|| {
        format!("grid needs a {byte_len} B storage buffer, this adapter allows {max_bytes} B")
    })
}

/// Runs a real 3D WGSL Compute Shader FVM relaxation (`nx × ny × nz` grid × `iterations` sweeps)
/// on the active `wgpu::Device`, reading back the field for peak/minimum temperatures and the residual.
/// Dimensions and sweeps are clamped to the supported range; the result reports what was actually run.
pub fn run_gpu_thermal_compute(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    nx: u32,
    ny: u32,
    nz: u32,
    iterations: u32,
    adapter_info: String,
) -> Result<GpuComputeBenchmark, String> {
    let nx = nx.clamp(8, 128);
    let ny = ny.clamp(8, 128);
    let nz = nz.clamp(8, 96);
    let iterations = iterations.clamp(10, 500);
    let total_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (rise, elapsed_ms) = relax_on_gpu(device, queue, [nx, ny, nz], iterations)?;

    let rise_max = rise.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let rise_min = rise.iter().copied().fold(f32::INFINITY, f32::min);
    if !(rise_max.is_finite() && rise_min.is_finite()) {
        return Err("the GPU returned a non-finite temperature field".into());
    }
    let residual = max_residual_k(&rise, nx as usize, ny as usize, nz as usize);
    let total_updates = (total_cells as f64) * f64::from(iterations);

    Ok(GpuComputeBenchmark {
        dims: [nx, ny, nz],
        total_cells,
        iterations,
        elapsed_ms,
        throughput_mcells_per_s: (total_updates / 1e6) / (elapsed_ms / 1000.0).max(1e-6),
        t_max_c: T_SINK_K + rise_max - 273.15,
        t_min_c: T_SINK_K + rise_min - 273.15,
        error_estimate_k: residual / (1.0 - jacobi_spectral_radius(nz)) as f32,
        adapter_info,
    })
}

/// Relaxes the benchmark problem and returns the temperature rise above the sink per cell, plus the wall time [ms].
fn relax_on_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    [nx, ny, nz]: [u32; 3],
    iterations: u32,
) -> Result<(Vec<f32>, f64), String> {
    let total_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let byte_len = (total_cells * std::mem::size_of::<f32>()) as u64;
    if let Some(why) = missing_compute_support(&device.limits(), byte_len) {
        return Err(why);
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("kthermo gpu thermal compute"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_WGSL.into()),
    });
    // wgpu zero-initializes buffers: the field starts at the sink temperature.
    let field = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kthermo gpu temperature rise"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("kthermo gpu compute bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_groups = [0u32, 1].map(|color| {
        let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kthermo gpu params"),
            contents: bytemuck::bytes_of(&GridParams {
                nx,
                ny,
                nz,
                color,
                heat_src_k: HEAT_SRC_K,
                omega: optimal_omega(nz) as f32,
                _pad: [0.0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kthermo gpu compute bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cfg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: field.as_entire_binding(),
                },
            ],
        })
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("kthermo gpu compute layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("kthermo gpu compute pipeline"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("kthermo gpu readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let t0 = Instant::now();
    let sweeps_per_submit = (MAX_UPDATES_PER_SUBMIT / total_cells as u64).max(1) as u32;
    let mut done = 0;
    while done < iterations {
        let batch = sweeps_per_submit.min(iterations - done);
        done += batch;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kthermo gpu compute enc"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kthermo gpu relax pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            for _ in 0..batch {
                for bg in &bind_groups {
                    cpass.set_bind_group(0, bg, &[]);
                    cpass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
                }
            }
        }
        if done == iterations {
            encoder.copy_buffer_to_buffer(&field, 0, &staging, 0, byte_len);
        }
        queue.submit(Some(encoder.finish()));
    }

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("GPU wait failed: {e}"))?;
    rx.recv()
        .map_err(|e| format!("GPU readback channel error: {e}"))?
        .map_err(|e| format!("GPU map_async failed: {e:?}"))?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rise = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    staging.unmap();
    Ok((rise, elapsed_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// First available adapter (lavapipe counts); `None` skips the GPU tests on machines without a driver.
    fn test_device() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, adapter.get_info().name))
    }

    fn is_source(i: usize, n: usize) -> bool {
        ((i as f64 + 0.5) / n as f64 - 0.5).abs() <= 0.25
    }

    /// Fully converged double-precision solution of the benchmark problem: 7-point balance, adiabatic sides and
    /// bottom, `T_SINK_K` in the top cell layer, `HEAT_SRC_K` in the two bottom layers under the die.
    fn cpu_steady_state(nx: usize, ny: usize, nz: usize) -> Vec<f64> {
        let mut t = vec![0.0_f64; nx * ny * nz];
        let omega = 2.0 / (1.0 + std::f64::consts::PI / (2.0 * nz as f64) / 3.0_f64.sqrt());
        for _ in 0..20_000 {
            let mut worst = 0.0_f64;
            for iz in 0..nz - 1 {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let i = ix + nx * (iy + ny * iz);
                        let (mut sum, mut n) = (0.0, 0.0);
                        for (ok, j) in [
                            (ix > 0, i.wrapping_sub(1)),
                            (ix + 1 < nx, i + 1),
                            (iy > 0, i.wrapping_sub(nx)),
                            (iy + 1 < ny, i + nx),
                            (iz > 0, i.wrapping_sub(nx * ny)),
                            (true, i + nx * ny),
                        ] {
                            if ok {
                                sum += t[j];
                                n += 1.0;
                            }
                        }
                        if iz <= 1 && is_source(ix, nx) && is_source(iy, ny) {
                            sum += 1.45;
                        }
                        let step = sum / n - t[i];
                        worst = worst.max(step.abs());
                        t[i] += omega * step;
                    }
                }
            }
            if worst < 1e-10 {
                return t;
            }
        }
        panic!("CPU reference did not converge");
    }

    #[test]
    fn reported_peak_is_the_steady_state_peak() {
        let Some((device, queue, name)) = test_device() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        for [nx, ny, nz] in [[48u32, 48, 24], [30, 18, 13]] {
            let exact = cpu_steady_state(nx as usize, ny as usize, nz as usize)
                .into_iter()
                .fold(0.0, f64::max);
            let sweeps = sweeps_to_steady_state(nz);
            let bench =
                run_gpu_thermal_compute(&device, &queue, nx, ny, nz, sweeps, name.clone()).unwrap();
            assert!(bench.is_converged(), "{bench:?}");
            let rise = f64::from(bench.t_max_c) - 25.0;
            assert!(
                (rise - exact).abs() < 0.01 * exact,
                "{nx}x{ny}x{nz} on {name}: peak rise {rise:.3} K after {} iterations, steady state {exact:.3} K",
                bench.iterations
            );
        }
    }

    #[test]
    fn whole_field_matches_the_cpu_solution_and_conserves_energy() {
        let Some((device, queue, _)) = test_device() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        // No side is a multiple of the 4-cell workgroup, so the last workgroups are partly outside the grid.
        let [nx, ny, nz] = [13u32, 10, 9];
        let (rise, _) = relax_on_gpu(
            &device,
            &queue,
            [nx, ny, nz],
            sweeps_to_steady_state(nz) * 2,
        )
        .unwrap();
        let exact = cpu_steady_state(nx as usize, ny as usize, nz as usize);
        let worst = rise
            .iter()
            .zip(&exact)
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-3, "worst cell differs by {worst} K");

        // Everything released under the die leaves through the cooled face.
        let layer = (nx * ny) as usize;
        let below_sink = (nz as usize - 2) * layer;
        let out: f64 = rise[below_sink..below_sink + layer]
            .iter()
            .map(|&t| f64::from(t))
            .sum();
        let n_src = |n: u32| {
            (0..n as usize)
                .filter(|&i| is_source(i, n as usize))
                .count()
        };
        let released = 2.0 * f64::from(HEAT_SRC_K) * (n_src(nx) * n_src(ny)) as f64;
        assert!(
            (out - released).abs() < 1e-3 * released,
            "{out} vs {released}"
        );
    }

    #[test]
    fn an_unfinished_run_is_reported_as_not_converged() {
        let Some((device, queue, name)) = test_device() else {
            eprintln!("no wgpu adapter: skipped");
            return;
        };
        let bench = run_gpu_thermal_compute(&device, &queue, 48, 48, 24, 10, name).unwrap();
        assert!(!bench.is_converged(), "{bench:?}");
    }

    #[test]
    fn adapters_without_compute_are_refused_with_a_message() {
        let webgl = wgpu::Limits::downlevel_webgl2_defaults();
        assert!(missing_compute_support(&webgl, 1024).is_some());
        let default = wgpu::Limits::downlevel_defaults();
        assert_eq!(missing_compute_support(&default, 1024), None);
        assert!(missing_compute_support(&default, u64::MAX).is_some());
    }
}
