//! Hardware-Accelerated WGSL GPU Compute Thermal Solver (`wgpu 29`):
//! Executes 3D 7-point FVM steady-state thermal diffusion relaxation directly on the GPU
//! via `@compute @workgroup_size(4, 4, 4)` ping-pong storage buffers, enabling massive-grid
//! acceleration and live GPU-vs-CPU throughput benchmarking.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32,
    t_sink_k: f32,
    heat_src_k: f32,
    omega: f32,
    _pad2: f32,
}

const COMPUTE_WGSL: &str = r#"
struct GridParams {
    nx: u32,
    ny: u32,
    nz: u32,
    _pad: u32,
    t_sink_k: f32,
    heat_src_k: f32,
    omega: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u_cfg: GridParams;
@group(0) @binding(1) var<storage, read> t_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> t_out: array<f32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    let iz = gid.z;
    if ix >= u_cfg.nx || iy >= u_cfg.ny || iz >= u_cfg.nz {
        return;
    }
    let nx = u_cfg.nx;
    let ny = u_cfg.ny;
    let nz = u_cfg.nz;
    let idx = ix + iy * nx + iz * nx * ny;

    // Cooled top boundary (z == nz - 1) -> Dirichlet sink
    if iz + 1u == nz {
        t_out[idx] = u_cfg.t_sink_k;
        return;
    }

    let cur = t_in[idx];
    let xm = t_in[select(idx, idx - 1u, ix > 0u)];
    let xp = t_in[select(idx, idx + 1u, ix + 1u < nx)];
    let ym = t_in[select(idx, idx - nx, iy > 0u)];
    let yp = t_in[select(idx, idx + nx, iy + 1u < ny)];
    let zm = t_in[select(idx, idx - nx * ny, iz > 0u)];
    let zp = t_in[select(idx, idx + nx * ny, iz + 1u < nz)];

    // Bottom-center volumetric die heat source
    var q_add = 0.0;
    let fx = (f32(ix) + 0.5) / f32(nx);
    let fy = (f32(iy) + 0.5) / f32(ny);
    if iz <= 1u && abs(fx - 0.5) <= 0.25 && abs(fy - 0.5) <= 0.25 {
        q_add = u_cfg.heat_src_k;
    }

    let jacobi = (xm + xp + ym + yp + zm + zp + q_add) / 6.0;
    t_out[idx] = mix(cur, jacobi, u_cfg.omega);
}
"#;

/// Telemetry returned by the WGSL GPU Compute 3D thermal relaxation benchmark.
#[derive(Clone, Debug)]
pub struct GpuComputeBenchmark {
    pub dims: [u32; 3],
    pub total_cells: usize,
    pub iterations: u32,
    pub elapsed_ms: f64,
    pub throughput_mcells_per_s: f64,
    pub t_max_c: f32,
    pub t_min_c: f32,
    pub adapter_info: String,
}

/// Runs a real 3D WGSL Compute Shader FVM relaxation pass (`nx × ny × nz` grid × `iterations`)
/// on the active `wgpu::Device`, reading back peak & minimum temperatures for verification.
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
    let byte_len = (total_cells * std::mem::size_of::<f32>()) as u64;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("kthermo gpu thermal compute"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_WGSL.into()),
    });

    let init_temps = vec![298.15_f32; total_cells];
    let buf_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kthermo gpu temp A"),
        contents: bytemuck::cast_slice(&init_temps),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kthermo gpu temp B"),
        contents: bytemuck::cast_slice(&init_temps),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let params = GridParams {
        nx,
        ny,
        nz,
        _pad: 0,
        t_sink_k: 298.15,
        heat_src_k: 1.45,
        omega: 0.92,
        _pad2: 0.0,
    };
    let cfg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kthermo gpu params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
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
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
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

    let bg_ab = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("kthermo gpu bg A->B"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cfg_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_b.as_entire_binding(),
            },
        ],
    });
    let bg_ba = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("kthermo gpu bg B->A"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: cfg_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_a.as_entire_binding(),
            },
        ],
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
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("kthermo gpu compute enc"),
    });
    let wg_x = nx.div_ceil(4);
    let wg_y = ny.div_ceil(4);
    let wg_z = nz.div_ceil(4);
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("kthermo gpu relax pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&pipeline);
        for step in 0..iterations {
            cpass.set_bind_group(0, if step % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }
    }
    let final_src = if iterations % 2 == 1 { &buf_b } else { &buf_a };
    encoder.copy_buffer_to_buffer(final_src, 0, &staging, 0, byte_len);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .map_err(|e| format!("GPU readback channel error: {e}"))?
        .map_err(|e| format!("GPU map_async failed: {e:?}"))?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mapped = slice.get_mapped_range();
    let vals: &[f32] = bytemuck::cast_slice(&mapped);
    let mut t_min = f32::INFINITY;
    let mut t_max = f32::NEG_INFINITY;
    for &tk in vals {
        t_min = t_min.min(tk);
        t_max = t_max.max(tk);
    }
    drop(mapped);
    staging.unmap();

    let total_updates = (total_cells as f64) * (iterations as f64);
    let throughput = (total_updates / 1e6) / (elapsed_ms / 1000.0).max(1e-6);

    Ok(GpuComputeBenchmark {
        dims: [nx, ny, nz],
        total_cells,
        iterations,
        elapsed_ms,
        throughput_mcells_per_s: throughput,
        t_max_c: t_max - 273.15,
        t_min_c: t_min - 273.15,
        adapter_info,
    })
}
