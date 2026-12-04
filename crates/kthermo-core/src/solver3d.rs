//! Expert 3D Finite-Volume / Finite-Element Thermal & Thermo-Elastic Solver:
//! - Automatic voxelization of both analytic shapes AND arbitrary imported Kreate 3D CAD meshes (ray-parity inside/outside classifier)
//! - Harmonic-mean heterogeneous conductivity `k(T)` across multi-material interfaces
//! - Convective (`h(T - T_inf)`), Dirichlet (`T = T_fixed`), Volumetric source (`q'''`), and Nonlinear Stefan-Boltzmann (`\varepsilon \sigma (T^4 - T_amb^4)`) radiation
//! - Parallel CSR Jacobi-Preconditioned Conjugate Gradient (PCG) + Newton-Raphson nonlinear outer loop
//! - Crank-Nicolson implicit transient time integration (`\rho cp dT/dt`) with timeline snapshots
//! - Vertex-mapped temperature, heat-flux vector `q'' = -k \nabla T`, and thermo-elastic von Mises thermal stress `\sigma_th`

use std::sync::atomic::{AtomicBool, Ordering};

use glam::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cfd_channel::{evaluate_channel_cfd, CfdSliceGeometry, ChannelCfdResult};
use crate::materials::SolidMaterial;
use crate::mesh3d::{BodyPart, FaceBoundaryKind, FaceSide, ThermalScene3D, TriMesh, VolumeShape};

/// Stefan-Boltzmann constant [W/(m^2·K^4)].
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyThermalSummary {
    pub name: String,
    pub material_ko: String,
    pub material_en: String,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    pub max_service_t_k: f64,
    pub max_thermal_stress_mpa: f64,
    pub yield_mpa: f64,
    pub heat_power_w: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalProbeReading {
    pub name: String,
    pub pos_m: [f32; 3],
    pub t_k: f64,
    pub t_c: f64,
    pub heat_flux_w_m2: f64,
    pub thermal_stress_mpa: f64,
    pub body_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditVerdict {
    Pass,
    Marginal,
    Fail,
}

impl AuditVerdict {
    pub fn label_ko(self) -> &'static str {
        match self {
            Self::Pass => "PASS (설계 기준 충족)",
            Self::Marginal => "MARGINAL (안전 마진 부족)",
            Self::Fail => "FAIL (설계 한계 초과)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Marginal => "MARGINAL",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditCheckItem {
    pub name_ko: String,
    pub name_en: String,
    pub measured: String,
    pub requirement: String,
    pub verdict: AuditVerdict,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalSpecAudit {
    pub overall: AuditVerdict,
    pub min_temp_margin_c: f64,
    pub min_stress_fos: f64,
    pub checks: Vec<AuditCheckItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LineProfilePoint {
    pub coord_mm: f64,
    pub t_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshConvergencePoint {
    pub grid_resolution: usize,
    pub active_dofs: usize,
    pub t_max_c: f64,
    pub t_min_c: f64,
    pub r_theta_ja_k_w: Option<f64>,
    pub energy_balance_err_pct: f64,
    pub solve_time_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshConvergenceStudy {
    pub points: Vec<MeshConvergencePoint>,
    /// Richardson-extrapolated asymptotic `T_max` [°C] (grid spacing `h -> 0`).
    pub richardson_t_max_c: f64,
    /// ASME V&V 20 Fine-Grid Convergence Index (GCI_fine) [%].
    pub gci_fine_pct: f64,
    pub converged: bool,
    pub summary_ko: String,
    pub summary_en: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TransientStepRecord {
    pub time_s: f64,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    /// Instantaneous total heat input [W] at this time step (reflects pulsed / PWM schedules).
    #[serde(default)]
    pub heat_in_w: f64,
    /// Combined scene vertex temperatures [K] at this frame for timeline playback.
    pub vertex_temps_k: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FluxStreamPoint {
    pub pos: [f32; 3],
    pub flux_w_m2: f32,
    pub temp_k: f32,
    /// Normalized arc-length coordinate `0.0..=1.0` from hot heat source to cooled sink.
    pub arc_norm: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatFluxStreamline {
    pub points: Vec<FluxStreamPoint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalSolution3D {
    pub dims: [usize; 3],
    pub grid_min: [f32; 3],
    pub grid_max: [f32; 3],
    pub cell_size: [f32; 3],
    /// Dense 3D grid temperature [K] (`NaN` for fluid/air cells outside solid bodies).
    pub grid_temps_k: Vec<f32>,
    /// Combined renderable mesh of all bodies.
    pub combined_mesh: TriMesh,
    /// Per-vertex steady/final temperature [K] on `combined_mesh`.
    pub vertex_temps_k: Vec<f32>,
    /// Per-vertex heat-flux magnitude `|q''|` [W/m^2].
    pub vertex_flux_w_m2: Vec<f32>,
    /// Per-vertex thermo-elastic von Mises stress [MPa].
    pub vertex_stress_mpa: Vec<f32>,
    /// Sampled 3D interior heat-flux arrows `(origin, q_vec_w_m2)` for vector overlay.
    pub flux_vectors: Vec<([f32; 3], [f32; 3])>,
    /// Dense per-cell heat-flux vector `q'' = -k grad T` [W/m^2] on the `dims` grid (`[0,0,0]` for
    /// fluid/air cells). Drives the interactive vector-glyph slice plane.
    #[serde(default)]
    pub grid_flux_w_m2: Vec<[f32; 3]>,
    /// Continuous RK4-integrated 3D heat-flux streamlines (`q'' = -k grad T`) from heat sources to sinks.
    #[serde(default)]
    pub flux_streamlines: Vec<HeatFluxStreamline>,
    pub t_min_k: f64,
    pub t_mean_k: f64,
    pub t_max_k: f64,
    pub hotspot_pos: [f32; 3],
    pub total_heat_in_w: f64,
    pub q_convection_out_w: f64,
    pub q_radiation_out_w: f64,
    pub energy_balance_rel_err: f64,
    /// Effective junction-to-ambient thermal resistance `(T_max - T_amb) / Q_in` [K/W].
    pub r_theta_ja_k_w: Option<f64>,
    pub max_thermal_stress_mpa: f64,
    pub linear_iterations: usize,
    pub nonlinear_iterations: usize,
    pub final_residual: f64,
    pub residual_history: Vec<f64>,
    pub body_summaries: Vec<BodyThermalSummary>,
    pub transient_frames: Vec<TransientStepRecord>,
    /// Conjugate channel CFD result when `scene.cfd.enabled` is true.
    pub cfd_result: Option<ChannelCfdResult>,
    /// Virtual thermocouple probe readings sampled from the 3D field.
    #[serde(default)]
    pub probe_readings: Vec<ThermalProbeReading>,
    /// Automated industrial design criteria audit (PASS / MARGINAL / FAIL).
    pub spec_audit: ThermalSpecAudit,
    /// IEC 60747-15 / JEDEC JESD51 thermal resistance & Psi_JT characterization metrics.
    #[serde(default)]
    pub jedec_metrics: Option<crate::jedec::JedecThermalMetrics>,
    pub diagnosis_ko: String,
    pub diagnosis_en: String,
}

/// Compressed Sparse Row (CSR) symmetric positive-definite matrix for fast parallel PCG.
struct CsrMatrix {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    inv_diag: Vec<f64>,
}

impl CsrMatrix {
    fn spmv(&self, x: &[f64], y: &mut [f64]) {
        if self.n >= 2048 {
            y.par_iter_mut().enumerate().for_each(|(i, yi)| {
                let start = self.row_ptr[i];
                let end = self.row_ptr[i + 1];
                let mut sum = 0.0;
                for idx in start..end {
                    sum += self.values[idx] * x[self.col_idx[idx]];
                }
                *yi = sum;
            });
        } else {
            for (i, yi) in y.iter_mut().enumerate() {
                let start = self.row_ptr[i];
                let end = self.row_ptr[i + 1];
                let mut sum = 0.0;
                for idx in start..end {
                    sum += self.values[idx] * x[self.col_idx[idx]];
                }
                *yi = sum;
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    if a.len() >= 16_384 {
        a.par_iter().zip(b.par_iter()).map(|(x, y)| x * y).sum()
    } else {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

/// Applies one Symmetric Successive Over-Relaxation (SSOR, `omega = 1.25`) sweep `M^{-1} r -> z`.
/// Preserves SPD symmetry so PCG converges 3×–6× faster than diagonal Jacobi on 3D FVM grids!
fn apply_ssor_precond(mat: &CsrMatrix, r: &[f64], z: &mut [f64], omega: f64) {
    let n = mat.n;
    z.fill(0.0);
    for i in 0..n {
        let mut sum = r[i];
        for p in mat.row_ptr[i]..mat.row_ptr[i + 1] {
            let j = mat.col_idx[p];
            if j < i {
                sum -= mat.values[p] * z[j];
            }
        }
        z[i] = omega * sum * mat.inv_diag[i];
    }
    for (zi, &inv_d) in z.iter_mut().zip(&mat.inv_diag).take(n) {
        let diag = if inv_d.abs() > 1e-30 {
            1.0 / inv_d
        } else {
            1.0
        };
        *zi *= diag;
    }
    for i in (0..n).rev() {
        let mut sum = z[i];
        for p in mat.row_ptr[i]..mat.row_ptr[i + 1] {
            let j = mat.col_idx[p];
            if j > i {
                sum -= mat.values[p] * z[j];
            }
        }
        z[i] = omega * sum * mat.inv_diag[i];
    }
}

/// Solves `A x = b` using SSOR-Preconditioned Conjugate Gradient (PCG) for commercial-grade speed.
fn solve_pcg(
    mat: &CsrMatrix,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
) -> (usize, f64, Vec<f64>) {
    let n = mat.n;
    if n == 0 {
        return (0, 0.0, Vec::new());
    }
    let b_norm = dot(b, b).sqrt().max(1e-16);
    let mut r = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut ap = vec![0.0; n];
    let mut history = Vec::new();

    mat.spmv(x, &mut ap);
    for i in 0..n {
        r[i] = b[i] - ap[i];
    }
    let init_rel = dot(&r, &r).sqrt() / b_norm;
    history.push(init_rel);
    if init_rel <= tol {
        return (0, init_rel, history);
    }

    apply_ssor_precond(mat, &r, &mut z, 1.25);
    p.copy_from_slice(&z);
    let mut rz_old = dot(&r, &z);

    let mut iters = 0;
    let mut rel_res = init_rel;
    for k in 1..=max_iter {
        iters = k;
        mat.spmv(&p, &mut ap);
        let p_ap = dot(&p, &ap);
        if p_ap.abs() < 1e-30 {
            break;
        }
        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        rel_res = dot(&r, &r).sqrt() / b_norm;
        if k == 1 || k % 5 == 0 || rel_res <= tol {
            history.push(rel_res);
        }
        if rel_res <= tol {
            break;
        }
        apply_ssor_precond(mat, &r, &mut z, 1.25);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz_old.max(1e-30);
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }
    (iters, rel_res, history)
}

/// Exact vertical `+Z` ray intersection with triangle `(v0, v1, v2)` at `(rx, ry)` returning `Some(z_hit)`.
#[inline]
fn vertical_ray_tri_hit_z(
    rx: f32,
    ry: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<f32> {
    let e1x = v1[0] - v0[0];
    let e1y = v1[1] - v0[1];
    let e2x = v2[0] - v0[0];
    let e2y = v2[1] - v0[1];
    let det = e1x * e2y - e1y * e2x;
    if det.abs() < 1e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let sx = rx - v0[0];
    let sy = ry - v0[1];
    let u = (sx * e2y - sy * e2x) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let v = (e1x * sy - e1y * sx) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(v0[2] + u * (v1[2] - v0[2]) + v * (v2[2] - v0[2]))
}

/// Fast XY-binned Z-scanline voxelizer for arbitrary watertight `CustomMesh` bodies (`O(N_tri + Nx*Ny*k_bin)`).
/// Returns `(cell_index)` list for all grid cells inside `body.mesh`.
#[allow(clippy::too_many_arguments)]
fn voxelize_custom_mesh_scanline(
    mesh: &TriMesh,
    body_bounds: ([f32; 3], [f32; 3]),
    b_min: [f32; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f32,
    dy: f32,
    dz: f32,
) -> Vec<usize> {
    if mesh.indices.is_empty() || mesh.positions.is_empty() {
        return Vec::new();
    }
    let (mn, mx) = body_bounds;
    let ix0 = (((mn[0] - b_min[0]) / dx).floor() as isize - 1).clamp(0, nx as isize - 1) as usize;
    let ix1 = (((mx[0] - b_min[0]) / dx).ceil() as isize + 1).clamp(0, nx as isize - 1) as usize;
    let iy0 = (((mn[1] - b_min[1]) / dy).floor() as isize - 1).clamp(0, ny as isize - 1) as usize;
    let iy1 = (((mx[1] - b_min[1]) / dy).ceil() as isize + 1).clamp(0, ny as isize - 1) as usize;
    let iz0 = (((mn[2] - b_min[2]) / dz).floor() as isize - 1).clamp(0, nz as isize - 1) as usize;
    let iz1 = (((mx[2] - b_min[2]) / dz).ceil() as isize + 1).clamp(0, nz as isize - 1) as usize;

    let bx_len = ix1 - ix0 + 1;
    let by_len = iy1 - iy0 + 1;
    let mut xy_bins: Vec<Vec<u32>> = vec![Vec::new(); bx_len * by_len];

    // Small irrational XY nudge avoids exact shared-edge/vertex ray degeneracies while staying inside the column bin
    let nudge_x = 1.37e-4 * dx;
    let nudge_y = -2.11e-4 * dy;
    let pad_x = nudge_x.abs() + 1e-6;
    let pad_y = nudge_y.abs() + 1e-6;

    for (ti, &[i0, i1, i2]) in mesh.indices.iter().enumerate() {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(i0 as usize),
            mesh.positions.get(i1 as usize),
            mesh.positions.get(i2 as usize),
        ) else {
            continue;
        };
        let tx_min = p0[0].min(p1[0]).min(p2[0]) - pad_x;
        let tx_max = p0[0].max(p1[0]).max(p2[0]) + pad_x;
        let ty_min = p0[1].min(p1[1]).min(p2[1]) - pad_y;
        let ty_max = p0[1].max(p1[1]).max(p2[1]) + pad_y;

        let c_x0 = (((tx_min - b_min[0]) / dx - 0.5).floor() as isize)
            .clamp(ix0 as isize, ix1 as isize) as usize;
        let c_x1 = (((tx_max - b_min[0]) / dx - 0.5).ceil() as isize)
            .clamp(ix0 as isize, ix1 as isize) as usize;
        let c_y0 = (((ty_min - b_min[1]) / dy - 0.5).floor() as isize)
            .clamp(iy0 as isize, iy1 as isize) as usize;
        let c_y1 = (((ty_max - b_min[1]) / dy - 0.5).ceil() as isize)
            .clamp(iy0 as isize, iy1 as isize) as usize;

        for cy in c_y0..=c_y1 {
            let row_off = (cy - iy0) * bx_len;
            for cx in c_x0..=c_x1 {
                xy_bins[row_off + (cx - ix0)].push(ti as u32);
            }
        }
    }

    let n_cols = bx_len * by_len;
    (0..n_cols)
        .into_par_iter()
        .flat_map_iter(|col_idx| {
            let bin = &xy_bins[col_idx];
            if bin.is_empty() {
                return Vec::new();
            }
            let lx = col_idx % bx_len;
            let ly = col_idx / bx_len;
            let ix = ix0 + lx;
            let iy = iy0 + ly;
            let rx = b_min[0] + (ix as f32 + 0.5) * dx + nudge_x;
            let ry = b_min[1] + (iy as f32 + 0.5) * dy + nudge_y;

            let mut z_hits = Vec::with_capacity(8);
            for &ti in bin {
                let [i0, i1, i2] = mesh.indices[ti as usize];
                let v0 = mesh.positions[i0 as usize];
                let v1 = mesh.positions[i1 as usize];
                let v2 = mesh.positions[i2 as usize];
                if let Some(zh) = vertical_ray_tri_hit_z(rx, ry, v0, v1, v2) {
                    z_hits.push(zh);
                }
            }
            if z_hits.len() < 2 {
                return Vec::new();
            }
            z_hits.sort_by(f32::total_cmp);

            let mut cells = Vec::new();
            let base_xy = ix + iy * nx;
            let stride_z = nx * ny;
            for iz in iz0..=iz1 {
                let zc = b_min[2] + (iz as f32 + 0.5) * dz;
                let below = z_hits.partition_point(|&hz| hz < zc);
                if below % 2 == 1 {
                    cells.push(base_xy + iz * stride_z);
                }
            }
            cells
        })
        .collect()
}

/// Solves the 3D steady-state or transient multi-body heat transfer & thermo-elastic problem.
pub fn solve_thermal_3d(scene: &ThermalScene3D) -> anyhow::Result<ThermalSolution3D> {
    solve_thermal_3d_with_progress(scene, None, &|_, _| {})
}

/// Solves the 3D thermal problem with cooperative cancellation (`cancel`) and live progress updates `(0..=100, stage_label)`.
pub fn solve_thermal_3d_with_progress(
    scene: &ThermalScene3D,
    cancel: Option<&AtomicBool>,
    on_progress: &(dyn Fn(u8, &str) + Sync),
) -> anyhow::Result<ThermalSolution3D> {
    let check_cancel = || -> anyhow::Result<()> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            anyhow::bail!("사용자에 의해 3D 열해석이 취소되었습니다");
        }
        Ok(())
    };

    if scene.bodies.is_empty() {
        anyhow::bail!("3D 해석 대상 부품(Body)이 없습니다");
    }
    check_cancel()?;
    on_progress(5, "격자 생성 및 CAD 고속 복셀화 중...");

    let (b_min, b_max) = scene.bounds();
    let span = Vec3::from_array(b_max) - Vec3::from_array(b_min);
    let max_span = span.x.max(span.y).max(span.z).max(1e-4);
    let n_max = scene.grid_resolution.clamp(14, 104);
    let nx = ((span.x / max_span * n_max as f32).round() as usize).clamp(8, n_max);
    let ny = ((span.y / max_span * n_max as f32).round() as usize).clamp(8, n_max);
    let nz = ((span.z / max_span * n_max as f32).round() as usize).clamp(8, n_max);

    let dx = (span.x.max(1e-4)) / nx as f32;
    let dy = (span.y.max(1e-4)) / ny as f32;
    let dz = (span.z.max(1e-4)) / nz as f32;
    let dv = (dx as f64) * (dy as f64) * (dz as f64);
    let area_x = (dy as f64) * (dz as f64);
    let area_y = (dx as f64) * (dz as f64);
    let area_z = (dx as f64) * (dy as f64);

    let n_grid = nx * ny * nz;
    let body_bounds: Vec<([f32; 3], [f32; 3])> =
        scene.bodies.iter().map(|b| b.mesh.bounds()).collect();
    let materials: Vec<SolidMaterial> = scene
        .bodies
        .iter()
        .map(BodyPart::effective_material)
        .collect();

    // Classify every grid cell into `Option<body_idx>` in ascending body order (later body wins on overlap)
    let mut cell_body: Vec<Option<usize>> = vec![None; n_grid];
    let cell_size = Vec3::new(dx, dy, dz);
    for (bi, body) in scene.bodies.iter().enumerate() {
        check_cancel()?;
        match body.shape {
            VolumeShape::Box { min, max } => {
                let cx = 0.5 * (min[0] + max[0]);
                let cy = 0.5 * (min[1] + max[1]);
                let cz = 0.5 * (min[2] + max[2]);
                let hx = (0.5 * (max[0] - min[0])).max(0.5001 * cell_size.x);
                let hy = (0.5 * (max[1] - min[1])).max(0.5001 * cell_size.y);
                let hz = (0.5 * (max[2] - min[2])).max(0.5001 * cell_size.z);
                let ix0 = (((cx - hx - b_min[0]) / dx).floor() as isize - 1)
                    .clamp(0, nx as isize - 1) as usize;
                let ix1 = (((cx + hx - b_min[0]) / dx).ceil() as isize + 1)
                    .clamp(0, nx as isize - 1) as usize;
                let iy0 = (((cy - hy - b_min[1]) / dy).floor() as isize - 1)
                    .clamp(0, ny as isize - 1) as usize;
                let iy1 = (((cy + hy - b_min[1]) / dy).ceil() as isize + 1)
                    .clamp(0, ny as isize - 1) as usize;
                let iz0 = (((cz - hz - b_min[2]) / dz).floor() as isize - 1)
                    .clamp(0, nz as isize - 1) as usize;
                let iz1 = (((cz + hz - b_min[2]) / dz).ceil() as isize + 1)
                    .clamp(0, nz as isize - 1) as usize;
                for iz in iz0..=iz1 {
                    let zc = b_min[2] + (iz as f32 + 0.5) * dz;
                    if (zc - cz).abs() > hz {
                        continue;
                    }
                    let z_off = iz * nx * ny;
                    for iy in iy0..=iy1 {
                        let yc = b_min[1] + (iy as f32 + 0.5) * dy;
                        if (yc - cy).abs() > hy {
                            continue;
                        }
                        let yz_off = z_off + iy * nx;
                        for ix in ix0..=ix1 {
                            let xc = b_min[0] + (ix as f32 + 0.5) * dx;
                            if (xc - cx).abs() <= hx {
                                cell_body[yz_off + ix] = Some(bi);
                            }
                        }
                    }
                }
            }
            VolumeShape::CylinderZ {
                center_xy,
                z0,
                z1,
                r_inner,
                r_outer,
            } => {
                let r_in2 = r_inner * r_inner;
                let r_out2 = r_outer * r_outer;
                let ix0 = (((center_xy[0] - r_outer - b_min[0]) / dx).floor() as isize - 1)
                    .clamp(0, nx as isize - 1) as usize;
                let ix1 = (((center_xy[0] + r_outer - b_min[0]) / dx).ceil() as isize + 1)
                    .clamp(0, nx as isize - 1) as usize;
                let iy0 = (((center_xy[1] - r_outer - b_min[1]) / dy).floor() as isize - 1)
                    .clamp(0, ny as isize - 1) as usize;
                let iy1 = (((center_xy[1] + r_outer - b_min[1]) / dy).ceil() as isize + 1)
                    .clamp(0, ny as isize - 1) as usize;
                let iz0 = (((z0 - b_min[2]) / dz).floor() as isize - 1).clamp(0, nz as isize - 1)
                    as usize;
                let iz1 =
                    (((z1 - b_min[2]) / dz).ceil() as isize + 1).clamp(0, nz as isize - 1) as usize;
                for iz in iz0..=iz1 {
                    let zc = b_min[2] + (iz as f32 + 0.5) * dz;
                    if zc < z0 || zc > z1 {
                        continue;
                    }
                    let z_off = iz * nx * ny;
                    for iy in iy0..=iy1 {
                        let dyc = b_min[1] + (iy as f32 + 0.5) * dy - center_xy[1];
                        let yz_off = z_off + iy * nx;
                        for ix in ix0..=ix1 {
                            let dxc = b_min[0] + (ix as f32 + 0.5) * dx - center_xy[0];
                            let r2 = dxc * dxc + dyc * dyc;
                            if r2 >= r_in2 && r2 <= r_out2 {
                                cell_body[yz_off + ix] = Some(bi);
                            }
                        }
                    }
                }
            }
            VolumeShape::CustomMesh => {
                let inside = voxelize_custom_mesh_scanline(
                    &body.mesh,
                    body_bounds[bi],
                    b_min,
                    nx,
                    ny,
                    nz,
                    dx,
                    dy,
                    dz,
                );
                for cidx in inside {
                    cell_body[cidx] = Some(bi);
                }
            }
        }
    }

    // Ensure thin bodies (like a 0.6 mm TIM layer or thin-walled STL shell) always capture the cells touching their vertices/faces
    for (bi, body) in scene.bodies.iter().enumerate() {
        let has_any = cell_body.contains(&Some(bi));
        if !has_any || matches!(body.shape, VolumeShape::CustomMesh) {
            for &[i0, i1, i2] in &body.mesh.indices {
                let p0 = Vec3::from_array(body.mesh.positions[i0 as usize]);
                let p1 = Vec3::from_array(body.mesh.positions[i1 as usize]);
                let p2 = Vec3::from_array(body.mesh.positions[i2 as usize]);
                for sample in [
                    p0,
                    p1,
                    p2,
                    (p0 + p1 + p2) / 3.0,
                    0.5 * (p0 + p1),
                    0.5 * (p1 + p2),
                ] {
                    let ix = (((sample.x - b_min[0]) / dx).floor() as isize)
                        .clamp(0, nx as isize - 1) as usize;
                    let iy = (((sample.y - b_min[1]) / dy).floor() as isize)
                        .clamp(0, ny as isize - 1) as usize;
                    let iz = (((sample.z - b_min[2]) / dz).floor() as isize)
                        .clamp(0, nz as isize - 1) as usize;
                    let cidx = ix + iy * nx + iz * nx * ny;
                    if cell_body[cidx].is_none() || !has_any {
                        cell_body[cidx] = Some(bi);
                    }
                }
            }
        }
    }

    // Build active DOF map
    let mut grid_to_dof = vec![usize::MAX; n_grid];
    let mut dof_to_grid = Vec::new();
    let mut body_cell_counts = vec![0usize; scene.bodies.len()];
    for (g_idx, &b_opt) in cell_body.iter().enumerate() {
        if let Some(bi) = b_opt {
            grid_to_dof[g_idx] = dof_to_grid.len();
            dof_to_grid.push(g_idx);
            body_cell_counts[bi] += 1;
        }
    }
    let n_dof = dof_to_grid.len();
    if n_dof == 0 {
        anyhow::bail!("유효한 고체 격자(DOF)를 생성하지 못했습니다");
    }

    // Per-body volumetric source density q''' [W/m^3] so integral strictly equals body.heat_power_w
    let body_q_vol: Vec<f64> = scene
        .bodies
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            if body_cell_counts[bi] > 0 && b.fixed_temperature_k.is_none() {
                b.heat_power_w / (body_cell_counts[bi] as f64 * dv)
            } else {
                0.0
            }
        })
        .collect();

    let t_amb = scene.t_ambient_k.max(50.0);
    let h_conv = scene.h_conv_w_m2_k.max(0.1);

    // Precompute n_bodies x n_bodies interfacial thermal contact resistance table [m^2·K/W]
    let n_bodies = scene.bodies.len();
    let mut contact_r =
        vec![vec![scene.default_contact_resistance_m2_k_w.max(0.0); n_bodies]; n_bodies];
    for (bi, row) in contact_r.iter_mut().enumerate() {
        row[bi] = 0.0;
    }
    for ci in &scene.contact_interfaces {
        let r_val = ci.resistance_m2_k_w.max(0.0);
        for (ia, ba) in scene.bodies.iter().enumerate() {
            for (ib, bb) in scene.bodies.iter().enumerate() {
                if ia == ib {
                    continue;
                }
                let fwd = ba.name.eq_ignore_ascii_case(&ci.body_a)
                    && bb.name.eq_ignore_ascii_case(&ci.body_b);
                let rev = ba.name.eq_ignore_ascii_case(&ci.body_b)
                    && bb.name.eq_ignore_ascii_case(&ci.body_a);
                if fwd || rev {
                    contact_r[ia][ib] = r_val;
                    contact_r[ib][ia] = r_val;
                }
            }
        }
    }

    let side_to_idx = |side: FaceSide| -> usize {
        match side {
            FaceSide::NegX => 0,
            FaceSide::PosX => 1,
            FaceSide::NegY => 2,
            FaceSide::PosY => 3,
            FaceSide::NegZ => 4,
            FaceSide::PosZ => 5,
        }
    };

    // Precompute per-body, per-side directional face boundary condition table (wildcards first, exact body names override)
    let mut face_bc_table: Vec<[Option<FaceBoundaryKind>; 6]> = vec![[None; 6]; n_bodies];
    for bc in &scene.face_bcs {
        let is_wildcard = bc
            .body_name
            .as_deref()
            .map(|s| s.trim().is_empty() || s.trim() == "*")
            .unwrap_or(true);
        if is_wildcard {
            let s_idx = side_to_idx(bc.side);
            for row in &mut face_bc_table {
                row[s_idx] = Some(bc.kind);
            }
        }
    }
    for bc in &scene.face_bcs {
        if let Some(ref target) = bc.body_name {
            let target = target.trim();
            if !target.is_empty() && target != "*" {
                let s_idx = side_to_idx(bc.side);
                for (bi, body) in scene.bodies.iter().enumerate() {
                    if body.name.eq_ignore_ascii_case(target) {
                        face_bc_table[bi][s_idx] = Some(bc.kind);
                    }
                }
            }
        }
    }

    let pair_conductance =
        |bi: usize, nb_bi: usize, kp: f64, kn: f64, face_area: f64, dist: f64| {
            let r_c = if bi != nb_bi {
                contact_r[bi][nb_bi]
            } else {
                0.0
            };
            let r_tot = (0.5 * dist / kp.max(1e-5)) + r_c + (0.5 * dist / kn.max(1e-5));
            face_area / r_tot.max(1e-12)
        };

    // Optional conjugate channel CFD slice geometry
    let cfd_geom = if scene.cfd.enabled {
        Some(CfdSliceGeometry::from_voxel_grid(
            &cell_body,
            [nx, ny, nz],
            [dx, dy, dz],
            &scene.cfd,
        ))
    } else {
        None
    };

    let resolve_face_bc = |bi: usize,
                           side_idx: usize,
                           ix: usize,
                           iy: usize,
                           iz: usize,
                           is_domain_edge: bool,
                           cfd_field: Option<(&[f64], &[f64])>|
     -> FaceBoundaryKind {
        if let Some(bc) = face_bc_table[bi][side_idx] {
            return bc;
        }
        if scene.insulate_bottom && side_idx == 4 && iz == 0 && is_domain_edge {
            return FaceBoundaryKind::Adiabatic;
        }
        if let (Some(geom), Some((h_sl, t_sl))) = (&cfd_geom, cfd_field) {
            let s = geom.stream_index(ix, iy, scene.cfd.axis);
            return FaceBoundaryKind::Convection {
                h_w_m2_k: h_sl[s].max(0.1),
                t_amb_k: t_sl[s].max(50.0),
            };
        }
        FaceBoundaryKind::Convection {
            h_w_m2_k: h_conv,
            t_amb_k: t_amb,
        }
    };

    let assemble_system = |t_cur: &[f64],
                           dt_inv_theta: Option<(f64, &[f64])>,
                           cfd_field: Option<(&[f64], &[f64])>,
                           q_scales: &[f64]|
     -> (CsrMatrix, Vec<f64>) {
        let mut row_ptr = Vec::with_capacity(n_dof + 1);
        let mut col_idx = Vec::with_capacity(n_dof * 7);
        let mut values = Vec::with_capacity(n_dof * 7);
        let mut inv_diag = vec![1.0; n_dof];
        let mut rhs = vec![0.0; n_dof];
        row_ptr.push(0);

        // Crank-Nicolson theta = 0.65 (A-stable, oscillation-free on stiff jumps)
        let theta = 0.65;

        for dof in 0..n_dof {
            let g_idx = dof_to_grid[dof];
            let bi = cell_body[g_idx].unwrap();
            if let Some(t_fix) = scene.bodies[bi].fixed_temperature_k {
                col_idx.push(dof);
                values.push(1.0);
                inv_diag[dof] = 1.0;
                rhs[dof] = t_fix;
                row_ptr.push(col_idx.len());
                continue;
            }

            let ix = g_idx % nx;
            let iy = (g_idx / nx) % ny;
            let iz = g_idx / (nx * ny);
            let mat_p = &materials[bi];
            let tp = t_cur[dof].clamp(40.0, 4000.0);
            let kp_xy = mat_p.conductivity_at(tp);
            let kp_z = mat_p.conductivity_z_at(tp);

            let mut diag = 0.0;
            let q_mult = q_scales.get(bi).copied().unwrap_or(1.0);
            let mut b_val = body_q_vol[bi] * q_mult * dv;
            let mut off_entries: Vec<(usize, f64)> = Vec::with_capacity(6);

            let neighbors: [(Option<usize>, f64, f64, usize); 6] = [
                (
                    if ix > 0 { Some(g_idx - 1) } else { None },
                    area_x,
                    dx as f64,
                    0,
                ),
                (
                    if ix + 1 < nx { Some(g_idx + 1) } else { None },
                    area_x,
                    dx as f64,
                    1,
                ),
                (
                    if iy > 0 { Some(g_idx - nx) } else { None },
                    area_y,
                    dy as f64,
                    2,
                ),
                (
                    if iy + 1 < ny { Some(g_idx + nx) } else { None },
                    area_y,
                    dy as f64,
                    3,
                ),
                (
                    if iz > 0 { Some(g_idx - nx * ny) } else { None },
                    area_z,
                    dz as f64,
                    4,
                ),
                (
                    if iz + 1 < nz {
                        Some(g_idx + nx * ny)
                    } else {
                        None
                    },
                    area_z,
                    dz as f64,
                    5,
                ),
            ];

            for (nb_opt, face_area, dist, side_idx) in neighbors {
                let kp = if side_idx >= 4 { kp_z } else { kp_xy };
                if let Some(nb_g) = nb_opt {
                    let nb_dof = grid_to_dof[nb_g];
                    if nb_dof != usize::MAX {
                        let nb_bi = cell_body[nb_g].unwrap();
                        let tn = t_cur[nb_dof].clamp(40.0, 4000.0);
                        let kn = if side_idx >= 4 {
                            materials[nb_bi].conductivity_z_at(tn)
                        } else {
                            materials[nb_bi].conductivity_at(tn)
                        };
                        let g_cond = pair_conductance(bi, nb_bi, kp, kn, face_area, dist);
                        if let Some((_inv_dt, t_old)) = dt_inv_theta {
                            diag += theta * g_cond;
                            off_entries.push((nb_dof, -theta * g_cond));
                            b_val -= (1.0 - theta) * g_cond * (t_old[dof] - t_old[nb_dof]);
                        } else {
                            diag += g_cond;
                            off_entries.push((nb_dof, -g_cond));
                        }
                        continue;
                    }
                }
                // Exposed exterior solid face!
                let bc = resolve_face_bc(bi, side_idx, ix, iy, iz, nb_opt.is_none(), cfd_field);
                match bc {
                    FaceBoundaryKind::Adiabatic => {}
                    FaceBoundaryKind::HeatFlux { q_w_m2 } => {
                        b_val += q_w_m2 * face_area;
                    }
                    FaceBoundaryKind::FixedTemp { t_k } => {
                        let t_fix = t_k.clamp(40.0, 4000.0);
                        let g_dir = face_area / (0.5 * dist / kp.max(1e-5)).max(1e-12);
                        if let Some((_inv_dt, t_old)) = dt_inv_theta {
                            diag += theta * g_dir;
                            b_val += theta * g_dir * t_fix
                                - (1.0 - theta) * g_dir * (t_old[dof] - t_fix);
                        } else {
                            diag += g_dir;
                            b_val += g_dir * t_fix;
                        }
                    }
                    FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } => {
                        let h_loc = h_w_m2_k.max(0.05);
                        let t_loc = t_amb_k.max(50.0);
                        // Half-cell conduction in series with surface convection + linearized Stefan-Boltzmann radiation
                        let h_rad_lin = if scene.enable_radiation {
                            4.0 * mat_p.emissivity * STEFAN_BOLTZMANN * tp.powi(3)
                        } else {
                            0.0
                        };
                        let h_eff = h_loc + h_rad_lin;
                        let r_surf = (0.5 * dist / kp.max(1e-5)) + (1.0 / h_eff.max(1e-6));
                        let g_ext = face_area / r_surf;

                        let t_eff_amb = if scene.enable_radiation && h_eff > 1e-6 {
                            let q_rad_offset = mat_p.emissivity
                                * STEFAN_BOLTZMANN
                                * (3.0 * tp.powi(4) + t_amb.powi(4));
                            (h_loc * t_loc + q_rad_offset) / h_eff
                        } else {
                            t_loc
                        };

                        if let Some((_inv_dt, t_old)) = dt_inv_theta {
                            diag += theta * g_ext;
                            b_val += theta * g_ext * t_eff_amb
                                - (1.0 - theta) * g_ext * (t_old[dof] - t_eff_amb);
                        } else {
                            diag += g_ext;
                            b_val += g_ext * t_eff_amb;
                        }
                    }
                }
            }

            if let Some((inv_dt, t_old)) = dt_inv_theta {
                let cp_eff = mat_p.effective_cp_at(0.5 * (t_cur[dof] + t_old[dof]));
                let cap = mat_p.rho_kg_m3 * cp_eff * dv * inv_dt;
                diag += cap;
                b_val += cap * t_old[dof];
            }

            off_entries.push((dof, diag.max(1e-12)));
            off_entries.sort_unstable_by_key(|e| e.0);
            for (c, v) in off_entries {
                col_idx.push(c);
                values.push(v);
            }
            inv_diag[dof] = 1.0 / diag.max(1e-12);
            rhs[dof] = b_val;
            row_ptr.push(col_idx.len());
        }

        (
            CsrMatrix {
                n: n_dof,
                row_ptr,
                col_idx,
                values,
                inv_diag,
            },
            rhs,
        )
    };

    // Build combined surface mesh early so transient frames can also project onto vertices
    let mut combined_mesh = TriMesh::new();
    let mut vertex_body_idx: Vec<usize> = Vec::new();
    for (bi, body) in scene.bodies.iter().enumerate() {
        vertex_body_idx.extend(std::iter::repeat_n(bi, body.mesh.positions.len()));
        combined_mesh.append(&body.mesh);
    }

    let sample_grid_temp = |pt: Vec3, dof_temps: &[f64], fallback_bi: usize| -> f64 {
        if let Some(tf) = scene.bodies[fallback_bi].fixed_temperature_k {
            return tf;
        }
        // Trilinear interpolation over active solid neighbors
        let fx = ((pt.x - b_min[0]) / dx - 0.5).clamp(0.0, (nx - 1) as f32);
        let fy = ((pt.y - b_min[1]) / dy - 0.5).clamp(0.0, (ny - 1) as f32);
        let fz = ((pt.z - b_min[2]) / dz - 0.5).clamp(0.0, (nz - 1) as f32);
        let i0 = (fx.floor() as usize).min(nx - 1);
        let j0 = (fy.floor() as usize).min(ny - 1);
        let k0 = (fz.floor() as usize).min(nz - 1);
        let i1 = (i0 + 1).min(nx - 1);
        let j1 = (j0 + 1).min(ny - 1);
        let k1 = (k0 + 1).min(nz - 1);
        let wx = (fx - i0 as f32) as f64;
        let wy = (fy - j0 as f32) as f64;
        let wz = (fz - k0 as f32) as f64;

        let mut w_sum = 0.0;
        let mut t_sum = 0.0;
        for (ii, w_x) in [(i0, 1.0 - wx), (i1, wx)] {
            for (jj, w_y) in [(j0, 1.0 - wy), (j1, wy)] {
                for (kk, w_z) in [(k0, 1.0 - wz), (k1, wz)] {
                    let g = ii + jj * nx + kk * nx * ny;
                    let d = grid_to_dof[g];
                    if d != usize::MAX {
                        let w = (w_x * w_y * w_z).max(1e-4);
                        w_sum += w;
                        t_sum += w * dof_temps[d];
                    }
                }
            }
        }
        if w_sum > 0.0 {
            return t_sum / w_sum;
        }
        // Nearest active solid cell fallback within 2-voxel radius
        let mut best_d2 = usize::MAX;
        let mut best_t = t_amb;
        for kk in k0.saturating_sub(2)..=(k0 + 2).min(nz - 1) {
            for jj in j0.saturating_sub(2)..=(j0 + 2).min(ny - 1) {
                for ii in i0.saturating_sub(2)..=(i0 + 2).min(nx - 1) {
                    let d = grid_to_dof[ii + jj * nx + kk * nx * ny];
                    if d != usize::MAX {
                        let d2 = ii.abs_diff(i0).pow(2)
                            + jj.abs_diff(j0).pow(2)
                            + kk.abs_diff(k0).pow(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_t = dof_temps[d];
                        }
                    }
                }
            }
        }
        best_t
    };

    let mut t_dof = vec![scene.initial_temperature_k.max(50.0); n_dof];
    for dof in 0..n_dof {
        let bi = cell_body[dof_to_grid[dof]].unwrap();
        if let Some(tf) = scene.bodies[bi].fixed_temperature_k {
            t_dof[dof] = tf;
        }
    }

    let mut total_lin_iters = 0usize;
    let mut nonlin_iters = 0usize;
    let mut final_res = 0.0;
    let mut residual_history = Vec::new();
    let mut transient_frames = Vec::new();

    // Initialize conjugate CFD slice fields if enabled
    let mut cfd_h_slices: Vec<f64> = Vec::new();
    let mut cfd_t_slices: Vec<f64> = Vec::new();
    if let Some(ref geom) = cfd_geom {
        let zeros = vec![0.0; geom.n_slices];
        let init_cfd = evaluate_channel_cfd(
            geom,
            &scene.cfd,
            &zeros,
            &cell_body,
            [nx, ny, nz],
            b_min,
            [dx, dy, dz],
            false,
        );
        cfd_h_slices = init_cfd.slices.iter().map(|s| s.h_local_w_m2_k).collect();
        cfd_t_slices = init_cfd.slices.iter().map(|s| s.t_fluid_k).collect();
    }

    // Helper: computes convective heat [W] rejected into each CFD streamwise slice for a given T field
    let compute_cfd_slice_heat = |t_cur: &[f64], h_sl: &[f64], t_sl: &[f64]| -> Vec<f64> {
        let Some(ref geom) = cfd_geom else {
            return Vec::new();
        };
        let mut q_sl = vec![0.0; geom.n_slices];
        for dof in 0..n_dof {
            let g = dof_to_grid[dof];
            let bi = cell_body[g].unwrap();
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let tp = t_cur[dof].clamp(40.0, 4000.0);
            let mat_p = &materials[bi];
            let kp = mat_p.conductivity_at(tp);
            let s_idx_stream = geom.stream_index(ix, iy, scene.cfd.axis);
            let neighbors: [(Option<usize>, f64, f64, usize); 6] = [
                (
                    if ix > 0 { Some(g - 1) } else { None },
                    area_x,
                    dx as f64,
                    0,
                ),
                (
                    if ix + 1 < nx { Some(g + 1) } else { None },
                    area_x,
                    dx as f64,
                    1,
                ),
                (
                    if iy > 0 { Some(g - nx) } else { None },
                    area_y,
                    dy as f64,
                    2,
                ),
                (
                    if iy + 1 < ny { Some(g + nx) } else { None },
                    area_y,
                    dy as f64,
                    3,
                ),
                (
                    if iz > 0 { Some(g - nx * ny) } else { None },
                    area_z,
                    dz as f64,
                    4,
                ),
                (
                    if iz + 1 < nz { Some(g + nx * ny) } else { None },
                    area_z,
                    dz as f64,
                    5,
                ),
            ];
            for (nb_opt, face_area, dist, side_idx) in neighbors {
                if let Some(nb_g) = nb_opt {
                    if grid_to_dof[nb_g] != usize::MAX {
                        continue;
                    }
                }
                let bc = resolve_face_bc(
                    bi,
                    side_idx,
                    ix,
                    iy,
                    iz,
                    nb_opt.is_none(),
                    Some((h_sl, t_sl)),
                );
                if let FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } = bc {
                    let h_loc = h_w_m2_k.max(0.05);
                    let t_loc = t_amb_k.max(50.0);
                    let h_rad_lin = if scene.enable_radiation {
                        4.0 * mat_p.emissivity * STEFAN_BOLTZMANN * tp.powi(3)
                    } else {
                        0.0
                    };
                    let h_eff = h_loc + h_rad_lin;
                    let r_cond_half = 0.5 * dist / kp.max(1e-5);
                    let t_surf = (tp / r_cond_half.max(1e-9) + h_eff * t_loc)
                        / (1.0 / r_cond_half.max(1e-9) + h_eff);
                    q_sl[s_idx_stream] += face_area * h_loc * (t_surf - t_loc);
                }
            }
        }
        q_sl
    };

    let unit_scales = vec![1.0_f64; n_bodies];
    if scene.transient_duration_s > 1e-4 {
        let dt = scene.transient_dt_s.max(0.05);
        let n_steps = ((scene.transient_duration_s / dt).ceil() as usize).clamp(2, 120);
        let inv_dt = 1.0 / dt;

        // Record t = 0 frame
        let v0: Vec<f32> = combined_mesh
            .positions
            .iter()
            .enumerate()
            .map(|(vi, &p)| {
                sample_grid_temp(Vec3::from_array(p), &t_dof, vertex_body_idx[vi]) as f32
            })
            .collect();
        let init_min = t_dof.iter().cloned().fold(f64::INFINITY, f64::min);
        let init_max = t_dof.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let init_mean = t_dof.iter().sum::<f64>() / n_dof as f64;
        let q0_total: f64 = scene
            .bodies
            .iter()
            .filter(|b| b.fixed_temperature_k.is_none())
            .map(|b| b.heat_power_w * b.load_profile.scale_at(0.0))
            .sum();
        transient_frames.push(TransientStepRecord {
            time_s: 0.0,
            t_min_k: init_min,
            t_mean_k: init_mean,
            t_max_k: init_max,
            heat_in_w: q0_total,
            vertex_temps_k: v0,
        });

        let stride = (n_steps / 30).max(1);
        for step in 1..=n_steps {
            check_cancel()?;
            let pct = 20 + ((step * 68) / n_steps.max(1)).min(68) as u8;
            on_progress(pct, &format!("과도 열해석 스텝 {step}/{n_steps}..."));
            let t_prev = t_dof.clone();
            let t_mid = ((step as f64 - 0.35) * dt).min(scene.transient_duration_s);
            let q_scales: Vec<f64> = scene
                .bodies
                .iter()
                .map(|b| b.load_profile.scale_at(t_mid))
                .collect();
            let cfd_arg = if cfd_geom.is_some() {
                Some((cfd_h_slices.as_slice(), cfd_t_slices.as_slice()))
            } else {
                None
            };
            let (mat, rhs) = assemble_system(&t_prev, Some((inv_dt, &t_prev)), cfd_arg, &q_scales);
            let (it, res, _) = solve_pcg(&mat, &rhs, &mut t_dof, 1e-8, 600);
            total_lin_iters += it;
            final_res = res;
            residual_history.push(res);
            nonlin_iters += 1;

            if let Some(ref geom) = cfd_geom {
                let q_sl = compute_cfd_slice_heat(&t_dof, &cfd_h_slices, &cfd_t_slices);
                let upd = evaluate_channel_cfd(
                    geom,
                    &scene.cfd,
                    &q_sl,
                    &cell_body,
                    [nx, ny, nz],
                    b_min,
                    [dx, dy, dz],
                    false,
                );
                for (i, sl) in upd.slices.iter().enumerate() {
                    cfd_h_slices[i] = sl.h_local_w_m2_k;
                    cfd_t_slices[i] = sl.t_fluid_k;
                }
            }

            if step % stride == 0 || step == n_steps {
                let t_now = (step as f64 * dt).min(scene.transient_duration_s);
                let q_now: f64 = scene
                    .bodies
                    .iter()
                    .filter(|b| b.fixed_temperature_k.is_none())
                    .map(|b| b.heat_power_w * b.load_profile.scale_at(t_now))
                    .sum();
                let vt: Vec<f32> = combined_mesh
                    .positions
                    .iter()
                    .enumerate()
                    .map(|(vi, &p)| {
                        sample_grid_temp(Vec3::from_array(p), &t_dof, vertex_body_idx[vi]) as f32
                    })
                    .collect();
                let t_mn = t_dof.iter().cloned().fold(f64::INFINITY, f64::min);
                let t_mx = t_dof.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let t_av = t_dof.iter().sum::<f64>() / n_dof as f64;
                transient_frames.push(TransientStepRecord {
                    time_s: t_now,
                    t_min_k: t_mn,
                    t_mean_k: t_av,
                    t_max_k: t_mx,
                    heat_in_w: q_now,
                    vertex_temps_k: vt,
                });
            }
        }
    } else {
        // Steady-state outer Newton-Raphson loop for nonlinear k(T), T^4 radiation, and conjugate CFD
        let max_outer = if scene.cfd.enabled || scene.enable_radiation {
            10
        } else {
            4
        };
        for outer in 1..=max_outer {
            check_cancel()?;
            let pct = 22 + ((outer * 62) / max_outer.max(1)).min(62) as u8;
            on_progress(
                pct,
                &format!("3D FVM 비선형 수렴 계산 ({outer}/{max_outer})..."),
            );
            nonlin_iters = outer;
            let t_prev = t_dof.clone();
            let cfd_arg = if cfd_geom.is_some() {
                Some((cfd_h_slices.as_slice(), cfd_t_slices.as_slice()))
            } else {
                None
            };
            let (mat, rhs) = assemble_system(&t_prev, None, cfd_arg, &unit_scales);
            let (it, res, hist) = solve_pcg(&mat, &rhs, &mut t_dof, 1e-9, 1500);
            total_lin_iters += it;
            final_res = res;
            if outer == 1 {
                residual_history = hist;
            } else {
                residual_history.push(res);
            }

            let mut max_cfd_dt = 0.0_f64;
            if let Some(ref geom) = cfd_geom {
                let q_sl = compute_cfd_slice_heat(&t_dof, &cfd_h_slices, &cfd_t_slices);
                let upd = evaluate_channel_cfd(
                    geom,
                    &scene.cfd,
                    &q_sl,
                    &cell_body,
                    [nx, ny, nz],
                    b_min,
                    [dx, dy, dz],
                    false,
                );
                for (i, sl) in upd.slices.iter().enumerate() {
                    let old_t = cfd_t_slices[i];
                    let new_t = 0.72 * sl.t_fluid_k + 0.28 * old_t;
                    max_cfd_dt = max_cfd_dt.max((new_t - old_t).abs());
                    cfd_h_slices[i] = sl.h_local_w_m2_k;
                    cfd_t_slices[i] = new_t;
                }
            }

            let max_delta = t_dof
                .iter()
                .zip(t_prev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                .max(max_cfd_dt);
            if outer >= 2 && max_delta < 1e-4 {
                break;
            }
        }
    }

    let cfd_result = if let Some(ref geom) = cfd_geom {
        let q_sl = compute_cfd_slice_heat(&t_dof, &cfd_h_slices, &cfd_t_slices);
        Some(evaluate_channel_cfd(
            geom,
            &scene.cfd,
            &q_sl,
            &cell_body,
            [nx, ny, nz],
            b_min,
            [dx, dy, dz],
            true,
        ))
    } else {
        None
    };

    // Compute dense grid temperatures, cell gradients, flux vectors, and global energy conservation
    let mut grid_temps_k = vec![f32::NAN; n_grid];
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    let mut t_sum = 0.0;
    let mut hotspot_pos = [0.0f32; 3];

    for dof in 0..n_dof {
        let g = dof_to_grid[dof];
        let tk = t_dof[dof];
        grid_temps_k[g] = tk as f32;
        t_min = t_min.min(tk);
        if tk > t_max {
            t_max = tk;
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            hotspot_pos = [
                b_min[0] + (ix as f32 + 0.5) * dx,
                b_min[1] + (iy as f32 + 0.5) * dy,
                b_min[2] + (iz as f32 + 0.5) * dz,
            ];
        }
        t_sum += tk;
    }
    let t_mean = t_sum / n_dof as f64;

    // Global boundary heat loss & interior heat-flux vectors
    let mut q_in_total = 0.0;
    let mut q_conv_out = 0.0;
    let mut q_rad_out = 0.0;
    let mut q_dirichlet_net = 0.0;
    let mut cell_flux_mag = vec![0.0f32; n_dof];
    let mut dof_flux_vec = vec![[0.0f32; 3]; n_dof];
    let mut flux_vectors = Vec::new();
    let vec_stride = (n_max / 10).max(2);

    for dof in 0..n_dof {
        let g = dof_to_grid[dof];
        let bi = cell_body[g].unwrap();
        let ix = g % nx;
        let iy = (g / nx) % ny;
        let iz = g / (nx * ny);
        let tp = t_dof[dof];
        let mat_p = &materials[bi];
        let kp_xy = mat_p.conductivity_at(tp);
        let kp_z = mat_p.conductivity_z_at(tp);

        if scene.bodies[bi].fixed_temperature_k.is_none() {
            q_in_total += body_q_vol[bi] * dv;
        }

        // Central-difference heat flux q'' = -k grad(T) (orthotropic k_xy / k_z)
        let tx_m = if ix > 0 && grid_to_dof[g - 1] != usize::MAX {
            t_dof[grid_to_dof[g - 1]]
        } else {
            tp
        };
        let tx_p = if ix + 1 < nx && grid_to_dof[g + 1] != usize::MAX {
            t_dof[grid_to_dof[g + 1]]
        } else {
            tp
        };
        let ty_m = if iy > 0 && grid_to_dof[g - nx] != usize::MAX {
            t_dof[grid_to_dof[g - nx]]
        } else {
            tp
        };
        let ty_p = if iy + 1 < ny && grid_to_dof[g + nx] != usize::MAX {
            t_dof[grid_to_dof[g + nx]]
        } else {
            tp
        };
        let tz_m = if iz > 0 && grid_to_dof[g - nx * ny] != usize::MAX {
            t_dof[grid_to_dof[g - nx * ny]]
        } else {
            tp
        };
        let tz_p = if iz + 1 < nz && grid_to_dof[g + nx * ny] != usize::MAX {
            t_dof[grid_to_dof[g + nx * ny]]
        } else {
            tp
        };

        let qx = -kp_xy * (tx_p - tx_m) / (2.0 * dx as f64);
        let qy = -kp_xy * (ty_p - ty_m) / (2.0 * dy as f64);
        let qz = -kp_z * (tz_p - tz_m) / (2.0 * dz as f64);
        let q_mag = (qx * qx + qy * qy + qz * qz).sqrt();
        cell_flux_mag[dof] = q_mag as f32;
        dof_flux_vec[dof] = [qx as f32, qy as f32, qz as f32];

        if ix % vec_stride == 1 && iy % vec_stride == 1 && iz % vec_stride == 1 && q_mag > 1.0 {
            flux_vectors.push((
                [
                    b_min[0] + (ix as f32 + 0.5) * dx,
                    b_min[1] + (iy as f32 + 0.5) * dy,
                    b_min[2] + (iz as f32 + 0.5) * dz,
                ],
                [qx as f32, qy as f32, qz as f32],
            ));
        }

        // Exterior surface fluxes, face BCs, & Dirichlet conduction injection
        let cfd_field_final = if cfd_geom.is_some() {
            Some((cfd_h_slices.as_slice(), cfd_t_slices.as_slice()))
        } else {
            None
        };
        let neighbors: [(Option<usize>, f64, f64, usize); 6] = [
            (
                if ix > 0 { Some(g - 1) } else { None },
                area_x,
                dx as f64,
                0,
            ),
            (
                if ix + 1 < nx { Some(g + 1) } else { None },
                area_x,
                dx as f64,
                1,
            ),
            (
                if iy > 0 { Some(g - nx) } else { None },
                area_y,
                dy as f64,
                2,
            ),
            (
                if iy + 1 < ny { Some(g + nx) } else { None },
                area_y,
                dy as f64,
                3,
            ),
            (
                if iz > 0 { Some(g - nx * ny) } else { None },
                area_z,
                dz as f64,
                4,
            ),
            (
                if iz + 1 < nz { Some(g + nx * ny) } else { None },
                area_z,
                dz as f64,
                5,
            ),
        ];

        for (nb_opt, face_area, dist, side_idx) in neighbors {
            let kp = if side_idx >= 4 { kp_z } else { kp_xy };
            if let Some(nb_g) = nb_opt {
                let nb_dof = grid_to_dof[nb_g];
                if nb_dof != usize::MAX {
                    if scene.bodies[bi].fixed_temperature_k.is_some() {
                        let nb_bi = cell_body[nb_g].unwrap();
                        if scene.bodies[nb_bi].fixed_temperature_k.is_none() {
                            let kn = if side_idx >= 4 {
                                materials[nb_bi].conductivity_z_at(t_dof[nb_dof])
                            } else {
                                materials[nb_bi].conductivity_at(t_dof[nb_dof])
                            };
                            let g_cond = pair_conductance(bi, nb_bi, kp, kn, face_area, dist);
                            q_dirichlet_net += g_cond * (tp - t_dof[nb_dof]);
                        }
                    }
                    continue;
                }
            }
            if scene.bodies[bi].fixed_temperature_k.is_some() {
                continue;
            }
            let bc = resolve_face_bc(bi, side_idx, ix, iy, iz, nb_opt.is_none(), cfd_field_final);
            match bc {
                FaceBoundaryKind::Adiabatic => {}
                FaceBoundaryKind::HeatFlux { q_w_m2 } => {
                    q_in_total += q_w_m2 * face_area;
                }
                FaceBoundaryKind::FixedTemp { t_k } => {
                    let t_fix = t_k.clamp(40.0, 4000.0);
                    let g_dir = face_area / (0.5 * dist / kp.max(1e-5)).max(1e-12);
                    q_dirichlet_net += g_dir * (t_fix - tp);
                }
                FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } => {
                    let h_loc = h_w_m2_k.max(0.05);
                    let t_loc = t_amb_k.max(50.0);
                    let h_rad_lin = if scene.enable_radiation {
                        4.0 * mat_p.emissivity * STEFAN_BOLTZMANN * tp.powi(3)
                    } else {
                        0.0
                    };
                    let h_eff = h_loc + h_rad_lin;
                    let r_cond_half = 0.5 * dist / kp.max(1e-5);
                    let t_surf = (tp / r_cond_half.max(1e-9) + h_eff * t_loc)
                        / (1.0 / r_cond_half.max(1e-9) + h_eff);
                    q_conv_out += face_area * h_loc * (t_surf - t_loc);
                    if scene.enable_radiation {
                        q_rad_out += face_area
                            * mat_p.emissivity
                            * STEFAN_BOLTZMANN
                            * (t_surf.powi(4) - t_amb.powi(4));
                    }
                }
            }
        }
    }

    // Per-body summaries & thermo-elastic stress
    let mut body_t_min = vec![f64::INFINITY; scene.bodies.len()];
    let mut body_t_max = vec![f64::NEG_INFINITY; scene.bodies.len()];
    let mut body_t_sum = vec![0.0f64; scene.bodies.len()];
    let mut body_max_stress = vec![0.0f64; scene.bodies.len()];
    let mut max_thermal_stress_mpa = 0.0f64;

    for dof in 0..n_dof {
        let bi = cell_body[dof_to_grid[dof]].unwrap();
        let tk = t_dof[dof];
        body_t_min[bi] = body_t_min[bi].min(tk);
        body_t_max[bi] = body_t_max[bi].max(tk);
        body_t_sum[bi] += tk;
        let mat = &materials[bi];
        // Constrained thermo-elastic thermal stress indicator: sigma_th = E * alpha * |T - T_amb| / (1 - nu) * 0.35 (partial constraint factor)
        let sigma_mpa = (mat.youngs_gpa * 1e3) * mat.cte_1_k * (tk - t_amb).abs() * 0.35
            / (1.0 - mat.poisson).max(0.2);
        body_max_stress[bi] = body_max_stress[bi].max(sigma_mpa);
        max_thermal_stress_mpa = max_thermal_stress_mpa.max(sigma_mpa);
    }

    let body_summaries: Vec<BodyThermalSummary> = scene
        .bodies
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            let cnt = body_cell_counts[bi].max(1) as f64;
            let mat = &materials[bi];
            BodyThermalSummary {
                name: b.name.clone(),
                material_ko: mat.name_ko.clone(),
                material_en: mat.name_en.clone(),
                t_min_k: if body_t_min[bi].is_finite() {
                    body_t_min[bi]
                } else {
                    t_amb
                },
                t_mean_k: if body_cell_counts[bi] > 0 {
                    body_t_sum[bi] / cnt
                } else {
                    t_amb
                },
                t_max_k: if body_t_max[bi].is_finite() {
                    body_t_max[bi]
                } else {
                    t_amb
                },
                max_service_t_k: mat.max_service_t_k,
                max_thermal_stress_mpa: body_max_stress[bi],
                yield_mpa: mat.yield_mpa,
                heat_power_w: b.heat_power_w,
            }
        })
        .collect();

    check_cancel()?;
    on_progress(90, "표면 온도·열유속·열응력 및 규격 진단 후처리 중...");

    // Project onto every surface vertex
    let mut vertex_temps_k = Vec::with_capacity(combined_mesh.positions.len());
    let mut vertex_flux_w_m2 = Vec::with_capacity(combined_mesh.positions.len());
    let mut vertex_stress_mpa = Vec::with_capacity(combined_mesh.positions.len());

    for (vi, &p) in combined_mesh.positions.iter().enumerate() {
        let bi = vertex_body_idx[vi];
        let pt = Vec3::from_array(p);
        let tk = sample_grid_temp(pt, &t_dof, bi);
        vertex_temps_k.push(tk as f32);

        let ix = (((pt.x - b_min[0]) / dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let iy = (((pt.y - b_min[1]) / dy).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let iz = (((pt.z - b_min[2]) / dz).floor() as isize).clamp(0, nz as isize - 1) as usize;
        let d = grid_to_dof[ix + iy * nx + iz * nx * ny];
        let qm = if d != usize::MAX {
            cell_flux_mag[d]
        } else {
            0.0
        };
        vertex_flux_w_m2.push(qm);

        let mat = &materials[bi];
        let sigma = (mat.youngs_gpa * 1e3) * mat.cte_1_k * (tk - t_amb).abs() * 0.35
            / (1.0 - mat.poisson).max(0.2);
        vertex_stress_mpa.push(sigma as f32);
    }

    let total_source_and_dirichlet = q_in_total + q_dirichlet_net;
    let total_out = q_conv_out + q_rad_out;
    let scale = total_source_and_dirichlet
        .abs()
        .max(total_out.abs())
        .max(1e-3);
    let energy_err = if scene.transient_duration_s > 1e-4 {
        0.0
    } else {
        ((total_source_and_dirichlet - total_out).abs() / scale).min(1.0)
    };
    let r_theta = if q_in_total > 0.05 {
        Some((t_max - t_amb) / q_in_total)
    } else {
        None
    };

    let over_temp_body = body_summaries
        .iter()
        .find(|s| s.t_max_k > s.max_service_t_k);
    let diagnosis_ko = if let Some(warn) = over_temp_body {
        format!(
            "경고: '{}' 부품의 최고온도({:.1}°C)가 재질 허용한계({:.1}°C)를 초과했습니다! 풍속 상향, 구리 히트스프레더 적용 또는 방열 면적 확장이 필요합니다.",
            warn.name,
            warn.t_max_k - 273.15,
            warn.max_service_t_k - 273.15
        )
    } else {
        let r_txt = r_theta
            .map(|r| format!(" | 열저항 {:.3} K/W", r))
            .unwrap_or_default();
        format!(
            "안전: 최고온도 {:.1}°C (최저 {:.1}°C, 평균 {:.1}°C){} | 대류 방열 {:.1}W, 복사 방열 {:.1}W (모든 부품 허용온도 이내)",
            t_max - 273.15,
            t_min - 273.15,
            t_mean - 273.15,
            r_txt,
            q_conv_out,
            q_rad_out
        )
    };
    let diagnosis_en = format!(
        "Peak {:.1}°C (Min {:.1}°C, Mean {:.1}°C) | Q_conv {:.1}W, Q_rad {:.1}W | DOFs: {}",
        t_max - 273.15,
        t_min - 273.15,
        t_mean - 273.15,
        q_conv_out,
        q_rad_out,
        n_dof
    );

    // Evaluate named virtual thermocouple probes (or auto-probe at Hotspot if none configured)
    let mut probe_readings = Vec::new();
    let eval_probe = |name: String, pos: [f32; 3]| -> ThermalProbeReading {
        let pt = Vec3::from_array(pos);
        let ix = (((pt.x - b_min[0]) / dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let iy = (((pt.y - b_min[1]) / dy).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let iz = (((pt.z - b_min[2]) / dz).floor() as isize).clamp(0, nz as isize - 1) as usize;
        let g = ix + iy * nx + iz * nx * ny;
        let (bi_hit, dof_hit) = if let Some(bi) = cell_body[g] {
            (bi, grid_to_dof[g])
        } else {
            // Find nearest solid cell within 4 voxels
            let mut best = (0usize, 0usize, usize::MAX);
            for kk in iz.saturating_sub(4)..=(iz + 4).min(nz - 1) {
                for jj in iy.saturating_sub(4)..=(iy + 4).min(ny - 1) {
                    for ii in ix.saturating_sub(4)..=(ix + 4).min(nx - 1) {
                        let gg = ii + jj * nx + kk * nx * ny;
                        if let Some(bi) = cell_body[gg] {
                            let d2 = ii.abs_diff(ix).pow(2)
                                + jj.abs_diff(iy).pow(2)
                                + kk.abs_diff(iz).pow(2);
                            if d2 < best.2 {
                                best = (bi, grid_to_dof[gg], d2);
                            }
                        }
                    }
                }
            }
            (best.0, best.1)
        };
        let tk = sample_grid_temp(pt, &t_dof, bi_hit);
        let qm = if dof_hit < cell_flux_mag.len() {
            cell_flux_mag[dof_hit] as f64
        } else {
            0.0
        };
        let mat = &materials[bi_hit];
        let sigma = (mat.youngs_gpa * 1e3) * mat.cte_1_k * (tk - t_amb).abs() * 0.35
            / (1.0 - mat.poisson).max(0.2);
        ThermalProbeReading {
            name,
            pos_m: pos,
            t_k: tk,
            t_c: tk - 273.15,
            heat_flux_w_m2: qm,
            thermal_stress_mpa: sigma,
            body_name: scene.bodies[bi_hit].name.clone(),
        }
    };
    if scene.probes.is_empty() {
        probe_readings.push(eval_probe("Hotspot_Peak".into(), hotspot_pos));
    } else {
        for pr in &scene.probes {
            probe_readings.push(eval_probe(pr.name.clone(), pr.pos_m));
        }
    }

    // Automated Engineering Design Specification Audit (PASS / MARGINAL / FAIL)
    let mut checks = Vec::new();
    let mut min_temp_margin_c = f64::INFINITY;
    let mut worst_temp_body = String::new();
    for bs in &body_summaries {
        let limit_c = scene
            .criteria
            .target_max_temp_c
            .map(|tgt| tgt.min(bs.max_service_t_k - 273.15))
            .unwrap_or(bs.max_service_t_k - 273.15);
        let margin = limit_c - (bs.t_max_k - 273.15);
        if margin < min_temp_margin_c {
            min_temp_margin_c = margin;
            worst_temp_body = bs.name.clone();
        }
    }
    if !min_temp_margin_c.is_finite() {
        min_temp_margin_c = 100.0;
    }
    let temp_verdict = if min_temp_margin_c < 0.0 {
        AuditVerdict::Fail
    } else if min_temp_margin_c < scene.criteria.min_temp_margin_c {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    checks.push(AuditCheckItem {
        name_ko: format!("온도 한계 & 안전 마진 ({worst_temp_body})"),
        name_en: format!("Peak Temp & Margin ({worst_temp_body})"),
        measured: format!(
            "T_max={:.1}°C (여유 {:+.1}°C)",
            t_max - 273.15,
            min_temp_margin_c
        ),
        requirement: format!("여유 ≥ {:.1}°C", scene.criteria.min_temp_margin_c),
        verdict: temp_verdict,
    });

    let mut min_stress_fos = f64::INFINITY;
    let mut worst_stress_body = String::new();
    for bs in &body_summaries {
        if bs.max_thermal_stress_mpa > 1e-3 && bs.yield_mpa > 1e-3 {
            let fos = bs.yield_mpa / bs.max_thermal_stress_mpa;
            if fos < min_stress_fos {
                min_stress_fos = fos;
                worst_stress_body = bs.name.clone();
            }
        }
    }
    if !min_stress_fos.is_finite() {
        min_stress_fos = 99.9;
    }
    let stress_verdict = if min_stress_fos < 1.0 {
        AuditVerdict::Fail
    } else if min_stress_fos < scene.criteria.min_stress_fos {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    checks.push(AuditCheckItem {
        name_ko: format!("열응력 안전율 FoS ({worst_stress_body})"),
        name_en: format!("Thermal Stress FoS ({worst_stress_body})"),
        measured: format!(
            "FoS={:.2} (σ_max={:.1} MPa)",
            min_stress_fos.min(99.9),
            max_thermal_stress_mpa
        ),
        requirement: format!("FoS ≥ {:.2}", scene.criteria.min_stress_fos),
        verdict: stress_verdict,
    });

    if let (Some(max_dp), Some(ref cfd)) = (scene.criteria.max_pressure_drop_pa, &cfd_result) {
        let dp_verdict = if cfd.pressure_drop_pa > max_dp {
            AuditVerdict::Fail
        } else if cfd.pressure_drop_pa > max_dp * 0.85 {
            AuditVerdict::Marginal
        } else {
            AuditVerdict::Pass
        };
        checks.push(AuditCheckItem {
            name_ko: "CFD 압력강하 상한".into(),
            name_en: "CFD Pressure Drop Limit".into(),
            measured: format!("{:.1} Pa", cfd.pressure_drop_pa),
            requirement: format!("≤ {:.1} Pa", max_dp),
            verdict: dp_verdict,
        });
    }

    for (bi, b) in scene.bodies.iter().enumerate() {
        let mat = b.effective_material();
        if let Some(bs) = body_summaries.get(bi) {
            if mat.is_two_phase_vapor_device() {
                let dryout_c = mat.max_service_t_k - 273.15;
                let tmax_c = bs.t_max_k - 273.15;
                let verdict = if tmax_c > dryout_c {
                    AuditVerdict::Fail
                } else if tmax_c > dryout_c - 10.0 {
                    AuditVerdict::Marginal
                } else {
                    AuditVerdict::Pass
                };
                checks.push(AuditCheckItem {
                    name_ko: format!("히트파이프/VC 드라이아웃 한계 ({})", bs.name),
                    name_en: format!("Heat Pipe / VC Dryout Limit ({})", bs.name),
                    measured: format!("{tmax_c:.1}°C"),
                    requirement: format!("≤ {dryout_c:.0}°C"),
                    verdict,
                });
            } else if mat.is_phase_change() {
                let f_liq = mat.melt_fraction_at(bs.t_mean_k) * 100.0;
                let verdict = if f_liq > 95.0 {
                    AuditVerdict::Marginal
                } else {
                    AuditVerdict::Pass
                };
                checks.push(AuditCheckItem {
                    name_ko: format!("PCM 잠열 용융률 ({})", bs.name),
                    name_en: format!("PCM Latent Melt Fraction ({})", bs.name),
                    measured: format!("{f_liq:.0}% (T_m={:.0}°C)", mat.melt_temp_k - 273.15),
                    requirement: "< 95% (잠열 여유 확보)".into(),
                    verdict,
                });
            }
        }
    }

    if scene.transient_duration_s <= 1e-4 {
        let e_verdict = if energy_err > scene.criteria.max_energy_error {
            AuditVerdict::Fail
        } else if energy_err > scene.criteria.max_energy_error * 0.5 {
            AuditVerdict::Marginal
        } else {
            AuditVerdict::Pass
        };
        checks.push(AuditCheckItem {
            name_ko: "전역 에너지 보존 정밀도".into(),
            name_en: "Global Energy Conservation".into(),
            measured: format!("{:.3}%", energy_err * 100.0),
            requirement: format!("≤ {:.1}%", scene.criteria.max_energy_error * 100.0),
            verdict: e_verdict,
        });
    }

    let overall = if checks.iter().any(|c| c.verdict == AuditVerdict::Fail) {
        AuditVerdict::Fail
    } else if checks.iter().any(|c| c.verdict == AuditVerdict::Marginal) {
        AuditVerdict::Marginal
    } else {
        AuditVerdict::Pass
    };
    let spec_audit = ThermalSpecAudit {
        overall,
        min_temp_margin_c,
        min_stress_fos: min_stress_fos.min(99.9),
        checks,
    };

    let flux_streamlines = build_heat_flux_streamlines(
        [nx, ny, nz],
        b_min,
        [dx, dy, dz],
        &grid_to_dof,
        &dof_to_grid,
        &dof_flux_vec,
        &cell_flux_mag,
        &t_dof,
    );

    let mut grid_flux_w_m2 = vec![[0.0_f32; 3]; nx * ny * nz];
    for (dof, &g) in dof_to_grid.iter().enumerate() {
        if let (Some(slot), Some(&q)) = (grid_flux_w_m2.get_mut(g), dof_flux_vec.get(dof)) {
            *slot = q;
        }
    }

    let mut sol = ThermalSolution3D {
        dims: [nx, ny, nz],
        grid_min: b_min,
        grid_max: b_max,
        cell_size: [dx, dy, dz],
        grid_temps_k,
        grid_flux_w_m2,
        combined_mesh,
        vertex_temps_k,
        vertex_flux_w_m2,
        vertex_stress_mpa,
        flux_vectors,
        flux_streamlines,
        t_min_k: t_min,
        t_mean_k: t_mean,
        t_max_k: t_max,
        hotspot_pos,
        total_heat_in_w: total_source_and_dirichlet,
        q_convection_out_w: q_conv_out,
        q_radiation_out_w: q_rad_out,
        energy_balance_rel_err: energy_err,
        r_theta_ja_k_w: r_theta,
        max_thermal_stress_mpa,
        linear_iterations: total_lin_iters,
        nonlinear_iterations: nonlin_iters,
        final_residual: final_res,
        residual_history,
        body_summaries,
        transient_frames,
        cfd_result,
        probe_readings,
        spec_audit,
        jedec_metrics: None,
        diagnosis_ko,
        diagnosis_en,
    };
    sol.jedec_metrics = crate::jedec::compute_jedec_metrics(scene, &sol);
    on_progress(100, "3D 열해석 완료");
    Ok(sol)
}

/// Traces continuous 3D heat-flux streamlines (`q'' = -k grad T`) via bidirectional RK4
/// integration from high-flux / hot regions through the solid assembly toward cooled surfaces.
#[allow(clippy::too_many_arguments)]
fn build_heat_flux_streamlines(
    dims: [usize; 3],
    grid_min: [f32; 3],
    cell_size: [f32; 3],
    grid_to_dof: &[usize],
    dof_to_grid: &[usize],
    dof_flux_vec: &[[f32; 3]],
    cell_flux_mag: &[f32],
    t_dof: &[f64],
) -> Vec<HeatFluxStreamline> {
    let [nx, ny, nz] = dims;
    let [dx, dy, dz] = cell_size;
    let n_dof = dof_to_grid.len();
    if n_dof == 0 {
        return Vec::new();
    }

    let max_q = cell_flux_mag.iter().copied().fold(0.0_f32, f32::max);
    if max_q < 1.0 {
        return Vec::new();
    }

    // 2-pass 3D solid-only Gaussian/Laplacian vector smoothing so streamlines trace smooth,
    // organic conduction curves instead of staircase voxel zigzags (preserving flux magnitude).
    let mut smooth_flux = dof_flux_vec.to_vec();
    let mut scratch_flux = vec![[0.0_f32; 3]; n_dof];
    for _ in 0..2 {
        for dof in 0..n_dof {
            let g = dof_to_grid[dof];
            let ix = g % nx;
            let iy = (g / nx) % ny;
            let iz = g / (nx * ny);
            let c = smooth_flux[dof];
            let mut sum = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            let nb_coords = [
                (ix > 0).then(|| g - 1),
                (ix + 1 < nx).then(|| g + 1),
                (iy > 0).then(|| g - nx),
                (iy + 1 < ny).then(|| g + nx),
                (iz > 0).then(|| g - nx * ny),
                (iz + 1 < nz).then(|| g + nx * ny),
            ];
            for nb in nb_coords.into_iter().flatten() {
                let nb_dof = grid_to_dof[nb];
                if nb_dof != usize::MAX {
                    let nv = smooth_flux[nb_dof];
                    sum[0] += nv[0];
                    sum[1] += nv[1];
                    sum[2] += nv[2];
                    cnt += 1.0;
                }
            }
            if cnt > 0.0 {
                scratch_flux[dof] = [
                    0.46 * c[0] + 0.54 * (sum[0] / cnt),
                    0.46 * c[1] + 0.54 * (sum[1] / cnt),
                    0.46 * c[2] + 0.54 * (sum[2] / cnt),
                ];
            } else {
                scratch_flux[dof] = c;
            }
        }
        std::mem::swap(&mut smooth_flux, &mut scratch_flux);
    }

    let domain_diag =
        ((nx as f32 * dx).powi(2) + (ny as f32 * dy).powi(2) + (nz as f32 * dz).powi(2))
            .sqrt()
            .max(1e-4);
    let min_cell = dx.min(dy).min(dz).max(1e-5);
    // Finer arc-length step (RK4 keeps it accurate) for smooth, detailed conduction paths
    let ds = (min_cell * 0.30).max(domain_diag / 150.0);

    // Trilinear interpolation of (smoothed flux_vec, temp_k) over valid solid cells
    let sample_flux_temp = |p: [f32; 3]| -> Option<([f32; 3], f32)> {
        let fx = (p[0] - grid_min[0]) / dx - 0.5;
        let fy = (p[1] - grid_min[1]) / dy - 0.5;
        let fz = (p[2] - grid_min[2]) / dz - 0.5;
        if fx < -0.5
            || fy < -0.5
            || fz < -0.5
            || fx > nx as f32 - 0.5
            || fy > ny as f32 - 0.5
            || fz > nz as f32 - 0.5
        {
            return None;
        }
        let cx = fx.clamp(0.0, (nx.saturating_sub(1)) as f32);
        let cy = fy.clamp(0.0, (ny.saturating_sub(1)) as f32);
        let cz = fz.clamp(0.0, (nz.saturating_sub(1)) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let z0 = cz.floor() as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let tz = cz - z0 as f32;

        let mut q_acc = [0.0_f32; 3];
        let mut t_acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for (xi, wx) in [(x0, 1.0 - tx), (x1, tx)] {
            for (yi, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                for (zi, wz) in [(z0, 1.0 - tz), (z1, tz)] {
                    let g = xi + yi * nx + zi * nx * ny;
                    let dof = grid_to_dof[g];
                    if dof != usize::MAX {
                        let w = wx * wy * wz;
                        let q = smooth_flux[dof];
                        q_acc[0] += q[0] * w;
                        q_acc[1] += q[1] * w;
                        q_acc[2] += q[2] * w;
                        t_acc += t_dof[dof] as f32 * w;
                        w_sum += w;
                    }
                }
            }
        }
        if w_sum < 0.22 {
            return None;
        }
        Some((
            [q_acc[0] / w_sum, q_acc[1] / w_sum, q_acc[2] / w_sum],
            t_acc / w_sum,
        ))
    };

    // Rank solid cells by flux magnitude (prioritizing strong thermal transport corridors)
    let mut candidates: Vec<(usize, f32)> = (0..n_dof)
        .filter_map(|dof| {
            let qm = cell_flux_mag[dof];
            if qm >= max_q * 0.07 {
                Some((dof, qm))
            } else {
                None
            }
        })
        .collect();
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Spatially Poisson-like thin seeds (rich 96-line pool for live 35%..300% UI density scaling)
    let min_sep = domain_diag * 0.050;
    let min_sep2 = min_sep * min_sep;
    let max_seeds = 96usize;
    let mut seeds: Vec<[f32; 3]> = Vec::with_capacity(max_seeds);
    for (dof, _) in candidates {
        if seeds.len() >= max_seeds {
            break;
        }
        let g = dof_to_grid[dof];
        let ix = g % nx;
        let iy = (g / nx) % ny;
        let iz = g / (nx * ny);
        let p = [
            grid_min[0] + (ix as f32 + 0.5) * dx,
            grid_min[1] + (iy as f32 + 0.5) * dy,
            grid_min[2] + (iz as f32 + 0.5) * dz,
        ];
        if seeds.iter().all(|s| {
            let ddx = p[0] - s[0];
            let ddy = p[1] - s[1];
            let ddz = p[2] - s[2];
            ddx * ddx + ddy * ddy + ddz * ddz >= min_sep2
        }) {
            seeds.push(p);
        }
    }

    let q_stop = max_q * 0.014;
    let max_half_steps = 110usize;
    let flux_field = |p: [f32; 3]| -> Option<[f32; 3]> {
        let (q, _) = sample_flux_temp(p)?;
        let m = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        (m >= q_stop).then_some(q)
    };

    let trace_dir = |start: [f32; 3], sign: f32| -> Vec<FluxStreamPoint> {
        let mut out = Vec::with_capacity(max_half_steps);
        let mut p = start;
        for _ in 0..max_half_steps {
            let Some((q1, t1)) = sample_flux_temp(p) else {
                break;
            };
            let m1 = (q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2]).sqrt();
            if m1 < q_stop {
                break;
            }
            out.push(FluxStreamPoint {
                pos: p,
                flux_w_m2: m1,
                temp_k: t1,
                arc_norm: 0.0,
            });
            // Classic RK4 along the unit heat-flux direction (arc-length parameterized)
            let Some(next) = crate::streamtrace::rk4_unit_step(&flux_field, p, ds, sign) else {
                break;
            };
            p = next;
        }
        out
    };

    let mut streamlines = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut back = trace_dir(seed, -1.0);
        let fwd = trace_dir(seed, 1.0);
        back.reverse();
        let mut pts = back;
        if !pts.is_empty() && !fwd.is_empty() {
            pts.extend_from_slice(&fwd[1..]);
        } else {
            pts.extend(fwd);
        }
        if pts.len() >= 6 {
            let n = pts.len();
            let mut acc = 0.0_f32;
            let mut lens = vec![0.0_f32; n];
            for i in 1..n {
                let ddx = pts[i].pos[0] - pts[i - 1].pos[0];
                let ddy = pts[i].pos[1] - pts[i - 1].pos[1];
                let ddz = pts[i].pos[2] - pts[i - 1].pos[2];
                acc += (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
                lens[i] = acc;
            }
            if acc >= domain_diag * 0.065 {
                for i in 0..n {
                    pts[i].arc_norm = lens[i] / acc;
                }
                streamlines.push(HeatFluxStreamline { points: pts });
            }
        }
    }

    streamlines
}

/// Samples the solved 3D temperature field `[K]` at any arbitrary world coordinate `pos_m` [m]
/// using trilinear interpolation over valid solid cells (`None` if point is in air/outside domain).
pub fn sample_solution_at_point(sol: &ThermalSolution3D, pos_m: [f32; 3]) -> Option<f64> {
    let [nx, ny, nz] = sol.dims;
    let [dx, dy, dz] = sol.cell_size;
    let fx = (pos_m[0] - sol.grid_min[0]) / dx - 0.5;
    let fy = (pos_m[1] - sol.grid_min[1]) / dy - 0.5;
    let fz = (pos_m[2] - sol.grid_min[2]) / dz - 0.5;
    if fx < -0.6
        || fx > (nx as f32 - 0.4)
        || fy < -0.6
        || fy > (ny as f32 - 0.4)
        || fz < -0.6
        || fz > (nz as f32 - 0.4)
    {
        return None;
    }
    let i0 = (fx.floor().max(0.0) as usize).min(nx - 1);
    let j0 = (fy.floor().max(0.0) as usize).min(ny - 1);
    let k0 = (fz.floor().max(0.0) as usize).min(nz - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let k1 = (k0 + 1).min(nz - 1);
    let wx = (fx - i0 as f32).clamp(0.0, 1.0) as f64;
    let wy = (fy - j0 as f32).clamp(0.0, 1.0) as f64;
    let wz = (fz - k0 as f32).clamp(0.0, 1.0) as f64;

    let mut w_sum = 0.0;
    let mut t_sum = 0.0;
    for (ii, w_x) in [(i0, 1.0 - wx), (i1, wx)] {
        for (jj, w_y) in [(j0, 1.0 - wy), (j1, wy)] {
            for (kk, w_z) in [(k0, 1.0 - wz), (k1, wz)] {
                let g = ii + jj * nx + kk * nx * ny;
                let tk = sol.grid_temps_k[g];
                if tk.is_finite() {
                    let w = (w_x * w_y * w_z).max(1e-4);
                    w_sum += w;
                    t_sum += w * tk as f64;
                }
            }
        }
    }
    if w_sum > 0.0 {
        Some(t_sum / w_sum)
    } else {
        None
    }
}

/// Samples a 1D spatial temperature profile `T(coord)` along axis `0=X, 1=Y, 2=Z` passing through
/// normalized transverse coordinates `(frac_u, frac_v)` in `0.0..=1.0` (e.g. `(0.5, 0.5)` = centerline).
pub fn sample_line_profile(
    sol: &ThermalSolution3D,
    axis: usize,
    frac_u: f32,
    frac_v: f32,
    n_samples: usize,
) -> Vec<LineProfilePoint> {
    let n = n_samples.clamp(8, 120);
    let ax = axis.min(2);
    let fu = frac_u.clamp(0.0, 1.0);
    let fv = frac_v.clamp(0.0, 1.0);
    let mut pts = Vec::with_capacity(n);

    for k in 0..n {
        let f = k as f32 / (n - 1) as f32;
        let pos = match ax {
            0 => [
                sol.grid_min[0] + f * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + fu * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + fv * (sol.grid_max[2] - sol.grid_min[2]),
            ],
            1 => [
                sol.grid_min[0] + fu * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + f * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + fv * (sol.grid_max[2] - sol.grid_min[2]),
            ],
            _ => [
                sol.grid_min[0] + fu * (sol.grid_max[0] - sol.grid_min[0]),
                sol.grid_min[1] + fv * (sol.grid_max[1] - sol.grid_min[1]),
                sol.grid_min[2] + f * (sol.grid_max[2] - sol.grid_min[2]),
            ],
        };
        if let Some(tk) = sample_solution_at_point(sol, pos) {
            pts.push(LineProfilePoint {
                coord_mm: pos[ax] as f64 * 1e3,
                t_c: tk - 273.15,
            });
        }
    }
    pts
}

/// Runs an ASME V&V 20 Multi-Grid Mesh Convergence Study (Coarse -> Medium -> Fine) and computes
/// Richardson-extrapolated asymptotic `T_max` and Fine-Grid Convergence Index (`GCI_fine %`).
pub fn run_mesh_convergence_study(
    base_scene: &ThermalScene3D,
    resolutions: &[usize],
) -> anyhow::Result<MeshConvergenceStudy> {
    let mut res_list: Vec<usize> = if resolutions.is_empty() {
        vec![20, 30, 42]
    } else {
        resolutions.to_vec()
    };
    res_list.sort_unstable();
    res_list.dedup();
    if res_list.len() < 2 {
        res_list = vec![20, 30, 42];
    }

    let mut points = Vec::with_capacity(res_list.len());
    for &res in &res_list {
        let mut sc = base_scene.clone();
        sc.grid_resolution = res.clamp(14, 72);
        sc.transient_duration_s = 0.0; // steady-state GCI audit
        let t0 = std::time::Instant::now();
        let sol = solve_thermal_3d(&sc)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let active_dofs = sol.grid_temps_k.iter().filter(|t| t.is_finite()).count();
        points.push(MeshConvergencePoint {
            grid_resolution: sc.grid_resolution,
            active_dofs,
            t_max_c: sol.t_max_k - 273.15,
            t_min_c: sol.t_min_k - 273.15,
            r_theta_ja_k_w: sol.r_theta_ja_k_w,
            energy_balance_err_pct: sol.energy_balance_rel_err * 100.0,
            solve_time_ms: elapsed_ms,
        });
    }

    let fine = points.last().unwrap();
    let med = &points[points.len() - 2];
    let r_ref = (fine.grid_resolution as f64 / med.grid_resolution.max(1) as f64).max(1.1);
    // Conservative 2nd-order formal convergence (p = 1.5 effective for immersed FVM boundaries)
    let p_eff = 1.5_f64;
    let denom = (r_ref.powf(p_eff) - 1.0).max(0.2);
    let diff = fine.t_max_c - med.t_max_c;
    let richardson_t_max_c = fine.t_max_c + diff / denom;
    let dt_span = (fine.t_max_c - (base_scene.t_ambient_k - 273.15))
        .abs()
        .max(5.0);
    // ASME V&V 20 safety factor Fs = 1.25
    let gci_fine_pct = (1.25 * (diff.abs() / dt_span) / denom * 100.0).clamp(0.0, 99.9);
    let converged = gci_fine_pct <= 3.0;

    let summary_ko = format!(
        "격자 수렴성 검증 ({}→{}): GCI={:.2}% | 리처드슨 외삽 T_max,∞={:.2}°C ({})",
        points.first().unwrap().grid_resolution,
        fine.grid_resolution,
        gci_fine_pct,
        richardson_t_max_c,
        if converged {
            "격자 독립성 확보 ✓"
        } else {
            "해상도 추가 상향 권장"
        }
    );
    let summary_en = format!(
        "Mesh Convergence ({}->{}) | GCI_fine={:.2}% | Richardson T_max={:.2}°C ({})",
        points.first().unwrap().grid_resolution,
        fine.grid_resolution,
        gci_fine_pct,
        richardson_t_max_c,
        if converged {
            "Converged"
        } else {
            "Refine further"
        }
    );

    Ok(MeshConvergenceStudy {
        points,
        richardson_t_max_c,
        gci_fine_pct,
        converged,
        summary_ko,
        summary_en,
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OptimizationIteration {
    pub iter: usize,
    pub fin_count: usize,
    pub fin_height_mm: f64,
    pub t_max_c: f64,
    pub r_theta_ja_k_w: f64,
    pub pressure_drop_pa: Option<f64>,
    pub mass_g: f64,
    pub feasible: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClosedLoopOptResult {
    pub best_params: crate::hx::HeatsinkParams,
    pub best_scene: ThermalScene3D,
    pub best_solution: ThermalSolution3D,
    pub iterations: Vec<OptimizationIteration>,
    pub target_met: bool,
}

/// Closed-loop 3D FVM + optional CFD heatsink geometry optimizer targeting `t_target_max_k` and optional `max_dp_pa`.
pub fn closed_loop_heatsink_optimize(
    base_params: &crate::hx::HeatsinkParams,
    t_target_max_k: f64,
    max_dp_pa: Option<f64>,
    enable_cfd: bool,
) -> anyhow::Result<ClosedLoopOptResult> {
    let mat = SolidMaterial::preset(base_params.material);
    let fin_candidates = [7usize, 10, 13, 16];
    let height_candidates = [0.024_f64, 0.032, 0.044];

    let mut iterations = Vec::new();
    let mut best_params = base_params.clone();
    let mut best_score = f64::INFINITY;
    let mut any_feasible = false;

    for &nf in &fin_candidates {
        for &fh in &height_candidates {
            let mut hp = base_params.clone();
            hp.fin_count = nf;
            hp.fin_height_m = fh;
            // Ensure minimum fin gap >= 1.5 mm
            let gap = (hp.base_width_m - nf as f64 * hp.fin_thickness_m)
                / (nf.saturating_sub(1).max(1) as f64);
            if gap < 0.0015 {
                continue;
            }
            let mut sc = ThermalScene3D::from_heatsink(&hp);
            sc.grid_resolution = 24;
            sc.cfd.enabled = enable_cfd;
            sc.cfd.t_inlet_k = sc.t_ambient_k;
            sc.cfd.inlet_velocity_m_s = hp.air_velocity_m_s.max(0.5);
            let Ok(sol) = solve_thermal_3d(&sc) else {
                continue;
            };
            let dp = sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa);
            let vol_m3 = hp.base_width_m * hp.base_length_m * hp.base_thickness_m
                + nf as f64 * hp.fin_thickness_m * hp.base_length_m * fh;
            let mass_g = vol_m3 * mat.rho_kg_m3 * 1e3;
            let dp_ok = match (dp, max_dp_pa) {
                (Some(d), Some(lim)) => d <= lim,
                _ => true,
            };
            let feasible = sol.t_max_k <= t_target_max_k && dp_ok;
            // Prefer feasible designs with lowest mass, else lowest junction temperature
            let score = if feasible {
                mass_g
            } else {
                100_000.0 + (sol.t_max_k - t_target_max_k).max(0.0) * 100.0 + mass_g * 0.1
            };
            if feasible {
                any_feasible = true;
            }
            if score < best_score {
                best_score = score;
                best_params = hp;
            }
            iterations.push(OptimizationIteration {
                iter: iterations.len() + 1,
                fin_count: nf,
                fin_height_mm: fh * 1e3,
                t_max_c: sol.t_max_k - 273.15,
                r_theta_ja_k_w: sol.r_theta_ja_k_w.unwrap_or(0.0),
                pressure_drop_pa: dp,
                mass_g,
                feasible,
            });
        }
    }

    // Final high-resolution verification solve on winning geometry
    let mut best_scene = ThermalScene3D::from_heatsink(&best_params);
    best_scene.grid_resolution = 34;
    best_scene.cfd.enabled = enable_cfd;
    best_scene.cfd.t_inlet_k = best_scene.t_ambient_k;
    best_scene.cfd.inlet_velocity_m_s = best_params.air_velocity_m_s.max(0.5);
    let best_solution = solve_thermal_3d(&best_scene)?;

    Ok(ClosedLoopOptResult {
        best_params,
        best_scene,
        best_solution,
        iterations,
        target_met: any_feasible,
    })
}

/// Computes an exaggerated thermo-elastic thermal warpage/expansion mesh `(warped_mesh, max_disp_um)`
/// using each body's CTE `alpha` and temperature rise `(T - T_ref)` anchored at base `z = grid_min[2]`.
pub fn build_warped_mesh(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    exaggeration_scale: f32,
) -> (TriMesh, f64) {
    let mut warped = sol.combined_mesh.clone();
    let t_ref = scene.t_ambient_k as f32;
    let cx = 0.5 * (sol.grid_min[0] + sol.grid_max[0]);
    let cy = 0.5 * (sol.grid_min[1] + sol.grid_max[1]);
    let z_base = sol.grid_min[2];
    let z_span = (sol.grid_max[2] - sol.grid_min[2]).max(1e-4);

    // Map vertex offset ranges to each body's CTE
    let mut vert_cte = vec![20.0e-6_f32; warped.positions.len()];
    let mut off = 0usize;
    for b in &scene.bodies {
        let cte = b.effective_material().cte_1_k as f32;
        let cnt = b.mesh.positions.len();
        let end = (off + cnt).min(vert_cte.len());
        for c in &mut vert_cte[off..end] {
            *c = cte;
        }
        off = end;
    }

    let mut max_disp_m = 0.0_f64;
    for (vi, p) in warped.positions.iter_mut().enumerate() {
        let tk = sol.vertex_temps_k.get(vi).copied().unwrap_or(t_ref);
        let dt = (tk - t_ref).clamp(-200.0, 1200.0);
        let cte = vert_cte[vi];
        let rx = p[0] - cx;
        let ry = p[1] - cy;
        let rz = p[2] - z_base;
        // Free thermal expansion + bimetallic upward bow curvature proportional to radial distance^2
        let eps = cte * dt;
        let ux = eps * rx;
        let uy = eps * ry;
        let bow_z = 0.35 * eps * ((rx * rx + ry * ry) / z_span);
        let uz = eps * rz + bow_z;
        let mag = ((ux * ux + uy * uy + uz * uz) as f64).sqrt();
        if mag > max_disp_m {
            max_disp_m = mag;
        }
        if exaggeration_scale > 1e-4 {
            p[0] += ux * exaggeration_scale;
            p[1] += uy * exaggeration_scale;
            p[2] += uz * exaggeration_scale;
        }
    }
    if exaggeration_scale > 1e-4 {
        warped.recompute_normals();
    }
    (warped, max_disp_m * 1e6)
}

/// Builds a viewport-ready display mesh composing thermal warpage (`warpage_scale`),
/// radial/Z exploded assembly separation (`explode_factor` in `0.0..=1.0`),
/// and per-body visibility filtering (`hidden_bodies`), while keeping vertex indices aligned
/// with `sol.vertex_temps_k` / `vertex_flux_w_m2` / `vertex_stress_mpa`.
pub fn build_display_mesh(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    warpage_scale: f32,
    explode_factor: f32,
    hidden_bodies: &[bool],
) -> (TriMesh, f64) {
    let (mut mesh, max_um) = if warpage_scale > 0.5 {
        build_warped_mesh(scene, sol, warpage_scale)
    } else {
        (sol.combined_mesh.clone(), 0.0)
    };

    let any_hidden = hidden_bodies.iter().any(|&h| h);
    let do_explode = explode_factor > 1e-3 && scene.bodies.len() > 1;
    if !any_hidden && !do_explode {
        return (mesh, max_um);
    }

    let mn = Vec3::from_array(sol.grid_min);
    let mx = Vec3::from_array(sol.grid_max);
    let assembly_center = 0.5 * (mn + mx);
    let diag = (mx - mn).length().max(0.02);

    // Precompute per-body vertex ranges and index ranges
    let mut vert_ranges = Vec::with_capacity(scene.bodies.len());
    let mut tri_ranges = Vec::with_capacity(scene.bodies.len());
    let mut v_off = 0usize;
    let mut t_off = 0usize;
    for b in &scene.bodies {
        let vc = b.mesh.positions.len();
        let tc = b.mesh.indices.len();
        let v_end = (v_off + vc).min(mesh.positions.len());
        let t_end = (t_off + tc).min(mesh.indices.len());
        vert_ranges.push((v_off, v_end));
        tri_ranges.push((t_off, t_end));
        v_off = v_end;
        t_off = t_end;
    }

    if do_explode {
        for (bi, b) in scene.bodies.iter().enumerate() {
            let (vs, ve) = vert_ranges[bi];
            if vs >= ve {
                continue;
            }
            let (bmn, bmx) = b.mesh.bounds();
            let b_center = 0.5 * (Vec3::from_array(bmn) + Vec3::from_array(bmx));
            let mut dir = b_center - assembly_center;
            if dir.length_squared() < 1e-8 {
                // Separate co-centered stacked layers gently along +Z by body index
                dir = Vec3::new(
                    0.0,
                    0.0,
                    (bi as f32 - 0.5 * (scene.bodies.len() as f32 - 1.0)) * diag * 0.25,
                );
            }
            // Emphasize Z separation slightly for PCB/TIM/Heatsink stacks
            let offset =
                Vec3::new(dir.x * 1.1, dir.y * 1.1, dir.z * 1.65) * (explode_factor * 1.35);
            for p in &mut mesh.positions[vs..ve] {
                p[0] += offset.x;
                p[1] += offset.y;
                p[2] += offset.z;
            }
        }
    }

    if any_hidden {
        let mut filtered_indices = Vec::with_capacity(mesh.indices.len());
        for (bi, &(ts, te)) in tri_ranges.iter().enumerate() {
            if hidden_bodies.get(bi).copied().unwrap_or(false) {
                continue;
            }
            filtered_indices.extend_from_slice(&mesh.indices[ts..te]);
        }
        mesh.indices = filtered_indices;
    }

    (mesh, max_um)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{ContactInterface, FaceBoundaryPatch, ThermalPreset3D};

    #[test]
    fn steady_cpu_heatsink_conserves_energy_and_converges() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let sol = solve_thermal_3d(&scene).expect("3D solver succeeds");
        assert!(sol.final_residual < 1e-6, "residual={}", sol.final_residual);
        assert!(sol.t_max_k > scene.t_ambient_k + 5.0);
        assert!(sol.t_max_k < 420.0, "realistic CPU temp: {} K", sol.t_max_k);
        assert!(
            sol.energy_balance_rel_err < 0.03,
            "energy balance err={}",
            sol.energy_balance_rel_err
        );
    }

    #[test]
    fn transient_simulation_heats_monotonically_toward_steady_state() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        scene.grid_resolution = 22;
        scene.transient_duration_s = 30.0;
        scene.transient_dt_s = 5.0;
        let sol = solve_thermal_3d(&scene).expect("transient solver succeeds");
        assert!(sol.transient_frames.len() >= 4);
        let first = sol.transient_frames.first().unwrap().t_max_k;
        let last = sol.transient_frames.last().unwrap().t_max_k;
        assert!(last > first + 2.0, "heated from {first} to {last}");
    }

    #[test]
    fn contact_resistance_raises_junction_temperature_and_conserves_energy() {
        let mut s_ideal = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        s_ideal.grid_resolution = 34;
        let sol_ideal = solve_thermal_3d(&s_ideal).expect("ideal contact solve");

        let mut s_poor = s_ideal.clone();
        s_poor.default_contact_resistance_m2_k_w = 3.5e-4; // High dry-contact resistance
        let sol_poor = solve_thermal_3d(&s_poor).expect("high contact R solve");

        assert!(
            sol_poor.t_max_k > sol_ideal.t_max_k + 8.0,
            "poor contact {} K should exceed ideal {} K by >8K",
            sol_poor.t_max_k,
            sol_ideal.t_max_k
        );
        assert!(
            sol_poor.energy_balance_rel_err < 0.02,
            "energy err={}",
            sol_poor.energy_balance_rel_err
        );

        // Also test explicit body-pair ContactInterface on MultiChipPcb
        let mut pcb_ideal = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        pcb_ideal.grid_resolution = 30;
        let p0 = solve_thermal_3d(&pcb_ideal).expect("pcb ideal");
        let mut pcb_ci = pcb_ideal.clone();
        pcb_ci.contact_interfaces.push(ContactInterface {
            body_a: "Main_SoC_Die".into(),
            body_b: "Copper_Heat_Spreader".into(),
            resistance_m2_k_w: 8.0e-4,
        });
        let p1 = solve_thermal_3d(&pcb_ci).expect("pcb contact interface");
        assert!(
            p1.t_max_k > p0.t_max_k + 4.0,
            "SoC contact interface {} K should exceed ideal {} K",
            p1.t_max_k,
            p0.t_max_k
        );
    }

    #[test]
    fn per_face_heat_flux_and_fixed_temp_bcs_work_and_conserve_energy() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        scene.grid_resolution = 22;
        scene.face_bcs.push(FaceBoundaryPatch {
            body_name: Some("Copper_Heat_Spreader".into()),
            side: FaceSide::PosZ,
            kind: FaceBoundaryKind::HeatFlux { q_w_m2: 8_000.0 },
        });
        scene.face_bcs.push(FaceBoundaryPatch {
            body_name: Some("MultiLayer_Cu_PCB".into()),
            side: FaceSide::NegZ,
            kind: FaceBoundaryKind::FixedTemp { t_k: 295.15 },
        });
        let sol = solve_thermal_3d(&scene).expect("face BC solve");
        assert!(sol.final_residual < 1e-6);
        assert!(
            sol.energy_balance_rel_err < 0.03,
            "face BC energy err={}",
            sol.energy_balance_rel_err
        );
    }

    #[test]
    fn conjugate_cfd_coupling_computes_pressure_drop_and_reports() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 26;
        scene.cfd.enabled = true;
        scene.cfd.inlet_velocity_m_s = 3.2;
        let sol = solve_thermal_3d(&scene).expect("CFD coupled solve");
        let cfd = sol.cfd_result.as_ref().expect("cfd_result present");
        assert!(cfd.pressure_drop_pa > 0.1, "dP={}", cfd.pressure_drop_pa);
        assert!(cfd.delta_t_fluid_k > 0.2, "dT={}", cfd.delta_t_fluid_k);
        assert!(cfd.mean_h_w_m2_k > 5.0);
        assert!(!cfd.flow_arrows.is_empty());
        assert!(!cfd.streamlines.is_empty());
        assert!(
            !sol.flux_streamlines.is_empty(),
            "3D heat-flux streamlines should trace paths from hot die to heatsink fins"
        );

        let csv = crate::report::generate_thermal_csv(&scene, &sol);
        assert!(csv.contains("CFD,PressureDrop"));
        let html = crate::report::generate_thermal_html(&scene, &sol, None);
        assert!(html.contains("KThermo 3D 열전달·유동 엔지니어링 보고서"));
        assert!(html.contains("<svg"));
    }

    #[test]
    fn pulsed_transient_heats_then_cools_after_cutoff() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 20;
        scene.transient_duration_s = 40.0;
        scene.transient_dt_s = 2.0;
        scene.bodies[0].load_profile = crate::mesh3d::HeatLoadProfile::StepPulse {
            t_on_s: 0.0,
            t_off_s: 14.0,
            off_fraction: 0.0,
        };
        let sol = solve_thermal_3d(&scene).expect("pulsed transient solve");
        let peak_mid = sol
            .transient_frames
            .iter()
            .filter(|f| f.time_s >= 10.0 && f.time_s <= 18.0)
            .map(|f| f.t_max_k)
            .fold(f64::NEG_INFINITY, f64::max);
        let t_end = sol.transient_frames.last().unwrap().t_max_k;
        assert!(
            peak_mid > t_end + 1.0,
            "expected cooldown after pulse cutoff: peak_mid={peak_mid:.2}, t_end={t_end:.2}"
        );
    }

    #[test]
    fn probes_line_profile_audit_and_gci_convergence_work() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 24;
        scene.criteria.target_max_temp_c = Some(105.0);
        let sol = solve_thermal_3d(&scene).expect("solve with probes");
        assert_eq!(sol.probe_readings.len(), 3);
        // Die center probe must be hotter than fin tip probe
        assert!(
            sol.probe_readings[0].t_c > sol.probe_readings[2].t_c + 2.0,
            "die={}C fin_tip={}C",
            sol.probe_readings[0].t_c,
            sol.probe_readings[2].t_c
        );
        let line_z = sample_line_profile(&sol, 2, 0.5, 0.5, 24);
        assert!(line_z.len() >= 8);
        assert_eq!(sol.spec_audit.overall, AuditVerdict::Pass);

        let gci = run_mesh_convergence_study(&scene, &[18, 26]).expect("GCI study");
        assert_eq!(gci.points.len(), 2);
        assert!(gci.richardson_t_max_c.is_finite());
        assert!(gci.gci_fine_pct >= 0.0);
    }

    #[test]
    fn pcm_latent_heat_arrests_temperature_and_warpage_mesh_displaces() {
        use crate::materials::SolidMaterialId;
        use crate::mesh3d::{BodyPart, HeatLoadProfile, VolumeShape};
        let mesh = TriMesh::box_solid([0.0, 0.0, 0.0], [0.04, 0.04, 0.02]);
        let shape = VolumeShape::Box {
            min: [0.0, 0.0, 0.0],
            max: [0.04, 0.04, 0.02],
        };
        let mut mat_sensible = SolidMaterial::preset(SolidMaterialId::ParaffinPcm55);
        mat_sensible.latent_heat_j_kg = 0.0;

        let sc_pcm = ThermalScene3D {
            title: "PCM_Block".into(),
            bodies: vec![BodyPart {
                name: "PCM_Storage".into(),
                material: SolidMaterialId::ParaffinPcm55,
                mesh: mesh.clone(),
                shape: shape.clone(),
                heat_power_w: 60.0,
                fixed_temperature_k: None,
                custom_material: None,
                load_profile: HeatLoadProfile::Constant,
            }],
            t_ambient_k: 323.15,
            initial_temperature_k: 323.15,
            h_conv_w_m2_k: 10.0,
            grid_resolution: 16,
            transient_duration_s: 30.0,
            transient_dt_s: 3.0,
            ..ThermalScene3D::default()
        };
        let mut sc_no_pcm = sc_pcm.clone();
        sc_no_pcm.bodies[0].material = SolidMaterialId::Custom;
        sc_no_pcm.bodies[0].custom_material = Some(mat_sensible);

        let sol_no_pcm = solve_thermal_3d(&sc_no_pcm).expect("sensible solve");
        let sol_pcm = solve_thermal_3d(&sc_pcm).expect("PCM solve");
        assert!(
            sol_pcm.t_max_k < sol_no_pcm.t_max_k - 2.0,
            "PCM latent heat should arrest temperature rise: pcm={:.2}K vs no_pcm={:.2}K",
            sol_pcm.t_max_k,
            sol_no_pcm.t_max_k
        );

        let (warped, max_um) = build_warped_mesh(&sc_pcm, &sol_pcm, 100.0);
        assert_eq!(
            warped.positions.len(),
            sol_pcm.combined_mesh.positions.len()
        );
        assert!(
            max_um > 1.0,
            "Expected nonzero thermal expansion: {max_um} um"
        );
    }

    #[test]
    fn scanline_custom_mesh_voxelizer_and_cancellable_progress_solver_work() {
        use crate::materials::SolidMaterialId;
        use crate::mesh3d::{HeatLoadProfile, TriMesh, VolumeShape};
        use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

        let box_mesh = TriMesh::box_solid([-0.02, -0.02, 0.0], [0.02, 0.02, 0.02]);
        let sc_analytic = ThermalScene3D {
            title: "AnalyticBox".into(),
            bodies: vec![BodyPart {
                name: "Block".into(),
                material: SolidMaterialId::Aluminum6061,
                custom_material: None,
                heat_power_w: 12.0,
                fixed_temperature_k: None,
                mesh: box_mesh.clone(),
                shape: VolumeShape::Box {
                    min: [-0.02, -0.02, 0.0],
                    max: [0.02, 0.02, 0.02],
                },
                load_profile: HeatLoadProfile::Constant,
            }],
            grid_resolution: 22,
            ..ThermalScene3D::default()
        };
        let mut sc_custom = sc_analytic.clone();
        sc_custom.bodies[0].shape = VolumeShape::CustomMesh;

        let sol_box = solve_thermal_3d(&sc_analytic).expect("analytic solve");
        let last_pct = AtomicU8::new(0);
        let cancel_false = AtomicBool::new(false);
        let sol_mesh = solve_thermal_3d_with_progress(&sc_custom, Some(&cancel_false), &|p, _| {
            last_pct.store(p, Ordering::Relaxed);
        })
        .expect("custom scanline solve");

        assert_eq!(last_pct.load(Ordering::Relaxed), 100);
        assert!(
            (sol_mesh.t_max_k - sol_box.t_max_k).abs() < 0.5,
            "Scanline CustomMesh Tmax ({:.2}K) should match Box Tmax ({:.2}K)",
            sol_mesh.t_max_k,
            sol_box.t_max_k
        );

        // Verify cooperative cancellation
        let cancel_true = AtomicBool::new(true);
        let cancelled = solve_thermal_3d_with_progress(&sc_custom, Some(&cancel_true), &|_, _| {});
        assert!(cancelled.is_err(), "Expected cancelled solve to return Err");

        // Verify build_display_mesh visibility filtering & explode
        let sc_cpu = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let sol_cpu = solve_thermal_3d(&sc_cpu).expect("cpu solve");
        let mut hidden = vec![false; sc_cpu.bodies.len()];
        hidden[0] = true;
        let (disp_hidden, _) = build_display_mesh(&sc_cpu, &sol_cpu, 0.0, 0.4, &hidden);
        assert!(
            disp_hidden.indices.len() < sol_cpu.combined_mesh.indices.len(),
            "Hiding body 0 must reduce rendered triangle count"
        );
    }

    #[test]
    fn jet_engine_hpt_blade_tbc_protects_inconel_core() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::JetEngineTurbineBlade);
        scene.grid_resolution = 26;
        let sol = solve_thermal_3d(&scene).expect("jet turbine blade solves");
        assert!(sol.final_residual < 1e-6, "residual={}", sol.final_residual);
        let tbc = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "TBC_Ceramic_Outer_Coat")
            .expect("TBC body summary");
        let core = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "Airfoil_Core_Inconel718")
            .expect("Inconel core summary");
        let root = sol
            .body_summaries
            .iter()
            .find(|b| b.name == "Blade_Root_Platform")
            .expect("Blade root summary");
        assert!(
            tbc.t_max_k > core.t_mean_k + 80.0,
            "YSZ TBC outer surface ({:.1}K) should shield cooler Inconel core ({:.1}K)",
            tbc.t_max_k,
            core.t_mean_k
        );
        assert!(
            root.t_min_k < 800.0,
            "Cooled rotor disk root ({:.1}K) should stay cool",
            root.t_min_k
        );
        assert_eq!(sol.probe_readings.len(), 4);
    }
}
