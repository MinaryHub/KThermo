//! 3D Thermal Topology Optimization (SIMP — Solid Isotropic Material with Penalization):
//! - Minimizes 3D thermal compliance `J(rho) = T^T K(rho) T` subject to a target solid volume
//!   fraction `V_frac` (e.g. `35%`), discovering organic tree-like conductive pathways connecting
//!   a volumetric heat source to cooled sink faces!
//! - Uses cone sensitivity filtering (mesh-independence) + Optimality Criteria (OC) bisection
//! - Cuts the density field at the requested volume, evaluates that solid shape once more, and returns
//!   its closed voxel surface for the 3D viewport and Kreate CAD export

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::mesh3d::TriMesh;
use crate::solver_accel::{solve_spd_pcg, CsrMatrixRef, LinearPreconditioner};

/// Lowest density of the optimiser; keeps the sensitivities finite.
const RHO_MIN: f64 = 0.02;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopologyOptConfig {
    /// Design domain box dimensions `[Lx, Ly, Lz]` in meters (default `60×60×24 mm`).
    pub domain_size_m: [f32; 3],
    /// Optimization voxel resolution `[nx, ny, nz]` (default `16×16×8`).
    pub dims: [usize; 3],
    /// Target material volume fraction `0.15..=0.70` (default `0.35` = 35% solid).
    pub volume_fraction: f64,
    /// SIMP penalization exponent `p` (default `3.0`).
    pub penalty_p: f64,
    /// High-conductivity solid material `k_solid [W/m·K]` (e.g. Copper `385` or Aluminum `200`).
    pub k_solid_w_m_k: f64,
    /// Void conductivity `k_void [W/m·K]` (`k_solid * 1e-3`).
    pub k_void_w_m_k: f64,
    /// Total heat load `[W]` injected into the bottom-center source zone.
    pub heat_load_w: f64,
    /// Fixed cold sink temperature `[°C]` on the top/side cooling perimeter.
    pub t_sink_c: f64,
    /// Number of SIMP iterations (`8..=30`, default `16`).
    pub iterations: usize,
}

impl Default for TopologyOptConfig {
    fn default() -> Self {
        Self {
            domain_size_m: [0.060, 0.060, 0.024],
            dims: [16, 16, 8],
            volume_fraction: 0.35,
            penalty_p: 3.0,
            k_solid_w_m_k: 200.0,
            k_void_w_m_k: 0.25,
            heat_load_w: 60.0,
            t_sink_c: 25.0,
            iterations: 16,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopologyOptResult {
    pub dims: [usize; 3],
    pub domain_size_m: [f32; 3],
    /// Optimized material density field `rho[e] in [0.02..1.0]`.
    pub densities: Vec<f32>,
    /// 3D temperature field `[°C]` of `densities`.
    pub temps_c: Vec<f32>,
    /// Thermal compliance per iteration (`J = f^T T` [W·K]), ending with the returned `densities`.
    pub compliance_history: Vec<f64>,
    /// Compliance of the uniform start, whose density equals the volume fraction in every cell.
    pub initial_compliance: f64,
    pub final_compliance: f64,
    pub compliance_reduction_pct: f64,
    pub achieved_volume_fraction: f64,
    /// Peak temperature of the density field, whose intermediate densities conduct badly by design.
    pub t_max_c: f64,
    /// Cells with at least this density belong to `extracted_mesh`; chosen to keep the volume.
    #[serde(default)]
    pub solid_threshold: f32,
    /// Peak temperature of the exported shape: solid metal inside, `k_void` outside.
    #[serde(default)]
    pub solid_t_max_c: f64,
    /// Closed surface of the solid cells for the 3D viewer and Kreate CAD.
    pub extracted_mesh: TriMesh,
}

/// Finite-volume conduction model of the design domain with one conductivity per cell.
struct Domain {
    dims: [usize; 3],
    /// Face area over cell distance along each axis [m].
    shape: [f64; 3],
    heat_w: Vec<f64>,
    is_sink: Vec<bool>,
}

impl Domain {
    fn cells(&self) -> usize {
        self.dims.iter().product()
    }

    fn neighbours(&self, g: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let [nx, ny, nz] = self.dims;
        let c = [g % nx, (g / nx) % ny, g / (nx * ny)];
        let stride = [1, nx, nx * ny];
        let n = [nx, ny, nz];
        (0..3).flat_map(move |a| {
            let down = (c[a] > 0).then(|| (g - stride[a], self.shape[a]));
            let up = (c[a] + 1 < n[a]).then(|| (g + stride[a], self.shape[a]));
            down.into_iter().chain(up)
        })
    }

    /// Temperature rise above the sink [K] for cell conductivities `k`; `t` is the initial guess.
    fn solve(&self, k: &[f64], t: &mut [f64]) -> Result<(), String> {
        let n = self.cells();
        let mut row_ptr = vec![0];
        let mut col_idx = Vec::with_capacity(n * 7);
        let mut values = Vec::with_capacity(n * 7);
        let mut diag = Vec::with_capacity(n);
        for g in 0..n {
            // The sink touches the outer face, half a cell away from the centre.
            let mut d = if self.is_sink[g] {
                2.0 * k[g] * self.shape[2]
            } else {
                0.0
            };
            let mut row: Vec<(usize, f64)> = self
                .neighbours(g)
                .map(|(q, s)| (q, -2.0 * k[g] * k[q] / (k[g] + k[q]) * s))
                .collect();
            d -= row.iter().map(|e| e.1).sum::<f64>();
            row.push((g, d));
            row.sort_by_key(|e| e.0);
            diag.push(d);
            for (c, v) in row {
                col_idx.push(c);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        let a = CsrMatrixRef {
            n,
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
            diag: &diag,
        };
        let (_, residual) = solve_spd_pcg(
            &a,
            &self.heat_w,
            t,
            1e-9,
            600,
            LinearPreconditioner::AmgSsor,
        );
        if residual.is_finite() && residual < 1e-6 {
            Ok(())
        } else {
            Err(format!(
                "위상최적화 온도장이 수렴하지 않았습니다 (잔차 {residual:.1e}) / Topology temperature field did not converge"
            ))
        }
    }

    fn compliance(&self, t: &[f64]) -> f64 {
        self.heat_w.iter().zip(t).map(|(q, t)| q * t).sum()
    }

    /// `dJ/dk_e`: every face contributes `-(dT)^2` times the derivative of its conductance.
    fn sensitivity(&self, k: &[f64], t: &[f64]) -> Vec<f64> {
        (0..self.cells())
            .map(|g| {
                let faces: f64 = self
                    .neighbours(g)
                    .map(|(q, s)| {
                        let w = k[q] / (k[g] + k[q]);
                        2.0 * w * w * s * (t[g] - t[q]).powi(2)
                    })
                    .sum();
                let sink = if self.is_sink[g] {
                    2.0 * self.shape[2] * t[g] * t[g]
                } else {
                    0.0
                };
                -(faces + sink)
            })
            .collect()
    }
}

fn conductivity(rho: &[f64], k_solid: f64, k_void: f64, p: f64) -> Vec<f64> {
    rho.iter()
        .map(|r| k_void + (k_solid - k_void) * r.powf(p))
        .collect()
}

/// Density update that meets the volume fraction to rounding (optimality criteria).
fn optimality_update(rho: &[f64], dj: &[f64], volume_fraction: f64) -> Vec<f64> {
    const MOVE: f64 = 0.20;
    let updated = |lambda: f64| -> Vec<f64> {
        rho.iter()
            .zip(dj)
            .map(|(&r, &d)| {
                let target = r * (-d / lambda).max(0.0).sqrt();
                target.clamp((r - MOVE).max(RHO_MIN), (r + MOVE).min(1.0))
            })
            .collect()
    };
    // The multiplier scales with the heat load squared, so search its logarithm.
    let peak = dj.iter().fold(0.0_f64, |m, d| m.max(-d));
    if peak <= 0.0 {
        return rho.to_vec();
    }
    let (mut lo, mut hi) = ((peak * 1e-16).ln(), (peak * 1e4).ln());
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mean = updated(mid.exp()).iter().sum::<f64>() / rho.len() as f64;
        if mean > volume_fraction {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    updated((0.5 * (lo + hi)).exp())
}

/// Runs 3D SIMP Thermal Topology Optimization and extracts the resulting organic conductive 3D mesh.
pub fn run_thermal_topology_opt(cfg: &TopologyOptConfig) -> Result<TopologyOptResult, String> {
    let numbers = [
        cfg.volume_fraction,
        cfg.penalty_p,
        cfg.k_solid_w_m_k,
        cfg.k_void_w_m_k,
        cfg.heat_load_w,
        cfg.t_sink_c,
    ];
    if numbers.iter().any(|v| !v.is_finite())
        || cfg.heat_load_w <= 0.0
        || cfg.k_solid_w_m_k <= 0.0
        || cfg
            .domain_size_m
            .iter()
            .any(|&d| !d.is_finite() || d < 1e-5)
    {
        return Err(
            "위상최적화 입력이 올바르지 않습니다 (발열량·열전도율·영역 크기는 0보다 커야 합니다) / Heat load, conductivity and domain size must be positive"
                .into(),
        );
    }
    let nx = cfg.dims[0].clamp(6, 28);
    let ny = cfg.dims[1].clamp(6, 28);
    let nz = cfg.dims[2].clamp(4, 16);
    let n = nx * ny * nz;
    let [dx, dy, dz] = [
        cfg.domain_size_m[0] as f64 / nx as f64,
        cfg.domain_size_m[1] as f64 / ny as f64,
        cfg.domain_size_m[2] as f64 / nz as f64,
    ];

    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;
    let v_frac = cfg.volume_fraction.clamp(0.15, 0.75);
    let p_exp = cfg.penalty_p.clamp(1.5, 4.5);
    let k_s = cfg.k_solid_w_m_k;
    let k_v = cfg.k_void_w_m_k.clamp(k_s * 1e-5, k_s * 0.05);

    // Heat source: bottom-centre patch of about 44 % x 44 %; cold sink: rim of the top face
    let mut domain = Domain {
        dims: [nx, ny, nz],
        shape: [dy * dz / dx, dx * dz / dy, dx * dy / dz],
        heat_w: vec![0.0; n],
        is_sink: vec![false; n],
    };
    let mut src_cells = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let fx = (ix as f64 + 0.5) / nx as f64;
            let fy = (iy as f64 + 0.5) / ny as f64;
            if (fx - 0.5).abs() <= 0.22 && (fy - 0.5).abs() <= 0.22 {
                src_cells.push(idx(ix, iy, 0));
            }
            domain.is_sink[idx(ix, iy, nz - 1)] =
                ix == 0 || ix + 1 == nx || iy == 0 || iy + 1 == ny;
        }
    }
    let q_per_cell = cfg.heat_load_w / src_cells.len() as f64;
    for &g in &src_cells {
        domain.heat_w[g] = q_per_cell;
    }

    let iters = cfg.iterations.clamp(5, 100);
    let mut rho = vec![v_frac; n];
    let mut t_sol = vec![0.0_f64; n]; // Temperature rise above T_sink [K]
    let mut compliance_history = Vec::with_capacity(iters + 1);
    let mut k_elem = conductivity(&rho, k_s, k_v, p_exp);
    domain.solve(&k_elem, &mut t_sol)?;
    compliance_history.push(domain.compliance(&t_sol));
    for _ in 0..iters {
        let dj: Vec<f64> = domain
            .sensitivity(&k_elem, &t_sol)
            .iter()
            .zip(&rho)
            .map(|(d, r)| d * p_exp * (k_s - k_v) * r.powf(p_exp - 1.0))
            .collect();
        let dj = filter_sensitivities(&rho, &dj, [nx, ny, nz]);
        rho = optimality_update(&rho, &dj, v_frac);
        k_elem = conductivity(&rho, k_s, k_v, p_exp);
        domain.solve(&k_elem, &mut t_sol)?;
        compliance_history.push(domain.compliance(&t_sol));
    }

    let initial_compliance = compliance_history[0];
    let final_compliance = compliance_history[iters];
    let reduction_pct = (1.0 - final_compliance / initial_compliance) * 100.0;
    let achieved_vf = rho.iter().sum::<f64>() / n as f64;
    let temps_c: Vec<f32> = t_sol.iter().map(|&dt| (cfg.t_sink_c + dt) as f32).collect();
    let peak = |t: &[f64]| cfg.t_sink_c + t.iter().copied().fold(0.0, f64::max);

    // Solid shape with the requested volume: the densest cells
    let mut ranked = rho.clone();
    ranked.sort_by(|a, b| b.total_cmp(a));
    let keep = ((v_frac * n as f64).round() as usize).clamp(1, n);
    let threshold = ranked[keep - 1];
    let solid: Vec<f64> = rho
        .iter()
        .map(|&r| if r >= threshold { k_s } else { k_v })
        .collect();
    let mut t_solid = t_sol.clone();
    domain.solve(&solid, &mut t_solid)?;

    let densities: Vec<f32> = rho.iter().map(|&r| r as f32).collect();
    let threshold = threshold as f32;
    let extracted_mesh =
        extract_density_mesh(&densities, [nx, ny, nz], cfg.domain_size_m, threshold);

    Ok(TopologyOptResult {
        dims: [nx, ny, nz],
        domain_size_m: cfg.domain_size_m,
        densities,
        temps_c,
        initial_compliance,
        final_compliance,
        compliance_history,
        compliance_reduction_pct: reduction_pct,
        achieved_volume_fraction: achieved_vf,
        t_max_c: peak(&t_sol),
        solid_threshold: threshold,
        solid_t_max_c: peak(&t_solid),
        extracted_mesh,
    })
}

/// Mesh-independence cone filter (radius 1.55 cells) of the density-weighted sensitivities.
fn filter_sensitivities(rho: &[f64], dj: &[f64], dims: [usize; 3]) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let near = |i: usize, n: usize| i.saturating_sub(1)..=(i + 1).min(n - 1);
    let mut out = Vec::with_capacity(rho.len());
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let (mut num, mut den) = (0.0, 0.0);
                for jz in near(iz, nz) {
                    for jy in near(iy, ny) {
                        for jx in near(ix, nx) {
                            let d2 = ix.abs_diff(jx).pow(2)
                                + iy.abs_diff(jy).pow(2)
                                + iz.abs_diff(jz).pow(2);
                            let w = (1.55 - (d2 as f64).sqrt()).max(0.0);
                            let q = jx + jy * nx + jz * nx * ny;
                            num += w * rho[q] * dj[q];
                            den += w;
                        }
                    }
                }
                out.push(num / (rho[ix + iy * nx + iz * nx * ny] * den));
            }
        }
    }
    out
}

/// Extracts an outward-facing 3D surface mesh of all solid topology voxels (`rho >= threshold`).
fn extract_density_mesh(
    rho: &[f32],
    dims: [usize; 3],
    domain: [f32; 3],
    threshold: f32,
) -> TriMesh {
    let [nx, ny, nz] = dims;
    let dx = domain[0] / nx as f32;
    let dy = domain[1] / ny as f32;
    let dz = domain[2] / nz as f32;
    let ox = -0.5 * domain[0];
    let oy = -0.5 * domain[1];
    let oz = 0.0_f32;
    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;
    let solid = |ix: isize, iy: isize, iz: isize| -> bool {
        if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize
        {
            return false;
        }
        rho[idx(ix as usize, iy as usize, iz as usize)] >= threshold
    };

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    let mut push_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], nrm: [f32; 3]| {
        let b = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2, p3]);
        normals.extend_from_slice(&[nrm; 4]);
        // Verify CCW outward winding
        let e1 = Vec3::from_array(p1) - Vec3::from_array(p0);
        let e2 = Vec3::from_array(p2) - Vec3::from_array(p0);
        if e1.cross(e2).dot(Vec3::from_array(nrm)) >= 0.0 {
            indices.push([b, b + 1, b + 2]);
            indices.push([b, b + 2, b + 3]);
        } else {
            indices.push([b, b + 2, b + 1]);
            indices.push([b, b + 3, b + 2]);
        }
    };

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                if !solid(ix as isize, iy as isize, iz as isize) {
                    continue;
                }
                let x0 = ox + ix as f32 * dx;
                let x1 = x0 + dx;
                let y0 = oy + iy as f32 * dy;
                let y1 = y0 + dy;
                let z0 = oz + iz as f32 * dz;
                let z1 = z0 + dz;

                if !solid(ix as isize - 1, iy as isize, iz as isize) {
                    push_quad(
                        [x0, y0, z0],
                        [x0, y0, z1],
                        [x0, y1, z1],
                        [x0, y1, z0],
                        [-1.0, 0.0, 0.0],
                    );
                }
                if !solid(ix as isize + 1, iy as isize, iz as isize) {
                    push_quad(
                        [x1, y0, z0],
                        [x1, y1, z0],
                        [x1, y1, z1],
                        [x1, y0, z1],
                        [1.0, 0.0, 0.0],
                    );
                }
                if !solid(ix as isize, iy as isize - 1, iz as isize) {
                    push_quad(
                        [x0, y0, z0],
                        [x1, y0, z0],
                        [x1, y0, z1],
                        [x0, y0, z1],
                        [0.0, -1.0, 0.0],
                    );
                }
                if !solid(ix as isize, iy as isize + 1, iz as isize) {
                    push_quad(
                        [x0, y1, z0],
                        [x0, y1, z1],
                        [x1, y1, z1],
                        [x1, y1, z0],
                        [0.0, 1.0, 0.0],
                    );
                }
                if !solid(ix as isize, iy as isize, iz as isize - 1) {
                    push_quad(
                        [x0, y0, z0],
                        [x0, y1, z0],
                        [x1, y1, z0],
                        [x1, y0, z0],
                        [0.0, 0.0, -1.0],
                    );
                }
                if !solid(ix as isize, iy as isize, iz as isize + 1) {
                    push_quad(
                        [x0, y0, z1],
                        [x1, y0, z1],
                        [x1, y1, z1],
                        [x0, y1, z1],
                        [0.0, 0.0, 1.0],
                    );
                }
            }
        }
    }

    TriMesh {
        positions,
        normals,
        indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simp_topology_opt_reduces_thermal_compliance_and_meets_volume_constraint() {
        let cfg = TopologyOptConfig {
            dims: [10, 10, 6],
            iterations: 12,
            volume_fraction: 0.35,
            ..Default::default()
        };
        let res = run_thermal_topology_opt(&cfg).unwrap();
        assert!(
            res.final_compliance < res.initial_compliance * 0.75,
            "SIMP must significantly reduce thermal compliance: {} -> {}",
            res.initial_compliance,
            res.final_compliance
        );
        assert!(
            (res.achieved_volume_fraction - 0.35).abs() < 0.03,
            "volume constraint violated: {}",
            res.achieved_volume_fraction
        );
        assert!(
            !res.extracted_mesh.indices.is_empty(),
            "must extract 3D organic mesh"
        );
    }

    #[test]
    fn sensitivities_match_finite_differences() {
        let dims = [5, 4, 3];
        let n = 60;
        let domain = Domain {
            dims,
            shape: [0.8, 1.1, 1.7],
            heat_w: (0..n).map(|g| if g < 6 { 2.0 } else { 0.0 }).collect(),
            is_sink: (0..n).map(|g| g >= 52).collect(),
        };
        let mut k: Vec<f64> = (0..n).map(|g| 1.0 + ((g * 37) % 19) as f64).collect();
        let solve = |k: &[f64]| {
            let mut t = vec![0.0; n];
            domain.solve(k, &mut t).unwrap();
            t
        };
        let exact = domain.sensitivity(&k, &solve(&k));
        for g in [0, 7, 23, 41, 55] {
            let (k0, h) = (k[g], 1e-3 * k[g]);
            k[g] = k0 + h;
            let up = domain.compliance(&solve(&k));
            k[g] = k0 - h;
            let down = domain.compliance(&solve(&k));
            k[g] = k0;
            let fd = (up - down) / (2.0 * h);
            assert!(
                (fd / exact[g] - 1.0).abs() < 1e-3,
                "{g}: {fd} vs {}",
                exact[g]
            );
        }
    }

    #[test]
    fn result_is_consistent_and_scales_with_the_load() {
        let cfg = TopologyOptConfig {
            dims: [10, 10, 6],
            ..Default::default()
        };
        let res = run_thermal_topology_opt(&cfg).unwrap();
        // Energy balance: compliance is the source power times the mean source temperature rise
        assert!((res.achieved_volume_fraction - 0.35).abs() < 1e-6);
        assert!(res.final_compliance > 0.0 && res.t_max_c > res.final_compliance / 60.0 + 25.0);
        let solid = res.densities.iter().filter(|&&d| d >= res.solid_threshold);
        assert!((solid.count() as f64 / 600.0 - 0.35).abs() < 0.03);

        // A load of 1 mW used to be replaced by 1 W and to break the volume constraint
        let small = run_thermal_topology_opt(&TopologyOptConfig {
            heat_load_w: 1e-3,
            ..cfg.clone()
        })
        .unwrap();
        assert!((small.achieved_volume_fraction - 0.35).abs() < 1e-6);
        let ratio = (res.t_max_c - 25.0) / (small.t_max_c - 25.0);
        assert!((ratio / 60_000.0 - 1.0).abs() < 1e-3, "{ratio}");
        for bad in [0.0, -5.0, f64::NAN] {
            let cfg = TopologyOptConfig {
                heat_load_w: bad,
                ..cfg.clone()
            };
            assert!(run_thermal_topology_opt(&cfg).is_err());
        }
    }
}
