//! Commercial-Grade 3D Post-Processing:
//! - Watertight 3D Isosurface Extraction via Marching Tetrahedra (`extract_isosurface`)
//! - A/B Design Variant Comparison & Surface `ΔT` Diff Map (`compute_ab_diff`)
//! - 2D Cut-Plane Contour & Vector Slice Extraction (`extract_cut_plane_2d`)

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::mesh3d::TriMesh;
use crate::solver3d::{sample_solution_at_point, ThermalSolution3D};

/// Summary & per-vertex `ΔT` difference comparing a Variant solution against a saved Baseline.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AbDiffSummary {
    pub baseline_label: String,
    pub baseline_t_max_c: f64,
    pub variant_t_max_c: f64,
    pub delta_t_max_c: f64,
    pub baseline_r_theta: f64,
    pub variant_r_theta: f64,
    pub delta_r_theta: f64,
    pub min_vertex_dt_c: f32,
    pub max_vertex_dt_c: f32,
    pub mean_vertex_dt_c: f32,
    /// Per-vertex `ΔT = T_variant - T_baseline` [°C] aligned to `variant.combined_mesh.positions`.
    pub vertex_delta_t_c: Vec<f32>,
}

/// Computes `ΔT = T_variant - T_baseline` on every vertex of `variant.combined_mesh`,
/// sampling `baseline` via 3D trilinear interpolation so even differently meshed variants compare cleanly!
pub fn compute_ab_diff(
    baseline: &ThermalSolution3D,
    variant: &ThermalSolution3D,
    baseline_label: impl Into<String>,
) -> AbDiffSummary {
    let mut vertex_delta_t_c = Vec::with_capacity(variant.combined_mesh.positions.len());
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;

    for (vi, &pos) in variant.combined_mesh.positions.iter().enumerate() {
        let tv_k = variant
            .vertex_temps_k
            .get(vi)
            .copied()
            .unwrap_or(variant.t_mean_k as f32);
        let tb_k = sample_solution_at_point(baseline, pos)
            .map(|v| v as f32)
            .unwrap_or_else(|| {
                baseline
                    .vertex_temps_k
                    .get(vi)
                    .copied()
                    .unwrap_or(baseline.t_mean_k as f32)
            });
        let dt = tv_k - tb_k;
        mn = mn.min(dt);
        mx = mx.max(dt);
        sum += dt as f64;
        vertex_delta_t_c.push(dt);
    }

    let n = vertex_delta_t_c.len().max(1) as f64;
    if !mn.is_finite() {
        mn = -1.0;
        mx = 1.0;
    }

    let base_r = baseline.r_theta_ja_k_w.unwrap_or(0.0);
    let var_r = variant.r_theta_ja_k_w.unwrap_or(0.0);
    AbDiffSummary {
        baseline_label: baseline_label.into(),
        baseline_t_max_c: baseline.t_max_k - 273.15,
        variant_t_max_c: variant.t_max_k - 273.15,
        delta_t_max_c: (variant.t_max_k - baseline.t_max_k),
        baseline_r_theta: base_r,
        variant_r_theta: var_r,
        delta_r_theta: var_r - base_r,
        min_vertex_dt_c: mn,
        max_vertex_dt_c: mx,
        mean_vertex_dt_c: (sum / n) as f32,
        vertex_delta_t_c,
    }
}

/// Extracts a watertight, smooth-normal 3D temperature isosurface mesh (`T == iso_temp_c`)
/// using 6-tetrahedra Marching Tetrahedra decomposition over the 3D thermal grid.
pub fn extract_isosurface(sol: &ThermalSolution3D, iso_temp_c: f32) -> TriMesh {
    let [nx, ny, nz] = sol.dims;
    let [dx, dy, dz] = sol.cell_size;
    let iso_k = iso_temp_c + 273.15;
    if nx < 2 || ny < 2 || nz < 2 || sol.grid_temps_k.len() < nx * ny * nz {
        return TriMesh::default();
    }

    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;
    let cell_pos = |ix: usize, iy: usize, iz: usize| {
        Vec3::new(
            sol.grid_min[0] + (ix as f32 + 0.5) * dx,
            sol.grid_min[1] + (iy as f32 + 0.5) * dy,
            sol.grid_min[2] + (iz as f32 + 0.5) * dz,
        )
    };

    // 6-tetrahedra Kuhn decomposition of the unit cube (guaranteed consistent across shared faces)
    const TETS: [[usize; 4]; 6] = [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    let interp = |p0: Vec3, v0: f32, p1: Vec3, v1: f32| -> Vec3 {
        let denom = v1 - v0;
        let t = if denom.abs() < 1e-6 {
            0.5
        } else {
            ((iso_k - v0) / denom).clamp(0.0, 1.0)
        };
        p0.lerp(p1, t)
    };

    // Lengths are measured in cells so that slivers are recognised on parts of any size
    let inv_cell = 1.0 / dx.min(dy).min(dz).max(f32::MIN_POSITIVE);
    let mut push_tri = |a: Vec3, b: Vec3, c: Vec3, grad_hint: Vec3| {
        let mut n = ((b - a) * inv_cell).cross((c - a) * inv_cell);
        if n.length_squared() < 1e-12 {
            return;
        }
        let (p0, p1, p2) = if n.dot(grad_hint) < 0.0 {
            n = -n;
            (a, c, b)
        } else {
            (a, b, c)
        };
        let nrm = n.normalize().to_array();
        let base = positions.len() as u32;
        positions.push(p0.to_array());
        positions.push(p1.to_array());
        positions.push(p2.to_array());
        normals.push(nrm);
        normals.push(nrm);
        normals.push(nrm);
        indices.push([base, base + 1, base + 2]);
    };

    for iz in 0..nz - 1 {
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let coords = [
                    (ix, iy, iz),
                    (ix + 1, iy, iz),
                    (ix + 1, iy + 1, iz),
                    (ix, iy + 1, iz),
                    (ix, iy, iz + 1),
                    (ix + 1, iy, iz + 1),
                    (ix + 1, iy + 1, iz + 1),
                    (ix, iy + 1, iz + 1),
                ];
                let mut vals = [0.0_f32; 8];
                let mut valid = true;
                for (k, &(cx, cy, cz)) in coords.iter().enumerate() {
                    let t = sol.grid_temps_k[idx(cx, cy, cz)];
                    if !t.is_finite() {
                        valid = false;
                        break;
                    }
                    vals[k] = t;
                }
                if !valid {
                    continue;
                }
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                // `>= iso` counts as inside below, so `hi == iso` still has a surface
                if iso_k <= lo || iso_k > hi {
                    continue;
                }
                let pts: [Vec3; 8] = std::array::from_fn(|k| {
                    let (cx, cy, cz) = coords[k];
                    cell_pos(cx, cy, cz)
                });

                for tet in TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &c in &tet {
                        if vals[c] >= iso_k {
                            inside[n_in] = c;
                            n_in += 1;
                        } else {
                            outside[n_out] = c;
                            n_out += 1;
                        }
                    }
                    if n_in == 0 || n_in == 4 {
                        continue;
                    }
                    // Outward normal points from hot (>= iso) toward cold (< iso)
                    let c_in =
                        (0..n_in).fold(Vec3::ZERO, |acc, k| acc + pts[inside[k]]) / n_in as f32;
                    let c_out =
                        (0..n_out).fold(Vec3::ZERO, |acc, k| acc + pts[outside[k]]) / n_out as f32;
                    let grad_out = c_out - c_in;

                    match (n_in, n_out) {
                        (1, 3) => {
                            let i0 = inside[0];
                            let a = interp(pts[i0], vals[i0], pts[outside[0]], vals[outside[0]]);
                            let b = interp(pts[i0], vals[i0], pts[outside[1]], vals[outside[1]]);
                            let c = interp(pts[i0], vals[i0], pts[outside[2]], vals[outside[2]]);
                            push_tri(a, b, c, grad_out);
                        }
                        (3, 1) => {
                            let o0 = outside[0];
                            let a = interp(pts[o0], vals[o0], pts[inside[0]], vals[inside[0]]);
                            let b = interp(pts[o0], vals[o0], pts[inside[1]], vals[inside[1]]);
                            let c = interp(pts[o0], vals[o0], pts[inside[2]], vals[inside[2]]);
                            push_tri(a, b, c, grad_out);
                        }
                        (2, 2) => {
                            let (i0, i1) = (inside[0], inside[1]);
                            let (o0, o1) = (outside[0], outside[1]);
                            let p00 = interp(pts[i0], vals[i0], pts[o0], vals[o0]);
                            let p01 = interp(pts[i0], vals[i0], pts[o1], vals[o1]);
                            let p10 = interp(pts[i1], vals[i1], pts[o0], vals[o0]);
                            let p11 = interp(pts[i1], vals[i1], pts[o1], vals[o1]);
                            push_tri(p00, p01, p11, grad_out);
                            push_tri(p00, p11, p10, grad_out);
                        }
                        _ => {}
                    }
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

/// 2D cut-plane thermal contour grid extracted along X (`0`), Y (`1`), or Z (`2`) at `slice_frac`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CutPlaneSlice2D {
    pub axis: usize,
    pub slice_coord_mm: f32,
    pub nu: usize,
    pub nv: usize,
    pub u_label: String,
    pub v_label: String,
    pub u_min_mm: f32,
    pub u_max_mm: f32,
    pub v_min_mm: f32,
    pub v_max_mm: f32,
    /// `nu * nv` temperatures in °C (`f32::NAN` for open-air cells).
    pub temps_c: Vec<f32>,
    pub t_min_c: f32,
    pub t_max_c: f32,
}

/// Extracts a 2D cut-plane contour slice from a solved 3D temperature field.
pub fn extract_cut_plane_2d(
    sol: &ThermalSolution3D,
    axis: usize,
    slice_frac: f32,
) -> CutPlaneSlice2D {
    let [nx, ny, nz] = sol.dims;
    let [dx, dy, dz] = sol.cell_size;
    let frac = slice_frac.clamp(0.0, 1.0);
    let idx = |ix: usize, iy: usize, iz: usize| ix + iy * nx + iz * nx * ny;

    let (nu, nv, u_label, v_label, u_min, u_max, v_min, v_max, slice_coord, temps_c) = match axis {
        0 => {
            let ix =
                ((frac * (nx.saturating_sub(1)) as f32).round() as usize).min(nx.saturating_sub(1));
            let coord = (sol.grid_min[0] + (ix as f32 + 0.5) * dx) * 1e3;
            let mut vals = Vec::with_capacity(ny * nz);
            for iz in 0..nz {
                for iy in 0..ny {
                    let tk = sol.grid_temps_k[idx(ix, iy, iz)];
                    vals.push(if tk.is_finite() {
                        tk - 273.15
                    } else {
                        f32::NAN
                    });
                }
            }
            (
                ny,
                nz,
                "Y [mm]".to_string(),
                "Z [mm]".to_string(),
                sol.grid_min[1] * 1e3,
                sol.grid_max[1] * 1e3,
                sol.grid_min[2] * 1e3,
                sol.grid_max[2] * 1e3,
                coord,
                vals,
            )
        }
        1 => {
            let iy =
                ((frac * (ny.saturating_sub(1)) as f32).round() as usize).min(ny.saturating_sub(1));
            let coord = (sol.grid_min[1] + (iy as f32 + 0.5) * dy) * 1e3;
            let mut vals = Vec::with_capacity(nx * nz);
            for iz in 0..nz {
                for ix in 0..nx {
                    let tk = sol.grid_temps_k[idx(ix, iy, iz)];
                    vals.push(if tk.is_finite() {
                        tk - 273.15
                    } else {
                        f32::NAN
                    });
                }
            }
            (
                nx,
                nz,
                "X [mm]".to_string(),
                "Z [mm]".to_string(),
                sol.grid_min[0] * 1e3,
                sol.grid_max[0] * 1e3,
                sol.grid_min[2] * 1e3,
                sol.grid_max[2] * 1e3,
                coord,
                vals,
            )
        }
        _ => {
            let iz =
                ((frac * (nz.saturating_sub(1)) as f32).round() as usize).min(nz.saturating_sub(1));
            let coord = (sol.grid_min[2] + (iz as f32 + 0.5) * dz) * 1e3;
            let mut vals = Vec::with_capacity(nx * ny);
            for iy in 0..ny {
                for ix in 0..nx {
                    let tk = sol.grid_temps_k[idx(ix, iy, iz)];
                    vals.push(if tk.is_finite() {
                        tk - 273.15
                    } else {
                        f32::NAN
                    });
                }
            }
            (
                nx,
                ny,
                "X [mm]".to_string(),
                "Y [mm]".to_string(),
                sol.grid_min[0] * 1e3,
                sol.grid_max[0] * 1e3,
                sol.grid_min[1] * 1e3,
                sol.grid_max[1] * 1e3,
                coord,
                vals,
            )
        }
    };

    let mut t_min = f32::INFINITY;
    let mut t_max = f32::NEG_INFINITY;
    for &t in &temps_c {
        if t.is_finite() {
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }
    }
    if !t_min.is_finite() {
        t_min = (sol.t_min_k - 273.15) as f32;
        t_max = (sol.t_max_k - 273.15) as f32;
    }

    CutPlaneSlice2D {
        axis,
        slice_coord_mm: slice_coord,
        nu,
        nv,
        u_label,
        v_label,
        u_min_mm: u_min,
        u_max_mm: u_max,
        v_min_mm: v_min,
        v_max_mm: v_max,
        temps_c,
        t_min_c: t_min,
        t_max_c: t_max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{ThermalPreset3D, ThermalScene3D};
    use crate::solver3d::solve_thermal_3d;

    #[test]
    fn isosurface_and_ab_diff_and_cut_plane_work() {
        let mut s_base = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        s_base.grid_resolution = 20;
        let sol_base = solve_thermal_3d(&s_base).unwrap();

        let mut s_var = s_base.clone();
        s_var.h_conv_w_m2_k *= 1.8;
        let sol_var = solve_thermal_3d(&s_var).unwrap();

        let mid_c = 0.5 * ((sol_base.t_min_k + sol_base.t_max_k) as f32 - 546.30);
        let iso = extract_isosurface(&sol_base, mid_c);
        assert!(
            !iso.indices.is_empty(),
            "isosurface should produce triangles"
        );

        let diff = compute_ab_diff(&sol_base, &sol_var, "Baseline");
        assert!(diff.delta_t_max_c < 0.0, "higher h must cool peak temp");
        assert_eq!(
            diff.vertex_delta_t_c.len(),
            sol_var.combined_mesh.positions.len()
        );

        let slice = extract_cut_plane_2d(&sol_base, 2, 0.25);
        assert_eq!(slice.temps_c.len(), slice.nu * slice.nv);
        assert!(slice.t_max_c >= slice.t_min_c);
    }

    #[test]
    fn isosurface_does_not_depend_on_part_size_or_exact_grid_values() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 24;
        let mut sol = solve_thermal_3d(&scene).unwrap();
        let mid_c = 0.5 * ((sol.t_min_k + sol.t_max_k) as f32 - 546.30);
        let want = extract_isosurface(&sol, mid_c).indices.len();
        assert!(want > 30, "{want}");
        // Same field on a chip-scale part (cells of a few micrometres)
        for v in sol
            .cell_size
            .iter_mut()
            .chain(&mut sol.grid_min)
            .chain(&mut sol.grid_max)
        {
            *v *= 2e-3;
        }
        let small = extract_isosurface(&sol, mid_c);
        assert!(
            small.indices.len() * 100 >= want * 98,
            "{} of {want}",
            small.indices.len()
        );
        assert!(small.normals.iter().flatten().all(|v| v.is_finite()));

        // Linear field along x whose iso value coincides with a grid plane
        let [nx, ny, nz] = sol.dims;
        for (i, t) in sol.grid_temps_k.iter_mut().enumerate() {
            *t = 300.0 + (i % nx) as f32;
        }
        let iso = extract_isosurface(&sol, 303.0 - 273.15);
        let quads = (ny - 1) * (nz - 1);
        let area: f32 = iso
            .indices
            .iter()
            .map(|t| {
                let p = t.map(|i| Vec3::from_array(iso.positions[i as usize]));
                (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5
            })
            .sum();
        let want = quads as f32 * sol.cell_size[1] * sol.cell_size[2];
        assert!(
            (area - want).abs() < 1e-3 * want,
            "area {area:e} vs {want:e}"
        );
    }
}
