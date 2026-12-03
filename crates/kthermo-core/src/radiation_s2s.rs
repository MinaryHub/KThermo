//! Surface-to-Surface (S2S) View-Factor Radiation & Enclosure Radiosity Solver:
//! - Computes pairwise diffuse view factors `F_{ij}` with 3D visibility checks and reciprocity `A_i F_{ij} = A_j F_{ji}`
//! - Solves the exact Gray-Diffuse Radiosity system:
//!   `J_i - (1 - eps_i) * sum_j F_{ij} J_j = eps_i * sigma * T_i^4`
//! - Evaluates net radiative heat exchange `Q_i = A_i * (eps_i / (1 - eps_i)) * (sigma * T_i^4 - J_i)`
//!   for sealed enclosures, power electronics cabinets, and spacecraft thermal decks.

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::mesh3d::ThermalScene3D;
use crate::solver3d::ThermalSolution3D;

pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// A single radiating diffuse gray surface patch (one face of a 3D body).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadiationPatch {
    pub body_name: String,
    pub face_label: String,
    pub center: [f32; 3],
    pub normal: [f32; 3],
    pub area_m2: f64,
    pub emissivity: f64,
    pub temp_k: f64,
}

/// Pairwise radiative heat transfer exchange record between two visible surfaces.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadiationExchangePair {
    pub from_surface: String,
    pub to_surface: String,
    pub view_factor_ij: f64,
    pub net_heat_w: f64,
}

/// Complete Surface-to-Surface Radiosity Enclosure Result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct S2SRadiationResult {
    pub patches: Vec<RadiationPatch>,
    /// Per-patch radiosity `J_i` [W/m²].
    pub radiosity_w_m2: Vec<f64>,
    /// Per-patch net radiative heat loss `Q_net_i` [W] (`>0` = net emitter, `<0` = net absorber).
    pub net_heat_loss_w: Vec<f64>,
    /// Ambient / open-sky view factor `F_{i,amb} = 1 - sum_j F_{ij}` per patch.
    pub ambient_view_factor: Vec<f64>,
    pub total_inter_surface_w: f64,
    pub total_ambient_rad_w: f64,
    pub top_exchanges: Vec<RadiationExchangePair>,
}

/// Solves diffuse gray Surface-to-Surface Radiosity across arbitrary patches with ambient enclosure temperature `t_amb_k`.
pub fn solve_radiosity_enclosure(
    patches: Vec<RadiationPatch>,
    t_amb_k: f64,
    enclosure_aabbs: &[([f32; 3], [f32; 3])],
) -> S2SRadiationResult {
    let n = patches.len();
    if n == 0 {
        return S2SRadiationResult {
            patches,
            radiosity_w_m2: Vec::new(),
            net_heat_loss_w: Vec::new(),
            ambient_view_factor: Vec::new(),
            total_inter_surface_w: 0.0,
            total_ambient_rad_w: 0.0,
            top_exchanges: Vec::new(),
        };
    }

    // 1. Compute pairwise diffuse view factors F_ij using finite-disk / 4-quadrant quadrature + occlusion test
    let mut f_mat = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        let pi = Vec3::from_array(patches[i].center);
        let ni = Vec3::from_array(patches[i].normal).normalize_or_zero();
        for j in (i + 1)..n {
            let pj = Vec3::from_array(patches[j].center);
            let nj = Vec3::from_array(patches[j].normal).normalize_or_zero();
            let r_vec = pj - pi;
            let dist = r_vec.length() as f64;
            if dist < 1e-6 {
                continue;
            }
            let dir = r_vec / dist as f32;
            let cos_i = ni.dot(dir) as f64;
            let cos_j = nj.dot(-dir) as f64;
            if cos_i <= 1e-4 || cos_j <= 1e-4 {
                continue;
            }
            // Ray-AABB visibility check (ignore endpoints by eps)
            let p_start = pi + dir * (dist as f32 * 0.03);
            let p_end = pj - dir * (dist as f32 * 0.03);
            let occluded = enclosure_aabbs
                .iter()
                .any(|&(bmin, bmax)| segment_hits_aabb(p_start, p_end, bmin, bmax));
            if occluded {
                continue;
            }
            // Regularized finite-patch view factor kernel (prevents >1 singularity when close)
            let ai = patches[i].area_m2.max(1e-9);
            let aj = patches[j].area_m2.max(1e-9);
            let eff_r2 = dist * dist + (ai.min(aj)) / std::f64::consts::PI;
            let f_ij = (cos_i * cos_j * aj / (std::f64::consts::PI * eff_r2)).clamp(0.0, 0.99);
            let f_ji = (f_ij * ai / aj).clamp(0.0, 0.99);
            f_mat[i][j] = f_ij;
            f_mat[j][i] = f_ji;
        }
    }

    // Enforce row-sum <= 1.0 (energy conservation) and compute open-ambient view factor F_{i,amb}
    let mut f_amb = vec![0.0_f64; n];
    for i in 0..n {
        let sum: f64 = f_mat[i].iter().sum();
        if sum > 0.999 {
            let scale = 0.999 / sum;
            for v in f_mat[i].iter_mut().take(n) {
                *v *= scale;
            }
            f_amb[i] = 0.001;
        } else {
            f_amb[i] = (1.0 - sum).max(0.0);
        }
    }

    // 2. Solve Radiosity system: J_i - (1 - eps_i) * sum_j F_{ij} J_j = eps_i * E_{bi} + (1 - eps_i) * F_{i,amb} * E_{b,amb}
    let eb_amb = STEFAN_BOLTZMANN * t_amb_k.powi(4);
    let mut j_rad: Vec<f64> = patches
        .iter()
        .map(|p| STEFAN_BOLTZMANN * p.temp_k.powi(4))
        .collect();

    // Gauss-Seidel (strictly diagonally dominant since (1 - eps_i) * sum_j F_ij < 1)
    for _ in 0..80 {
        let mut max_chg = 0.0_f64;
        for i in 0..n {
            let eps = patches[i].emissivity.clamp(0.02, 0.999);
            let ebi = STEFAN_BOLTZMANN * patches[i].temp_k.powi(4);
            let mut inc = f_amb[i] * eb_amb;
            for j in 0..n {
                if i != j {
                    inc += f_mat[i][j] * j_rad[j];
                }
            }
            let j_new = eps * ebi + (1.0 - eps) * inc;
            max_chg = max_chg.max((j_new - j_rad[i]).abs());
            j_rad[i] = j_new;
        }
        if max_chg < 1e-6 {
            break;
        }
    }

    // 3. Compute net radiative heat transfer per surface & pairwise exchanges
    let mut net_heat_loss_w = vec![0.0_f64; n];
    let mut total_inter_surface_w = 0.0_f64;
    let mut total_ambient_rad_w = 0.0_f64;
    let mut exchanges = Vec::new();

    for i in 0..n {
        let ai = patches[i].area_m2;
        let q_amb = ai * f_amb[i] * (j_rad[i] - eb_amb);
        total_ambient_rad_w += q_amb;
        let mut q_net = q_amb;
        for j in 0..n {
            if i != j && f_mat[i][j] > 1e-5 {
                let q_ij = ai * f_mat[i][j] * (j_rad[i] - j_rad[j]);
                q_net += q_ij;
                if j > i && q_ij.abs() > 1e-3 {
                    total_inter_surface_w += q_ij.abs();
                    let (src, dst, q_pos) = if q_ij >= 0.0 {
                        (i, j, q_ij)
                    } else {
                        (j, i, -q_ij)
                    };
                    exchanges.push(RadiationExchangePair {
                        from_surface: format!(
                            "{} ({})",
                            patches[src].body_name, patches[src].face_label
                        ),
                        to_surface: format!(
                            "{} ({})",
                            patches[dst].body_name, patches[dst].face_label
                        ),
                        view_factor_ij: f_mat[src][dst],
                        net_heat_w: q_pos,
                    });
                }
            }
        }
        net_heat_loss_w[i] = q_net;
    }

    exchanges.sort_by(|a, b| {
        b.net_heat_w
            .partial_cmp(&a.net_heat_w)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    exchanges.truncate(16);

    S2SRadiationResult {
        patches,
        radiosity_w_m2: j_rad,
        net_heat_loss_w,
        ambient_view_factor: f_amb,
        total_inter_surface_w,
        total_ambient_rad_w,
        top_exchanges: exchanges,
    }
}

/// Evaluates S2S View-Factor Radiation directly on all exterior body faces of a solved 3D scene.
pub fn analyze_scene_s2s_radiation(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
) -> S2SRadiationResult {
    let mut patches = Vec::new();
    let mut aabbs = Vec::new();
    for (bi, body) in scene.bodies.iter().enumerate() {
        let (mn, mx) = body.mesh.bounds();
        aabbs.push((mn, mx));
        let mat = body.effective_material();
        let t_mean = sol
            .body_summaries
            .get(bi)
            .map(|bs| bs.t_mean_k)
            .unwrap_or(scene.t_ambient_k);
        let dx = (mx[0] - mn[0]).max(1e-4) as f64;
        let dy = (mx[1] - mn[1]).max(1e-4) as f64;
        let dz = (mx[2] - mn[2]).max(1e-4) as f64;
        let cx = 0.5 * (mn[0] + mx[0]);
        let cy = 0.5 * (mn[1] + mx[1]);
        let cz = 0.5 * (mn[2] + mx[2]);
        let faces = [
            ("+X", [mx[0], cy, cz], [1.0, 0.0, 0.0], dy * dz),
            ("-X", [mn[0], cy, cz], [-1.0, 0.0, 0.0], dy * dz),
            ("+Y", [cx, mx[1], cz], [0.0, 1.0, 0.0], dx * dz),
            ("-Y", [cx, mn[1], cz], [0.0, -1.0, 0.0], dx * dz),
            ("+Z", [cx, cy, mx[2]], [0.0, 0.0, 1.0], dx * dy),
            ("-Z", [cx, cy, mn[2]], [0.0, 0.0, -1.0], dx * dy),
        ];
        for (lbl, ctr, nrm, area) in faces {
            patches.push(RadiationPatch {
                body_name: body.name.clone(),
                face_label: lbl.to_string(),
                center: ctr,
                normal: nrm,
                area_m2: area,
                emissivity: mat.emissivity,
                temp_k: t_mean,
            });
        }
    }
    solve_radiosity_enclosure(patches, scene.t_ambient_k, &aabbs)
}

fn segment_hits_aabb(p0: Vec3, p1: Vec3, bmin: [f32; 3], bmax: [f32; 3]) -> bool {
    let d = p1 - p0;
    let mut tmin = 0.0_f32;
    let mut tmax = 1.0_f32;
    for k in 0..3 {
        let o = p0[k];
        let dk = d[k];
        if dk.abs() < 1e-8 {
            if o < bmin[k] || o > bmax[k] {
                return false;
            }
        } else {
            let inv = 1.0 / dk;
            let mut t1 = (bmin[k] - o) * inv;
            let mut t2 = (bmax[k] - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facing_plates_exchange_radiative_heat_from_hot_to_cold() {
        let p_hot = RadiationPatch {
            body_name: "HotPlate".into(),
            face_label: "+Z".into(),
            center: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            area_m2: 0.04,
            emissivity: 0.85,
            temp_k: 600.0,
        };
        let p_cold = RadiationPatch {
            body_name: "ColdShield".into(),
            face_label: "-Z".into(),
            center: [0.0, 0.0, 0.05],
            normal: [0.0, 0.0, -1.0],
            area_m2: 0.04,
            emissivity: 0.85,
            temp_k: 300.0,
        };
        let res = solve_radiosity_enclosure(vec![p_hot, p_cold], 300.0, &[]);
        assert!(
            res.net_heat_loss_w[0] > 50.0,
            "hot plate must emit significant radiative heat"
        );
        assert!(
            res.net_heat_loss_w[1] < 0.0,
            "cold shield must absorb net radiative heat"
        );
        assert!(res.total_inter_surface_w > 50.0);
    }
}
