//! Surface-to-Surface (S2S) View-Factor Radiation & Enclosure Radiosity Solver:
//! - Computes pairwise diffuse view factors `F_{ij}` from the exact rectangle-to-rectangle formulas (Ehlert &
//!   Smith 1993) times a ray-sampled visible fraction, with reciprocity `A_i F_{ij} = A_j F_{ji}`
//! - Solves the exact Gray-Diffuse Radiosity system:
//!   `J_i - (1 - eps_i) * sum_j F_{ij} J_j = eps_i * sigma * T_i^4`
//! - Evaluates net radiative heat exchange `Q_i = A_i * (eps_i / (1 - eps_i)) * (sigma * T_i^4 - J_i)`
//!   for sealed enclosures, power electronics cabinets, and spacecraft thermal decks.

use std::f64::consts::PI;

use glam::{DVec3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::mesh3d::{ThermalScene3D, TriMesh};
use crate::solver3d::{body_surface_temperature, ThermalSolution3D};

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
    /// Ambient / open-sky view factor `F_{i,amb} = 1 - sum_j F_{ij}` of the exposed part of each patch.
    pub ambient_view_factor: Vec<f64>,
    /// Fraction of each patch that is not in contact with another body (only this part radiates).
    #[serde(default)]
    pub exposed_fraction: Vec<f64>,
    pub total_inter_surface_w: f64,
    pub total_ambient_rad_w: f64,
    pub top_exchanges: Vec<RadiationExchangePair>,
}

/// Solves diffuse gray Surface-to-Surface Radiosity across arbitrary patches with ambient enclosure temperature `t_amb_k`.
///
/// Each patch is taken as a square of its area; `enclosure_aabbs` are the solid boxes that block the view
/// or cover patches they touch.
pub fn solve_radiosity_enclosure(
    patches: Vec<RadiationPatch>,
    t_amb_k: f64,
    enclosure_aabbs: &[([f32; 3], [f32; 3])],
) -> S2SRadiationResult {
    let rects = patches.iter().map(PatchRect::square).collect::<Vec<_>>();
    solve_enclosure(patches, &rects, t_amb_k, enclosure_aabbs)
}

fn solve_enclosure(
    patches: Vec<RadiationPatch>,
    rects: &[PatchRect],
    t_amb_k: f64,
    aabbs: &[([f32; 3], [f32; 3])],
) -> S2SRadiationResult {
    let n = patches.len();
    if n == 0 {
        return S2SRadiationResult {
            patches,
            radiosity_w_m2: Vec::new(),
            net_heat_loss_w: Vec::new(),
            ambient_view_factor: Vec::new(),
            exposed_fraction: Vec::new(),
            total_inter_surface_w: 0.0,
            total_ambient_rad_w: 0.0,
            top_exchanges: Vec::new(),
        };
    }

    // 1. Exchange areas S_ij = A_i F_ij (symmetric) and S_i,amb over the exposed part of each patch
    let boxes: Vec<_> = aabbs.iter().map(shrunk_box).collect();
    let exposed_fraction: Vec<f64> = rects.par_iter().map(|r| r.exposed(&boxes)).collect();
    let area: Vec<f64> = (0..n)
        .map(|i| patches[i].area_m2.max(0.0) * exposed_fraction[i])
        .collect();
    // Share of its rectangle that a curved or hollow patch really fills
    let fill: Vec<f64> = (0..n)
        .map(|i| patches[i].area_m2.max(0.0) / rects[i].area().max(1e-300))
        .collect();
    let samples = if n > 300 { 3 } else { 6 };
    let mut s_ex: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            (0..n)
                .map(|j| {
                    if j <= i || area[i] <= 0.0 || area[j] <= 0.0 {
                        0.0
                    } else {
                        fill[i] * fill[j] * exchange_area(&rects[i], &rects[j], &boxes, samples)
                    }
                })
                .collect()
        })
        .collect();
    let mut occluded = vec![false; n];
    for i in 0..n {
        for j in (i + 1)..n {
            s_ex[j][i] = s_ex[i][j];
            let hidden = !boxes.is_empty() && area[i] > 0.0;
            occluded[i] |= hidden;
            occluded[j] |= hidden;
        }
    }
    // Patches from which no ray escapes are sealed in: their row must add up to the whole area. Sampled
    // visibility leaves a small defect either way, removed by symmetric scaling (reciprocity stays).
    let sealed: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| occluded[i] && rects[i].is_sealed(&boxes))
        .collect();
    for _ in 0..60 {
        let d: Vec<f64> = (0..n)
            .map(|i| {
                let sum: f64 = s_ex[i].iter().sum();
                if sum > 0.0 && (sealed[i] || sum > area[i]) {
                    (area[i] / sum).sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        if d.iter().all(|v| (v - 1.0).abs() < 1e-10) {
            break;
        }
        for i in 0..n {
            for j in 0..n {
                s_ex[i][j] *= d[i] * d[j];
            }
        }
    }
    let s_amb: Vec<f64> = (0..n)
        .map(|i| {
            if sealed[i] {
                0.0
            } else {
                (area[i] - s_ex[i].iter().sum::<f64>()).max(0.0)
            }
        })
        .collect();
    let f_amb = (0..n)
        .map(|i| {
            if area[i] > 0.0 {
                s_amb[i] / area[i]
            } else {
                0.0
            }
        })
        .collect();

    // 2. Radiosity system: [eps A_i + (1 - eps) (sum_j S_ij + S_i,amb)] J_i - (1 - eps) sum_j S_ij J_j
    //                      = eps A_i E_bi + (1 - eps) S_i,amb E_b,amb
    let eb_amb = STEFAN_BOLTZMANN * t_amb_k.powi(4);
    let mut j_rad = vec![0.0_f64; n];
    let mut a_mat = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        let ebi = STEFAN_BOLTZMANN * patches[i].temp_k.powi(4);
        let total: f64 = s_ex[i].iter().sum::<f64>() + s_amb[i];
        if total <= 0.0 {
            a_mat[i][i] = 1.0;
            j_rad[i] = ebi;
            continue;
        }
        let eps = patches[i].emissivity.clamp(1e-6, 1.0);
        for j in 0..n {
            a_mat[i][j] = -(1.0 - eps) * s_ex[i][j] / total;
        }
        a_mat[i][i] = 1.0;
        j_rad[i] = eps * ebi + (1.0 - eps) * s_amb[i] / total * eb_amb;
    }
    solve_diagonally_dominant(&mut a_mat, &mut j_rad);

    // 3. Compute net radiative heat transfer per surface & pairwise exchanges
    let mut net_heat_loss_w = vec![0.0_f64; n];
    let mut total_inter_surface_w = 0.0_f64;
    let mut total_ambient_rad_w = 0.0_f64;
    let mut exchanges = Vec::new();

    for i in 0..n {
        let q_amb = s_amb[i] * (j_rad[i] - eb_amb);
        total_ambient_rad_w += q_amb;
        net_heat_loss_w[i] += q_amb;
        for j in (i + 1)..n {
            if s_ex[i][j] <= 0.0 {
                continue;
            }
            let q_ij = s_ex[i][j] * (j_rad[i] - j_rad[j]);
            net_heat_loss_w[i] += q_ij;
            net_heat_loss_w[j] -= q_ij;
            total_inter_surface_w += q_ij.abs();
            if q_ij.abs() > 1e-3 {
                let (src, dst) = if q_ij >= 0.0 { (i, j) } else { (j, i) };
                exchanges.push(RadiationExchangePair {
                    from_surface: format!(
                        "{} ({})",
                        patches[src].body_name, patches[src].face_label
                    ),
                    to_surface: format!("{} ({})", patches[dst].body_name, patches[dst].face_label),
                    view_factor_ij: s_ex[i][j] / area[src],
                    net_heat_w: q_ij.abs(),
                });
            }
        }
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
        exposed_fraction,
        total_inter_surface_w,
        total_ambient_rad_w,
        top_exchanges: exchanges,
    }
}

/// Evaluates S2S View-Factor Radiation directly on all exterior body faces of a solved 3D scene.
///
/// Every body contributes the six faces of its bounding box, carrying the true outer surface area of its mesh
/// and the temperature of the solved field at that surface.
pub fn analyze_scene_s2s_radiation(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
) -> S2SRadiationResult {
    let aabbs: Vec<_> = scene.bodies.iter().map(|b| b.mesh.bounds()).collect();
    let boxes: Vec<_> = aabbs.iter().map(shrunk_box).collect();
    let mut patches = Vec::new();
    let mut rects = Vec::new();
    for (bi, body) in scene.bodies.iter().enumerate() {
        let (mn, mx) = aabbs[bi];
        let mat = body.effective_material();
        for (face, label) in ["+X", "-X", "+Y", "-Y", "+Z", "-Z"].into_iter().enumerate() {
            let (axis, positive) = (face / 2, face % 2 == 0);
            let rect = PatchRect::box_face(mn, mx, axis, positive);
            let skin = outer_triangles(&body.mesh, axis, positive);
            let area: f64 = skin.iter().map(|t| t.1).sum();
            patches.push(RadiationPatch {
                body_name: body.name.clone(),
                face_label: label.to_string(),
                center: rect.center.as_vec3().to_array(),
                normal: rect.normal.as_vec3().to_array(),
                area_m2: area.min(rect.area()),
                emissivity: mat.emissivity,
                temp_k: surface_temperature(sol, bi, &rect, &skin, &boxes, scene.t_ambient_k)
                    .unwrap_or(scene.t_ambient_k),
            });
            rects.push(rect);
        }
    }
    solve_enclosure(patches, &rects, scene.t_ambient_k, &aabbs)
}

/// Triangles of the mesh surface that face mainly along `axis` and lie on that side of the body, with their
/// areas. Their sum equals the box face for boxes, a quarter of the lateral surface for cylinders and the
/// ring area at the end of a pipe.
fn outer_triangles(mesh: &TriMesh, axis: usize, positive: bool) -> Vec<([DVec3; 3], f64)> {
    let sign = if positive { 1.0 } else { -1.0 };
    let (lo, hi) = mesh.bounds();
    let middle = 0.5 * (lo[axis] as f64 + hi[axis] as f64);
    let mut out = Vec::new();
    for tri in &mesh.indices {
        let [Some(a), Some(b), Some(c)] = tri.map(|i| mesh.positions.get(i as usize)) else {
            continue;
        };
        let [a, b, c] = [a, b, c].map(|p| Vec3::from(*p).as_dvec3());
        let n = 0.5 * (b - a).cross(c - a);
        let along = n[axis] * sign;
        // Ties (45 degrees) go to the axis that comes first
        let dominant = (0..3).all(|k| {
            k == axis || along > n[k].abs() * if k < axis { 1.0 + 1e-6 } else { 1.0 - 1e-6 }
        });
        let side = ((a + b + c)[axis] / 3.0 - middle) * sign;
        if along > 0.0 && dominant && side >= 0.0 {
            out.push(([a, b, c], n.length()));
        }
    }
    out
}

/// Centroids of the `n * n` equal parts of a triangle.
fn triangle_points([a, b, c]: [DVec3; 3], n: usize) -> impl Iterator<Item = DVec3> {
    let (u, v) = ((b - a) / n as f64, (c - a) / n as f64);
    (0..n).flat_map(move |i| {
        (0..n - i).flat_map(move |j| {
            let corner = a + u * i as f64 + v * j as f64;
            let upright = Some(corner + (u + v) / 3.0);
            let inverted = (i + j + 1 < n).then(|| corner + (u + v) * (2.0 / 3.0));
            upright.into_iter().chain(inverted)
        })
    })
}

/// Fourth-power mean of the surface temperature over the exposed part of a body face `[K]`.
///
/// Read from the solver's own surface temperatures; a solution without them (loaded from a file) is
/// extrapolated from the two display cells below the face.
fn surface_temperature(
    sol: &ThermalSolution3D,
    body: usize,
    rect: &PatchRect,
    skin: &[([DVec3; 3], f64)],
    boxes: &[Box3],
    t_amb_k: f64,
) -> Option<f64> {
    const M: usize = 12;
    let summary = sol.body_summaries.get(body)?;

    let spacing = 2.0 * rect.u.length().max(rect.v.length()) / M as f64;
    let (mut sum, mut weight) = (0.0, 0.0);
    for &(tri, area) in skin {
        let [a, b, c] = tri;
        let edge = a.distance(b).max(b.distance(c)).max(c.distance(a));
        let n = ((edge / spacing).ceil() as usize).clamp(1, 2 * M);
        for p in triangle_points(tri, n) {
            let on_face = p + rect.normal * (rect.center - p).dot(rect.normal);
            if rect.covered(on_face, boxes) {
                continue;
            }
            if let Some(t) = body_surface_temperature(sol, body, p) {
                let w = area / (n * n) as f64;
                sum += w * t.powi(4);
                weight += w;
            }
        }
    }
    if weight > 0.0 {
        return Some((sum / weight).powf(0.25));
    }

    let cell = Vec3::from(sol.cell_size).as_dvec3();
    let origin = Vec3::from(sol.grid_min).as_dvec3();
    let step = rect.normal * rect.normal.abs().dot(cell);
    let field = |p: DVec3| -> Option<f64> {
        let g = ((p - origin) / cell).floor();
        if !(0..3).all(|d| g[d] >= 0.0 && g[d] < sol.dims[d] as f64) {
            return None;
        }
        let i = g.x as usize + sol.dims[0] * (g.y as usize + sol.dims[1] * g.z as usize);
        let t = *sol.grid_temps_k.get(i)? as f64;
        // The cell may belong to a neighbour of a body thinner than the grid
        t.is_finite()
            .then(|| t.clamp(summary.t_min_k, summary.t_max_k))
    };
    let (mut sum, mut count) = (0.0, 0);
    for k in 0..M * M {
        let p = rect.point(k / M, k % M, M);
        if rect.covered(p, boxes) {
            continue;
        }
        if let Some(t1) = field(p - 0.5 * step) {
            let slope = field(p - 1.5 * step).map_or(0.0, |t2| t1 - t2);
            // A surface facing the ambient lies between the ambient and its first cell
            let t = (t1 + 0.5 * slope).clamp(t1.min(t_amb_k), t1.max(t_amb_k));
            sum += t.powi(4);
            count += 1;
        }
    }
    Some(if count > 0 {
        (sum / count as f64).powf(0.25)
    } else {
        summary.t_mean_k
    })
}

/// Gaussian elimination without pivoting (rows are diagonally dominant with unit diagonal).
fn solve_diagonally_dominant(a: &mut [Vec<f64>], b: &mut [f64]) {
    let n = b.len();
    for k in 0..n {
        let (top, below) = a.split_at_mut(k + 1);
        let (pivot, b_k) = (&top[k], b[k]);
        for (row, b_i) in below.iter_mut().zip(&mut b[k + 1..]) {
            let f = row[k] / pivot[k];
            if f != 0.0 {
                for (v, p) in row[k..].iter_mut().zip(&pivot[k..]) {
                    *v -= f * p;
                }
                *b_i -= f * b_k;
            }
        }
    }
    for k in (0..n).rev() {
        let sum: f64 = (k + 1..n).map(|j| a[k][j] * b[j]).sum();
        b[k] = (b[k] - sum) / a[k][k];
    }
}

type Box3 = (DVec3, DVec3);

/// Box pulled in by a ten-thousandth of its size, so rays along a face or edge do not touch it.
fn shrunk_box((lo, hi): &([f32; 3], [f32; 3])) -> Box3 {
    let (lo, hi) = (Vec3::from(*lo).as_dvec3(), Vec3::from(*hi).as_dvec3());
    let d = (hi - lo) * 1e-4;
    (lo + d, hi - d)
}

/// Whether the ray `o + t d`, `0 <= t <= t_max`, passes through the box.
fn ray_hits_box(o: DVec3, d: DVec3, t_max: f64, (lo, hi): &Box3) -> bool {
    let (mut t0, mut t1) = (0.0_f64, t_max);
    for k in 0..3 {
        if d[k].abs() < 1e-300 {
            if o[k] < lo[k] || o[k] > hi[k] {
                return false;
            }
            continue;
        }
        let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// Rectangular radiating patch.
#[derive(Clone, Debug)]
struct PatchRect {
    center: DVec3,
    normal: DVec3,
    /// Half edges.
    u: DVec3,
    v: DVec3,
    /// `(axis, normal points to +axis)` of an axis-aligned patch.
    axis: Option<(usize, bool)>,
}

impl PatchRect {
    /// Square with the area of `p`, edges along the coordinate axes when its normal is.
    fn square(p: &RadiationPatch) -> Self {
        let normal = Vec3::from(p.normal).as_dvec3().normalize_or_zero();
        let half = 0.5 * p.area_m2.max(0.0).sqrt();
        let axis = (0..3)
            .find(|&k| normal[k].abs() > 1.0 - 1e-9)
            .map(|k| (k, normal[k] > 0.0));
        let (u, v) = match axis {
            Some((k, _)) => (DVec3::AXES[(k + 1) % 3], DVec3::AXES[(k + 2) % 3]),
            None if normal == DVec3::ZERO => (DVec3::ZERO, DVec3::ZERO),
            None => normal.any_orthonormal_pair(),
        };
        Self {
            center: Vec3::from(p.center).as_dvec3(),
            normal,
            u: u * half,
            v: v * half,
            axis,
        }
    }

    fn box_face(lo: [f32; 3], hi: [f32; 3], axis: usize, positive: bool) -> Self {
        let (lo, hi) = (Vec3::from(lo).as_dvec3(), Vec3::from(hi).as_dvec3());
        let mut center = 0.5 * (lo + hi);
        center[axis] = if positive { hi[axis] } else { lo[axis] };
        let half = 0.5 * (hi - lo);
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        Self {
            center,
            normal: DVec3::AXES[axis] * if positive { 1.0 } else { -1.0 },
            u: DVec3::AXES[a] * half[a],
            v: DVec3::AXES[b] * half[b],
            axis: Some((axis, positive)),
        }
    }

    /// Centre of cell `(i, j)` of an `m x m` subdivision.
    fn point(&self, i: usize, j: usize, m: usize) -> DVec3 {
        let f = |k: usize| (2 * k + 1) as f64 / m as f64 - 1.0;
        self.center + self.u * f(i) + self.v * f(j)
    }

    fn bounds(&self) -> Box3 {
        let r = self.u.abs() + self.v.abs();
        (self.center - r, self.center + r)
    }

    fn area(&self) -> f64 {
        4.0 * self.u.length() * self.v.length()
    }

    /// Whether a box touches the patch from outside at `p`.
    fn covered(&self, p: DVec3, boxes: &[Box3]) -> bool {
        boxes.iter().any(|b| {
            // Just beyond the margin by which the boxes were shrunk
            let reach = self.normal.abs().dot(b.1 - b.0) * 2e-4 + 1e-7;
            ray_hits_box(p, self.normal, reach, b)
        })
    }

    /// Fraction of the patch that is not in contact with a box.
    fn exposed(&self, boxes: &[Box3]) -> f64 {
        const M: usize = 24;
        let open = (0..M * M)
            .filter(|k| !self.covered(self.point(k / M, k % M, M), boxes))
            .count();
        open as f64 / (M * M) as f64
    }

    /// Whether every direction from the exposed part of the patch ends on a box.
    fn is_sealed(&self, boxes: &[Box3]) -> bool {
        const M: usize = 4;
        const DIRS: usize = 64;
        let (eu, ev) = self.normal.any_orthonormal_pair();
        let mut escaped = 0;
        for k in 0..M * M {
            let p = self.point(k / M, k % M, M);
            for s in 0..DIRS {
                // Cosine-weighted Fibonacci spiral, turned a little from point to point
                let r2 = (s as f64 + 0.5) / DIRS as f64;
                let phi = 2.399_963_229_728_653 * (s as f64 + k as f64 / (M * M) as f64);
                let dir =
                    (eu * phi.cos() + ev * phi.sin()) * r2.sqrt() + self.normal * (1.0 - r2).sqrt();
                if !boxes.iter().any(|b| ray_hits_box(p, dir, f64::INFINITY, b)) {
                    escaped += 1;
                }
            }
        }
        // Tolerates rays slipping through the seams between shrunken boxes
        escaped * 500 < M * M * DIRS
    }
}

/// Exchange area `A_i F_ij` `[m²]` of two patches, including what the boxes in between hide.
fn exchange_area(a: &PatchRect, b: &PatchRect, boxes: &[Box3], samples: usize) -> f64 {
    // Quick reject: no corner of one patch lies in front of the other
    let reach = |r: &PatchRect, n: DVec3| r.u.dot(n).abs() + r.v.dot(n).abs();
    let ab = b.center - a.center;
    if ab.dot(a.normal) + reach(b, a.normal) <= 0.0 || -ab.dot(b.normal) + reach(a, b.normal) <= 0.0
    {
        return 0.0;
    }
    let (a_lo, a_hi) = a.bounds();
    let (b_lo, b_hi) = b.bounds();
    let (lo, hi) = (a_lo.min(b_lo), a_hi.max(b_hi));
    let blockers: Vec<&Box3> = boxes
        .iter()
        .filter(|(l, h)| l.cmplt(hi).all() && h.cmpgt(lo).all())
        .collect();

    let side =
        a.u.length()
            .max(a.v.length())
            .max(b.u.length())
            .max(b.v.length())
            * 2.0;
    let far = ab.length_squared() > 25.0 * side * side;
    let exact = if far { None } else { exact_exchange(a, b) };
    if let (Some(s), true) = (exact, blockers.is_empty()) {
        return s;
    }
    // Midpoint double-area quadrature: the value itself for distant or tilted patches, only the visible
    // share otherwise
    let m = if exact.is_none() && !far { 14 } else { samples };
    let (mut all, mut seen) = (0.0, 0.0);
    for i in 0..m * m {
        let p = a.point(i / m, i % m, m);
        for j in 0..m * m {
            let d = b.point(j / m, j % m, m) - p;
            let (ca, cb) = (d.dot(a.normal), -d.dot(b.normal));
            if ca <= 0.0 || cb <= 0.0 {
                continue;
            }
            let r2 = d.length_squared();
            let k = ca * cb / (r2 * r2);
            all += k;
            if !blockers.iter().any(|bx| ray_hits_box(p, d, 1.0, bx)) {
                seen += k;
            }
        }
    }
    if all <= 0.0 {
        return 0.0;
    }
    match exact {
        Some(s) => s * seen / all,
        None => seen * a.area() * b.area() / (PI * (m * m * m * m) as f64),
    }
}

/// `A_i F_ij` of two unobstructed axis-aligned rectangles (Ehlert & Smith 1993; Howell C-13, C-15), each
/// clipped to the part in front of the other. `None` for tilted patches.
fn exact_exchange(a: &PatchRect, b: &PatchRect) -> Option<f64> {
    let ((ka, pos_a), (kb, pos_b)) = (a.axis?, b.axis?);
    let (a_lo, a_hi) = a.bounds();
    let (b_lo, b_hi) = b.bounds();
    let sign = |i: usize, j: usize, k: usize, l: usize| {
        if (i + j + k + l).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let mut sum = 0.0;
    if ka == kb {
        let gap = (b.center[ka] - a.center[ka]) * if pos_a { 1.0 } else { -1.0 };
        if pos_a == pos_b || gap <= 0.0 {
            return Some(0.0);
        }
        let (u, v) = ((ka + 1) % 3, (ka + 2) % 3);
        let z2 = gap * gap;
        for (i, x) in [a_lo[u], a_hi[u]].into_iter().enumerate() {
            for (j, xi) in [b_lo[u], b_hi[u]].into_iter().enumerate() {
                for (k, y) in [a_lo[v], a_hi[v]].into_iter().enumerate() {
                    for (l, eta) in [b_lo[v], b_hi[v]].into_iter().enumerate() {
                        let (dx, dy) = (x - xi, y - eta);
                        let (rx, ry) = ((dx * dx + z2).sqrt(), (dy * dy + z2).sqrt());
                        sum += sign(i, j, k, l)
                            * (dy * rx * (dy / rx).atan() + dx * ry * (dx / ry).atan()
                                - 0.5 * z2 * ((dx * dx + dy * dy + z2) / z2).ln());
                    }
                }
            }
        }
    } else {
        // Common direction `w`; `x` = distance of `a`'s points from `b`'s plane, `xi` the reverse
        let w = 3 - ka - kb;
        let ahead = |lo: f64, hi: f64, plane: f64, pos: bool| {
            let (p, q) = if pos {
                (lo - plane, hi - plane)
            } else {
                (plane - hi, plane - lo)
            };
            [p.max(0.0), q.max(0.0)]
        };
        let xs = ahead(a_lo[kb], a_hi[kb], b.center[kb], pos_b);
        let xis = ahead(b_lo[ka], b_hi[ka], a.center[ka], pos_a);
        for (i, x) in xs.into_iter().enumerate() {
            for (j, xi) in xis.into_iter().enumerate() {
                for (k, y) in [a_lo[w], a_hi[w]].into_iter().enumerate() {
                    for (l, eta) in [b_lo[w], b_hi[w]].into_iter().enumerate() {
                        let (d, c2) = (y - eta, x * x + xi * xi);
                        let c = c2.sqrt();
                        let turn = if c > 0.0 { d * c * (d / c).atan() } else { 0.0 };
                        let r2 = c2 + d * d;
                        let log = if r2 > 0.0 { r2.ln() } else { 0.0 };
                        sum += sign(i, j, k, l) * (turn - 0.25 * (c2 - d * d) * log);
                    }
                }
            }
        }
    }
    Some((sum / (2.0 * PI)).max(0.0))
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

    fn patch(
        name: &str,
        center: [f32; 3],
        normal: [f32; 3],
        area: f64,
        eps: f64,
        t: f64,
    ) -> RadiationPatch {
        RadiationPatch {
            body_name: name.into(),
            face_label: String::new(),
            center,
            normal,
            area_m2: area,
            emissivity: eps,
            temp_k: t,
        }
    }

    /// Aligned parallel rectangles, Incropera Table 13.2 / Howell C-11: `x = X/D`, `y = Y/D`.
    fn aligned_parallel_plates(x: f64, y: f64) -> f64 {
        let (x2, y2) = (1.0 + x * x, 1.0 + y * y);
        2.0 / (std::f64::consts::PI * x * y)
            * ((x2 * y2 / (1.0 + x * x + y * y)).sqrt().ln()
                + x * y2.sqrt() * (x / y2.sqrt()).atan()
                + y * x2.sqrt() * (y / x2.sqrt()).atan()
                - x * x.atan()
                - y * y.atan())
    }

    /// Six inward-facing walls of a unit cube, wall 0 (`-X`) at `t0`, the others at `t1`.
    fn cube(eps0: f64, eps1: f64, t0: f64, t1: f64) -> Vec<RadiationPatch> {
        let mut out = Vec::new();
        for d in 0..3 {
            for (c, sign) in [(0.0, 1.0), (1.0, -1.0)] {
                let mut center = [0.5; 3];
                let mut normal = [0.0; 3];
                center[d] = c;
                normal[d] = sign;
                let first = out.is_empty();
                out.push(patch(
                    "wall",
                    center,
                    normal,
                    1.0,
                    if first { eps0 } else { eps1 },
                    if first { t0 } else { t1 },
                ));
            }
        }
        out
    }

    fn pair_factor(r: &S2SRadiationResult) -> f64 {
        r.top_exchanges[0].view_factor_ij
    }

    #[test]
    fn parallel_plate_view_factor_matches_closed_form_at_every_gap() {
        for gap in [0.002_f32, 0.05, 0.2, 1.0, 5.0] {
            let r = solve_radiosity_enclosure(
                vec![
                    patch("a", [0.0; 3], [0.0, 0.0, 1.0], 0.04, 1.0, 900.0),
                    patch("b", [0.0, 0.0, gap], [0.0, 0.0, -1.0], 0.04, 1.0, 300.0),
                ],
                300.0,
                &[],
            );
            let exact = aligned_parallel_plates(0.2 / gap as f64, 0.2 / gap as f64);
            let f = pair_factor(&r);
            assert!(
                (f / exact - 1.0).abs() < 5e-3,
                "gap {gap}: F={f}, exact {exact}"
            );
        }
    }

    #[test]
    fn cube_enclosure_view_factors_sum_to_one_and_conserve_energy() {
        // Unit cube: opposite 0.199825, adjacent 0.200044 (Howell C-11, C-14)
        let r = solve_radiosity_enclosure(cube(0.8, 0.3, 800.0, 400.0), 300.0, &[]);
        assert!(r.ambient_view_factor.iter().all(|f| f.abs() < 1e-6));
        assert!(r.total_ambient_rad_w.abs() < 1e-3);
        let from_hot: Vec<f64> = r
            .top_exchanges
            .iter()
            .filter(|e| e.from_surface == "wall ()")
            .map(|e| e.view_factor_ij)
            .collect();
        assert!(from_hot
            .iter()
            .all(|f| (f - 0.199825).abs() < 2e-5 || (f - 0.200044).abs() < 2e-5));
        let (net, hot) = (r.net_heat_loss_w.iter().sum::<f64>(), r.net_heat_loss_w[0]);
        assert!(net.abs() < 1e-6 * hot, "sum Q = {net}, hot wall {hot}");
        // Black surroundings at uniform temperature: Q = eps A sigma (T1^4 - T2^4)
        let r = solve_radiosity_enclosure(cube(0.05, 1.0, 800.0, 400.0), 300.0, &[]);
        let exact = 0.05 * STEFAN_BOLTZMANN * (800f64.powi(4) - 400f64.powi(4));
        assert!((r.net_heat_loss_w[0] / exact - 1.0).abs() < 1e-5);
    }

    #[test]
    fn low_emissivity_plates_reach_the_two_surface_solution() {
        // Two gray plates with view factor F, surroundings as cold as plate 2:
        // q2 = eps^2 F sigma (T1^4 - T2^4) / (1 - (1 - eps)^2 F^2), which for F = 1 is the textbook
        // sigma (T1^4 - T2^4) / (1/eps + 1/eps - 1)
        let f = aligned_parallel_plates(1e4, 1e4);
        for eps in [0.005, 0.02, 0.1, 1.0] {
            let r = solve_radiosity_enclosure(
                vec![
                    patch("hot", [0.0; 3], [0.0, 0.0, 1.0], 1.0, eps, 700.0),
                    patch("cold", [0.0, 0.0, 1e-4], [0.0, 0.0, -1.0], 1.0, eps, 300.0),
                ],
                300.0,
                &[],
            );
            let exact = eps * eps * f * STEFAN_BOLTZMANN * (700f64.powi(4) - 300f64.powi(4))
                / (1.0 - ((1.0 - eps) * f).powi(2));
            let q = -r.net_heat_loss_w[1];
            assert!(
                (q / exact - 1.0).abs() < 2e-3,
                "eps {eps}: {q} W, exact {exact} W"
            );
        }
    }

    #[test]
    fn partial_occlusion_removes_the_blocked_share() {
        // A block standing on the x < 0 half of the lower plate hides exactly that half
        let plates = || {
            vec![
                patch("a", [0.0; 3], [0.0, 0.0, 1.0], 0.04, 1.0, 900.0),
                patch("b", [0.0, 0.0, 0.2], [0.0, 0.0, -1.0], 0.04, 1.0, 300.0),
            ]
        };
        let open = solve_radiosity_enclosure(plates(), 300.0, &[]);
        let half =
            solve_radiosity_enclosure(plates(), 300.0, &[([-0.1, -0.1, 0.0], [0.0, 0.1, 1e-5])]);
        let ratio = half.total_inter_surface_w / open.total_inter_surface_w;
        assert!((ratio - 0.5).abs() < 0.01, "blocked half leaves {ratio}");
    }

    #[test]
    fn faces_in_contact_do_not_radiate_and_a_sealed_box_does_not_leak() {
        use crate::mesh3d::ThermalPreset3D;
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::SealedChargerAdapter);
        scene.grid_resolution = 24;
        let sol = crate::solver3d::solve_thermal_3d(&scene).unwrap();
        let r = analyze_scene_s2s_radiation(&scene, &sol);
        let (lo, hi) = scene.bounds();
        let mut outer_loss = 0.0;
        for (i, p) in r.patches.iter().enumerate() {
            let on_hull = (0..3).any(|d| {
                (p.normal[d] > 0.5 && (p.center[d] - hi[d]).abs() < 1e-6)
                    || (p.normal[d] < -0.5 && (p.center[d] - lo[d]).abs() < 1e-6)
            });
            if on_hull {
                outer_loss += p.emissivity
                    * p.area_m2
                    * STEFAN_BOLTZMANN
                    * (p.temp_k.powi(4) - scene.t_ambient_k.powi(4));
            } else {
                assert!(
                    r.ambient_view_factor[i] < 1e-9,
                    "{} {} sees ambient {}",
                    p.body_name,
                    p.face_label,
                    r.ambient_view_factor[i]
                );
            }
        }
        assert!((r.total_ambient_rad_w / outer_loss - 1.0).abs() < 1e-3);
        let net: f64 = r.net_heat_loss_w.iter().sum();
        assert!((net - r.total_ambient_rad_w).abs() < 1e-9 * r.total_ambient_rad_w.abs().max(1.0));

        // Two stacked cubes: 10 of 12 faces radiate
        scene.bodies.truncate(2);
        for (b, z) in scene.bodies.iter_mut().zip([0.0, 0.1]) {
            b.mesh = TriMesh::box_solid([0.0, 0.0, z], [0.1, 0.1, z + 0.1]);
        }
        let mut hot = sol.clone();
        hot.field = None;
        for s in &mut hot.body_summaries {
            (s.t_min_k, s.t_mean_k, s.t_max_k) = (400.0, 400.0, 400.0);
        }
        let r = analyze_scene_s2s_radiation(&scene, &hot);
        let exact: f64 = scene
            .bodies
            .iter()
            .map(|b| b.effective_material().emissivity * 5.0 * 0.01)
            .sum::<f64>()
            * STEFAN_BOLTZMANN
            * (400f64.powi(4) - scene.t_ambient_k.powi(4));
        assert!(
            (r.total_ambient_rad_w / exact - 1.0).abs() < 1e-3,
            "{} W vs {exact} W",
            r.total_ambient_rad_w
        );
    }

    #[test]
    fn cylinder_radiates_its_true_area_at_its_surface_temperature() {
        use crate::mesh3d::ThermalPreset3D;
        // Pipe insulation: 185 C inside, a few ten degrees at the jacket
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::InsulatedSteamPipe);
        scene.grid_resolution = 40;
        let sol = crate::solver3d::solve_thermal_3d(&scene).unwrap();
        let r = analyze_scene_s2s_radiation(&scene, &sol);
        let of = |body: &str| -> Vec<usize> {
            (0..r.patches.len())
                .filter(|&i| r.patches[i].body_name.contains(body))
                .collect()
        };
        let pi = std::f64::consts::PI;
        let area = |ids: &[usize]| ids.iter().map(|&i| r.patches[i].area_m2).sum::<f64>();
        let jacket = of("Jacket");
        // Lateral surface pi D L (32-sided mesh: -0.2 %) and two end rings
        let exact = pi * 0.104 * 0.12 + 2.0 * pi * (0.052f64.powi(2) - 0.028f64.powi(2));
        assert!(
            (area(&jacket) / exact - 1.0).abs() < 0.01,
            "{}",
            area(&jacket)
        );

        // The lateral faces must be cooler than the jacket on average, and warmer than the air
        let mean = sol.body_summaries[1].t_mean_k;
        for &i in jacket.iter().filter(|&&i| r.patches[i].normal[2] == 0.0) {
            let t = r.patches[i].temp_k;
            assert!(
                t < mean - 5.0 && t > scene.t_ambient_k,
                "{}: {t} K, body mean {mean} K",
                r.patches[i].face_label
            );
        }
        // Radiation of the jacket agrees with the 3D solver, which lists the losses of unknown cells
        // only: the pipe wall has a prescribed temperature.
        let q: f64 = jacket.iter().map(|&i| r.net_heat_loss_w[i]).sum();
        assert!(
            (q / sol.q_radiation_out_w - 1.0).abs() < 0.05,
            "{q} W, solver {} W",
            sol.q_radiation_out_w
        );

        // The buried pipe wall radiates only through its two end rings
        let ends: f64 = of("Pipe")
            .iter()
            .map(|&i| r.patches[i].area_m2 * r.exposed_fraction[i])
            .sum();
        let exact = 2.0 * pi * (0.028f64.powi(2) - 0.022f64.powi(2));
        assert!((ends / exact - 1.0).abs() < 0.02, "{ends} vs {exact} m2");
    }
}
