//! Pure-Rust ISO 10303-21 STEP (`.step`/`.stp`) and IGES (`.iges`/`.igs`) CAD B-Rep / Surface
//! parser & tessellator with automatic embedded unit detection and multi-body assembly support.

use std::collections::{HashMap, HashSet};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::mesh3d::{CadLengthUnit, TriMesh};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CadFormat {
    Obj,
    Stl,
    Step,
    Iges,
}

impl CadFormat {
    pub fn label(self) -> &'static str {
        match self {
            Self::Obj => "Wavefront OBJ",
            Self::Stl => "STL (ASCII/Binary)",
            Self::Step => "ISO 10303 STEP",
            Self::Iges => "IGES CAD",
        }
    }
}

/// A named solid body tessellated from a multi-body STEP/IGES/mesh CAD file.
#[derive(Clone, Debug)]
pub struct ImportedCadSolid {
    pub name: String,
    pub mesh: TriMesh,
}

/// Full parsed CAD assembly prior to final length-unit scaling.
#[derive(Clone, Debug)]
pub struct ParsedCadAssembly {
    pub format: CadFormat,
    /// Unit declared inside STEP (`SI_UNIT` / `CONVERSION_BASED_UNIT`) or IGES Global Section (`G`).
    pub detected_unit: Option<CadLengthUnit>,
    pub solids: Vec<ImportedCadSolid>,
    pub entity_count: usize,
}

// ============================================================================
// Work budget: hostile or corrupt files must end in an error, not in a hang / OOM
// ============================================================================

/// Triangles accepted from one CAD file (far beyond what the voxel solver can resolve).
const MAX_CAD_TRIANGLES: usize = 4_000_000;

/// STEP/IGES entities may reference each other any number of times, so a small file can describe
/// an enormous amount of work. The budget grows with file size; real files stay well below it.
struct WorkBudget(std::cell::Cell<u64>);

impl WorkBudget {
    fn for_text(text: &str) -> Self {
        Self(std::cell::Cell::new(50_000_000 + 64 * text.len() as u64))
    }

    fn spend(&self, amount: usize) -> anyhow::Result<()> {
        match self.0.get().checked_sub(amount as u64) {
            Some(rest) => {
                self.0.set(rest);
                Ok(())
            }
            None => anyhow::bail!(
                "CAD 파일이 지나치게 복잡하거나 비정상적으로 반복 참조합니다 (처리 한도 초과)"
            ),
        }
    }
}

fn check_triangle_count(mesh: &TriMesh) -> anyhow::Result<()> {
    if mesh.indices.len() > MAX_CAD_TRIANGLES || mesh.positions.len() > 4 * MAX_CAD_TRIANGLES {
        anyhow::bail!("CAD 형상의 삼각형 수가 한도({MAX_CAD_TRIANGLES})를 초과합니다");
    }
    Ok(())
}

/// Parses one finite `f32` coordinate (`nan`, `inf` and overflowing literals are rejected).
fn parse_coord(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

// ============================================================================
// Geometry helpers: 3D planar ear-clipping triangulation & cylindrical stitching
// ============================================================================

/// Area-weighted (non-normalized) polygon normal, evaluated relative to the first vertex so that
/// small faces far from the origin keep their precision.
fn newell_area_vector(pts: &[Vec3]) -> glam::DVec3 {
    let Some(&o) = pts.first() else {
        return glam::DVec3::ZERO;
    };
    let o = o.as_dvec3();
    let mut n = glam::DVec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i].as_dvec3() - o;
        let b = pts[(i + 1) % pts.len()].as_dvec3() - o;
        n += a.cross(b);
    }
    n * 0.5
}

fn newell_normal(pts: &[Vec3]) -> Vec3 {
    newell_area_vector(pts)
        .try_normalize()
        .map_or(Vec3::Z, |n| n.as_vec3())
}

/// Right-handed in-plane axes `(u, v)` with `u × v = n`.
fn plane_axes(n: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u = ref_axis.cross(n).normalize_or_zero();
    (u, n.cross(u).normalize_or_zero())
}

fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    const EPS: f64 = 1e-12; // polygons are scaled to unit size
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    let has_neg = c1 < -EPS || c2 < -EPS || c3 < -EPS;
    let has_pos = c1 > EPS || c2 > EPS || c3 > EPS;
    !(has_neg && has_pos)
}

fn extent(pts: &[Vec3]) -> f32 {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for &p in pts {
        mn = mn.min(p);
        mx = mx.max(p);
    }
    if pts.is_empty() {
        0.0
    } else {
        (mx - mn).max_element()
    }
}

/// Deduplicates consecutive near-identical vertices in a 3D loop (tolerance relative to its size,
/// because the file unit may be metres as well as micrometres).
fn clean_loop(raw: &[Vec3]) -> Vec<Vec3> {
    let tol = (extent(raw) * 1e-6).max(f32::MIN_POSITIVE);
    let mut out: Vec<Vec3> = Vec::with_capacity(raw.len());
    for &p in raw {
        if out.last().is_none_or(|&prev| prev.distance(p) > tol) {
            out.push(p);
        }
    }
    while out.len() > 2 && out[0].distance(out[out.len() - 1]) <= tol {
        out.pop();
    }
    out
}

/// Splits the region enclosed by `edges` (even-odd rule, any number of loops) into trapezoids
/// between consecutive `breaks` and calls `emit([x0, x1], [lo0, lo1], [hi0, hi1])` for each.
///
/// `apex` closes strips with an odd number of crossings (a cone whose tip has no edge). Returns
/// `false` if the outline is not closed.
fn sweep_trapezoids(
    mut edges: Vec<[[f64; 2]; 2]>,
    breaks: &[f64],
    apex: Option<f64>,
    budget: &WorkBudget,
    mut emit: impl FnMut([f64; 2], [f64; 2], [f64; 2]) -> anyhow::Result<()>,
) -> anyhow::Result<bool> {
    for e in &mut edges {
        if e[0][0] > e[1][0] {
            e.swap(0, 1);
        }
    }
    edges.sort_by(|a, b| a[0][0].total_cmp(&b[0][0]));
    let mut next = 0usize;
    let mut active: Vec<[[f64; 2]; 2]> = Vec::new();
    let mut spans: Vec<[f64; 2]> = Vec::new();
    for w in breaks.windows(2) {
        let (x0, x1) = (w[0], w[1]);
        let mid = 0.5 * (x0 + x1);
        while next < edges.len() && edges[next][0][0] <= mid {
            active.push(edges[next]);
            next += 1;
        }
        active.retain(|e| e[1][0] > mid);
        budget.spend(active.len() + 1)?;
        spans.clear();
        spans.extend(active.iter().map(|[a, b]| {
            let at = |x: f64| a[1] + (b[1] - a[1]) * ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
            [at(x0), at(x1)]
        }));
        if spans.len() % 2 == 1 {
            match apex {
                Some(y) => spans.push([y, y]),
                None => return Ok(false),
            }
        }
        spans.sort_by(|a, b| (a[0] + a[1]).total_cmp(&(b[0] + b[1])));
        for pair in spans.chunks_exact(2) {
            emit([x0, x1], pair[0], pair[1])?;
        }
    }
    Ok(true)
}

/// Sorts and merges sweep positions closer than `eps`.
fn sorted_breaks(mut xs: Vec<f64>, eps: f64) -> Vec<f64> {
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|b, a| *b - *a <= eps);
    xs
}

/// Appends a quad `p` (counter-clockwise seen from `normals`), skipping collapsed triangles.
fn push_quad(mesh: &mut TriMesh, p: [Vec3; 4], normals: [Vec3; 4], flip: bool) {
    let base = mesh.positions.len() as u32;
    mesh.positions.extend(p.iter().map(|v| v.to_array()));
    mesh.normals.extend(
        normals
            .iter()
            .map(|n| if flip { -*n } else { *n }.to_array()),
    );
    for t in [[0usize, 1, 2], [0, 2, 3]] {
        let (a, b, c) = (p[t[0]], p[t[1]], p[t[2]]);
        if a == b || b == c || a == c {
            continue;
        }
        let t = t.map(|k| base + k as u32);
        mesh.indices.push(if flip { [t[0], t[2], t[1]] } else { t });
    }
}

/// Triangulates a planar face with holes (or a very large outline) with a trapezoid sweep.
fn sweep_planar_face_into(
    mesh: &mut TriMesh,
    loops: &[Vec<Vec3>],
    budget: &WorkBudget,
) -> anyhow::Result<bool> {
    let Some(outer) = loops.iter().max_by(|a, b| {
        newell_area_vector(a)
            .length_squared()
            .total_cmp(&newell_area_vector(b).length_squared())
    }) else {
        return Ok(false);
    };
    let n = newell_normal(outer);
    let (u, v) = plane_axes(n);
    let origin = outer[0];
    let to2d = |p: Vec3| {
        let d = (p - origin).as_dvec3();
        [d.dot(u.as_dvec3()), d.dot(v.as_dvec3())]
    };
    let mut edges = Vec::new();
    let mut xs = Vec::new();
    for lp in loops {
        for i in 0..lp.len() {
            let (a, b) = (to2d(lp[i]), to2d(lp[(i + 1) % lp.len()]));
            xs.push(a[0]);
            if a[0] != b[0] {
                edges.push([a, b]);
            }
        }
    }
    let eps = f64::from(extent(outer)) * 1e-7;
    let breaks = sorted_breaks(xs, eps);
    let at = |x: f64, y: f64| origin + (u.as_dvec3() * x + v.as_dvec3() * y).as_vec3();
    sweep_trapezoids(edges, &breaks, None, budget, |x, lo, hi| {
        if hi[0] - lo[0] > eps || hi[1] - lo[1] > eps {
            push_quad(
                mesh,
                [
                    at(x[0], lo[0]),
                    at(x[1], lo[1]),
                    at(x[1], hi[1]),
                    at(x[0], hi[0]),
                ],
                [n; 4],
                false,
            );
        }
        check_triangle_count(mesh)
    })
}

/// Triangulates a cylindrical or conical face by unrolling its loops into (angle, height).
///
/// Handles faces closed along a seam edge, two separate rims, partial sectors and cut-outs alike.
/// `radius` is `None` for cones, whose radius profile follows from the loop points themselves.
fn sweep_revolved_face_into(
    mesh: &mut TriMesh,
    loops: &[Vec<Vec3>],
    (origin, z_axis, x_axis): (Vec3, Vec3, Vec3),
    radius: Option<f64>,
    same_sense: bool,
    budget: &WorkBudget,
) -> anyhow::Result<bool> {
    use std::f64::consts::TAU;
    let (o, z, x) = (origin.as_dvec3(), z_axis.as_dvec3(), x_axis.as_dvec3());
    let y = z.cross(x);
    // (angle, height, radius) of every loop vertex
    let polar = |p: Vec3| {
        let d = p.as_dvec3() - o;
        let (px, py) = (d.dot(x), d.dot(y));
        (py.atan2(px), d.dot(z), px.hypot(py))
    };
    let all: Vec<_> = loops.iter().flatten().map(|&p| polar(p)).collect();
    let Some(lo) = all.iter().copied().min_by(|a, b| a.1.total_cmp(&b.1)) else {
        return Ok(false);
    };
    let hi = all
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or(lo);
    let r_max = all.iter().map(|p| p.2).fold(0.0, f64::max);
    if hi.1 - lo.1 <= 1e-9 * r_max || r_max <= 0.0 {
        return Ok(false);
    }
    let slope = if radius.is_some() {
        0.0
    } else {
        (hi.2 - lo.2) / (hi.1 - lo.1)
    };
    let radius_at = |h: f64| radius.unwrap_or(lo.2 + slope * (h - lo.1)).max(0.0);
    let apex = (slope != 0.0).then(|| lo.1 - lo.2 / slope);
    let is_tip = |r: f64| radius.is_none() && r <= 1e-5 * r_max;

    let mut edges: Vec<[[f64; 2]; 2]> = Vec::new();
    let mut angles = vec![0.0, TAU];
    for lp in loops.iter().filter(|l| l.len() >= 2) {
        for i in 0..lp.len() {
            let (a, b) = (polar(lp[i]), polar(lp[(i + 1) % lp.len()]));
            if is_tip(a.2) || is_tip(b.2) {
                continue; // generator line to the cone tip: constant angle
            }
            let start = a.0.rem_euclid(TAU);
            let mut da = (b.0 - a.0).rem_euclid(TAU);
            if da > std::f64::consts::PI {
                da -= TAU;
            }
            angles.push(start);
            if da.abs() < 1e-7 {
                continue; // generator (seam) line
            }
            let end = start + da;
            // Split at the 0 / 2π cut of the unrolled strip
            let (cut, shift) = if end > TAU {
                (TAU, -TAU)
            } else if end < 0.0 {
                (0.0, TAU)
            } else {
                edges.push([[start, a.1], [end, b.1]]);
                continue;
            };
            let h_cut = a.1 + (b.1 - a.1) * (cut - start) / da;
            if (cut - start).abs() > 1e-9 {
                edges.push([[start, a.1], [cut, h_cut]]);
            }
            edges.push([[cut + shift, h_cut], [end + shift, b.1]]);
        }
    }
    if edges.is_empty() {
        return Ok(false);
    }
    // Follow the curvature between loop vertices as finely as sampled circles do
    let coarse = sorted_breaks(angles, 1e-6);
    let mut breaks = Vec::with_capacity(coarse.len() + CIRCLE_SEGMENTS);
    for w in coarse.windows(2) {
        let parts = ((w[1] - w[0]) / (TAU / CIRCLE_SEGMENTS as f64) - 1e-3)
            .ceil()
            .max(1.0) as usize;
        breaks.extend((0..parts).map(|k| w[0] + (w[1] - w[0]) * k as f64 / parts as f64));
    }
    breaks.extend(coarse.last());

    let first = (mesh.positions.len(), mesh.indices.len());
    let eps = (hi.1 - lo.1) * 1e-7;
    let at =
        |ang: f64, h: f64| (o + z * h + (x * ang.cos() + y * ang.sin()) * radius_at(h)).as_vec3();
    let normal = |ang: f64| {
        (x * ang.cos() + y * ang.sin() - z * slope)
            .normalize()
            .as_vec3()
    };
    let closed = sweep_trapezoids(edges, &breaks, apex, budget, |t, lo, hi| {
        if hi[0] - lo[0] > eps || hi[1] - lo[1] > eps {
            push_quad(
                mesh,
                [
                    at(t[0], lo[0]),
                    at(t[1], lo[1]),
                    at(t[1], hi[1]),
                    at(t[0], hi[0]),
                ],
                [normal(t[0]), normal(t[1]), normal(t[1]), normal(t[0])],
                !same_sense,
            );
        }
        check_triangle_count(mesh)
    })?;
    if !closed {
        mesh.positions.truncate(first.0);
        mesh.normals.truncate(first.0);
        mesh.indices.truncate(first.1);
    }
    Ok(closed)
}

/// Triangulates a closed 3D polygon (convex or concave) using planar projection + ear-clipping
/// and appends triangles into `mesh`, wound counter-clockwise about the polygon normal.
fn triangulate_polygon_into(
    mesh: &mut TriMesh,
    loop_pts: &[Vec3],
    budget: &WorkBudget,
) -> anyhow::Result<()> {
    let pts = clean_loop(loop_pts);
    if pts.len() < 3 {
        return Ok(());
    }
    // Ear clipping is cubic in the worst case; the sweep is not.
    if pts.len() > 256 && sweep_planar_face_into(mesh, std::slice::from_ref(&pts), budget)? {
        return Ok(());
    }
    budget.spend(pts.len() * pts.len())?;

    let n = newell_normal(&pts);
    let (u_axis, v_axis) = plane_axes(n);
    let origin = pts[0];
    // Unit-sized 2D polygon (CCW, because it is projected along its own normal)
    let scale = 1.0 / f64::from(extent(&pts)).max(f64::MIN_POSITIVE);
    let poly2d: Vec<[f64; 2]> = pts
        .iter()
        .map(|&p| {
            let d = (p - origin).as_dvec3() * scale;
            [d.dot(u_axis.as_dvec3()), d.dot(v_axis.as_dvec3())]
        })
        .collect();

    let base_idx = mesh.positions.len() as u32;
    for &p in &pts {
        mesh.positions.push(p.to_array());
        mesh.normals.push(n.to_array());
    }

    let mut idx_list: Vec<usize> = (0..pts.len()).collect();
    while idx_list.len() > 3 {
        let m = idx_list.len();
        let ear = (0..m).find(|&k| {
            let i_prev = idx_list[(k + m - 1) % m];
            let i_curr = idx_list[k];
            let i_next = idx_list[(k + 1) % m];
            let (a, b, c) = (poly2d[i_prev], poly2d[i_curr], poly2d[i_next]);
            cross2(a, b, c) > 1e-12
                && !idx_list.iter().any(|&other| {
                    other != i_prev
                        && other != i_curr
                        && other != i_next
                        && point_in_tri_2d(poly2d[other], a, b, c)
                })
        });
        let Some(k) = ear else {
            break; // degenerate/collinear rest: fan below
        };
        mesh.indices.push([
            base_idx + idx_list[(k + m - 1) % m] as u32,
            base_idx + idx_list[k] as u32,
            base_idx + idx_list[(k + 1) % m] as u32,
        ]);
        idx_list.remove(k);
    }
    for j in 1..(idx_list.len() - 1) {
        mesh.indices.push([
            base_idx + idx_list[0] as u32,
            base_idx + idx_list[j] as u32,
            base_idx + idx_list[j + 1] as u32,
        ]);
    }
    check_triangle_count(mesh)
}

/// Stitches two closed loops (e.g. top & bottom circles of a cylinder) into lateral quad triangles.
fn stitch_loops_into(mesh: &mut TriMesh, loop_a: &[Vec3], loop_b: &[Vec3]) {
    let a = clean_loop(loop_a);
    let b = clean_loop(loop_b);
    if a.len() < 3 || b.len() < 3 {
        return;
    }
    // Aligning the rings is quadratic; more points than this add nothing visible
    let n = a.len().max(b.len()).min(512);
    let sample_ring = |ring: &[Vec3], count: usize| -> Vec<Vec3> {
        if ring.len() == count {
            return ring.to_vec();
        }
        (0..count)
            .map(|i| {
                let f = i as f32 * ring.len() as f32 / count as f32;
                let k0 = (f.floor() as usize) % ring.len();
                let k1 = (k0 + 1) % ring.len();
                let t = f - f.floor();
                ring[k0].lerp(ring[k1], t)
            })
            .collect()
    };
    let ra = sample_ring(&a, n);
    let mut rb = sample_ring(&b, n);

    // Align rb winding & starting index to minimize total seam twist
    let best_shift = |cand: &[Vec3]| -> (usize, f32) {
        let mut best_s = 0usize;
        let mut best_d = f32::INFINITY;
        for s in 0..n {
            let d: f32 = (0..n)
                .map(|i| ra[i].distance_squared(cand[(i + s) % n]))
                .sum();
            if d < best_d {
                best_d = d;
                best_s = s;
            }
        }
        (best_s, best_d)
    };
    let (s_fwd, d_fwd) = best_shift(&rb);
    let mut rb_rev = rb.clone();
    rb_rev.reverse();
    let (s_rev, d_rev) = best_shift(&rb_rev);
    let shift = if d_rev < d_fwd {
        rb = rb_rev;
        s_rev
    } else {
        s_fwd
    };
    rb.rotate_left(shift);

    let base = mesh.positions.len() as u32;
    for i in 0..n {
        let i_next = (i + 1) % n;
        let p00 = ra[i];
        let p10 = ra[i_next];
        let p11 = rb[i_next];
        let p01 = rb[i];
        let nrm = (p10 - p00).cross(p01 - p00).normalize_or_zero();
        let bidx = base + (i as u32) * 4;
        mesh.positions.extend_from_slice(&[
            p00.to_array(),
            p10.to_array(),
            p11.to_array(),
            p01.to_array(),
        ]);
        mesh.normals.extend_from_slice(&[nrm.to_array(); 4]);
        mesh.indices.push([bidx, bidx + 1, bidx + 2]);
        mesh.indices.push([bidx, bidx + 2, bidx + 3]);
    }
}

// ============================================================================
// ISO 10303-21 STEP (.step / .stp) Parser
// ============================================================================

/// Chords used for a full circle.
const CIRCLE_SEGMENTS: usize = 24;

#[derive(Clone, Debug)]
struct StepEntity {
    kind: String,
    args_raw: String,
}

/// Splits a STEP file into `;`-terminated statements, dropping comments and honouring strings.
fn step_statements(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut seg = 0usize; // start of the pending verbatim slice (always at an ASCII delimiter)
    let mut in_str = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' => in_str = !in_str,
            b';' if !in_str => {
                cur.push_str(&text[seg..i]);
                let stmt = cur.trim();
                if !stmt.is_empty() {
                    out.push(stmt.to_string());
                }
                cur.clear();
                seg = i + 1;
            }
            b'/' if !in_str && bytes.get(i + 1) == Some(&b'*') => {
                cur.push_str(&text[seg..i]);
                let end = text[i + 2..].find("*/").map_or(text.len(), |k| i + 4 + k);
                i = end;
                seg = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// Splits top-level comma-separated STEP arguments respecting parentheses and single-quoted strings.
fn split_step_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'\'' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth -= 1,
            b',' if !in_str && depth == 0 => {
                out.push(s[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = s[start..].trim();
    if !last.is_empty() {
        out.push(last.to_string());
    }
    out
}

/// Splits the body of a complex instance `(A(..) B(..) C())` into `(name, arguments)` pairs.
fn split_complex_parts(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let (mut name_start, mut open) = (0usize, 0usize);
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'\'' => in_str = !in_str,
            b'(' if !in_str => {
                if depth == 0 {
                    open = i;
                }
                depth += 1;
            }
            b')' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    out.push((
                        s[name_start..open].trim().to_ascii_uppercase(),
                        s[open + 1..i].trim().to_string(),
                    ));
                    name_start = i + 1;
                } else if depth < 0 {
                    break;
                }
            }
            _ => {}
        }
    }
    out
}

/// Decodes a STEP string literal including the ISO 10303-21 escapes (`\X2\`, `\X4\`, `\X\`, `\S\`).
fn unquote_step(s: &str) -> String {
    let t = s.trim();
    let inner = t
        .strip_prefix('\'')
        .and_then(|x| x.strip_suffix('\''))
        .unwrap_or(t);
    // Long strings may be wrapped across lines; the line breaks are not part of the value
    let raw: String = inner
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .replace("''", "'");
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw.as_str();
    while let Some(pos) = rest.find('\\') {
        out.push_str(&rest[..pos]);
        let esc = &rest[pos..];
        let decoded = decode_step_escape(esc);
        let (text, used) = decoded.unwrap_or_else(|| ("\\".into(), 1));
        out.push_str(&text);
        rest = &esc[used..];
    }
    out.push_str(rest);
    out
}

/// Decodes one escape at the start of `esc`; returns the text and the number of bytes consumed.
fn decode_step_escape(esc: &str) -> Option<(String, usize)> {
    let hex_run = |digits: usize| -> Option<(String, usize)> {
        let body = &esc[4..];
        let end = body.find("\\X0\\")?;
        let hex = &body[..end];
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) || !hex.len().is_multiple_of(digits) {
            return None;
        }
        let units = (0..hex.len())
            .step_by(digits)
            .map(|i| u32::from_str_radix(&hex[i..i + digits], 16).unwrap_or(0xFFFD));
        let text = if digits == 4 {
            String::from_utf16_lossy(&units.map(|u| u as u16).collect::<Vec<_>>())
        } else {
            units
                .map(|u| char::from_u32(u).unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect()
        };
        Some((text, 4 + end + 4))
    };
    if esc.starts_with("\\\\") {
        return Some(("\\".into(), 2));
    }
    if esc.starts_with("\\X2\\") {
        return hex_run(4);
    }
    if esc.starts_with("\\X4\\") {
        return hex_run(8);
    }
    if let Some(body) = esc.strip_prefix("\\X\\") {
        let code = u8::from_str_radix(body.get(..2)?, 16).ok()?;
        return Some((char::from(code).to_string(), 5));
    }
    if let Some(body) = esc.strip_prefix("\\S\\") {
        let c = body.chars().next().filter(char::is_ascii)?;
        return Some((char::from(c as u8 | 0x80).to_string(), 4));
    }
    None
}

fn parse_step_ref(s: &str) -> Option<u64> {
    s.trim().strip_prefix('#')?.trim().parse::<u64>().ok()
}

fn strip_step_parens(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(t)
}

fn parse_step_ref_list(s: &str) -> Vec<u64> {
    split_step_args(strip_step_parens(s))
        .into_iter()
        .filter_map(|tok| parse_step_ref(&tok))
        .collect()
}

fn parse_step_f64_list(s: &str) -> Option<Vec<f64>> {
    split_step_args(strip_step_parens(s))
        .iter()
        .map(|v| v.parse::<f64>().ok().filter(|v| v.is_finite()))
        .collect()
}

fn parse_step_f32_tuple(s: &str) -> Option<Vec3> {
    let vals: Vec<f32> = split_step_args(strip_step_parens(s))
        .iter()
        .map(|v| parse_coord(v))
        .collect::<Option<_>>()?;
    match vals[..] {
        [x, y, z, ..] => Some(Vec3::new(x, y, z)),
        [x, y] => Some(Vec3::new(x, y, 0.0)),
        _ => None,
    }
}

fn parse_step_bool(s: &str) -> bool {
    !s.trim().eq_ignore_ascii_case(".F.")
}

/// Non-zero B-spline basis functions at `u`: returns the knot span and `degree + 1` values
/// (Piegl & Tiller A2.1/A2.2, O(degree²)). `knots` must hold `n_ctrl + degree + 1` sorted values.
fn bspline_basis(n_ctrl: usize, degree: usize, u: f64, knots: &[f64]) -> (usize, Vec<f64>) {
    let u = u.clamp(knots[degree], knots[n_ctrl]);
    let mut span = knots.partition_point(|&k| k <= u).clamp(degree + 1, n_ctrl) - 1;
    while span > degree && knots[span] >= knots[span + 1] {
        span -= 1;
    }
    let mut basis = vec![0.0; degree + 1];
    basis[0] = 1.0;
    for j in 1..=degree {
        let mut saved = 0.0;
        for r in 0..j {
            let right = knots[span + r + 1] - u;
            let left = u - knots[span + 1 + r - j];
            let den = right + left;
            let term = if den.abs() > 0.0 { basis[r] / den } else { 0.0 };
            basis[r] = saved + right * term;
            saved = left * term;
        }
        basis[j] = saved;
    }
    (span, basis)
}

/// Highest B-spline degree accepted; CAD kernels stay at or below 25.
const MAX_BSPLINE_DEGREE: usize = 32;

fn valid_knots(knots: &[f64], n_ctrl: usize, degree: usize) -> bool {
    (1..=MAX_BSPLINE_DEGREE).contains(&degree)
        && n_ctrl > degree
        && knots.len() == n_ctrl + degree + 1
        && knots.windows(2).all(|w| w[0] <= w[1])
        && knots[degree] < knots[n_ctrl]
}

/// Samples a (rational) B-spline curve over its whole parameter range.
fn sample_bspline_curve(
    ctrl: &[Vec3],
    degree: usize,
    knots: Option<Vec<f64>>,
    weights: Option<Vec<f64>>,
) -> Option<Vec<Vec3>> {
    let n = ctrl.len();
    if degree == 0 || degree > MAX_BSPLINE_DEGREE || n <= degree {
        return None;
    }
    // Quasi-uniform / Bézier curves carry no explicit knots
    let knots = knots.unwrap_or_else(|| {
        (0..n + degree + 1)
            .map(|i| i.clamp(degree, n) as f64 - degree as f64)
            .collect()
    });
    if !valid_knots(&knots, n, degree) || weights.as_ref().is_some_and(|w| w.len() != n) {
        return None;
    }
    let samples = if degree == 1 {
        n - 1
    } else {
        (4 * n).clamp(8, 64.max(2 * n))
    };
    let (u0, u1) = (knots[degree], knots[n]);
    let mut out = Vec::with_capacity(samples + 1);
    for k in 0..=samples {
        let u = if degree == 1 {
            knots[k + 1]
        } else {
            u0 + (u1 - u0) * k as f64 / samples as f64
        };
        let (span, basis) = bspline_basis(n, degree, u, &knots);
        let mut num = glam::DVec3::ZERO;
        let mut den = 0.0;
        for (j, b) in basis.iter().enumerate() {
            let idx = span - degree + j;
            let w = b * weights.as_ref().map_or(1.0, |w| w[idx]);
            num += ctrl[idx].as_dvec3() * w;
            den += w;
        }
        if den.abs() < 1e-12 {
            return None;
        }
        out.push((num / den).as_vec3());
    }
    Some(out)
}

struct StepDoc {
    entities: HashMap<u64, StepEntity>,
    points: HashMap<u64, Vec3>,
    vertices: HashMap<u64, Vec3>,
    placements: HashMap<u64, (Vec3, Vec3, Vec3)>, // (origin, z_axis, x_axis)
    budget: WorkBudget,
}

impl StepDoc {
    fn parse(text: &str) -> Self {
        // Instances (`#id = ...`) only occur in DATA sections, however many there are.
        let stmts = step_statements(text);
        let mut entities = HashMap::with_capacity(stmts.len());
        for stmt in stmts {
            let Some(rest) = stmt.strip_prefix('#') else {
                continue;
            };
            let Some(eq_idx) = rest.find('=') else {
                continue;
            };
            let Ok(id) = rest[..eq_idx].trim().parse::<u64>() else {
                continue;
            };
            let rhs = rest[eq_idx + 1..].trim();
            // Handle normal `ENTITY_TYPE(args)` and complex `(ENTITY_A(...) ENTITY_B(...))`
            if let Some(open) = rhs.find('(') {
                let kind = rhs[..open].trim().to_ascii_uppercase();
                let close = rhs.rfind(')').unwrap_or(rhs.len());
                let args_raw = if close > open {
                    rhs[open + 1..close].trim().to_string()
                } else {
                    String::new()
                };
                entities.insert(id, StepEntity { kind, args_raw });
            }
        }

        let mut points = HashMap::new();
        let mut directions = HashMap::new();
        for (&id, ent) in &entities {
            if ent.kind == "CARTESIAN_POINT" {
                let args = split_step_args(&ent.args_raw);
                if args.len() >= 2 {
                    if let Some(v) = parse_step_f32_tuple(&args[1]) {
                        points.insert(id, v);
                    }
                }
            } else if ent.kind == "DIRECTION" {
                let args = split_step_args(&ent.args_raw);
                if args.len() >= 2 {
                    if let Some(v) = parse_step_f32_tuple(&args[1]) {
                        let n = v.normalize_or_zero();
                        directions.insert(id, if n.length_squared() > 0.0 { n } else { Vec3::Z });
                    }
                }
            }
        }

        let mut vertices = HashMap::new();
        for (&id, ent) in &entities {
            if ent.kind == "VERTEX_POINT" {
                let args = split_step_args(&ent.args_raw);
                if args.len() >= 2 {
                    if let Some(pt_id) = parse_step_ref(&args[1]) {
                        if let Some(&pt) = points.get(&pt_id) {
                            vertices.insert(id, pt);
                        }
                    }
                }
            }
        }

        let mut placements = HashMap::new();
        for (&id, ent) in &entities {
            if ent.kind == "AXIS2_PLACEMENT_3D" {
                let args = split_step_args(&ent.args_raw);
                if args.len() >= 2 {
                    let origin = parse_step_ref(&args[1])
                        .and_then(|pid| points.get(&pid).copied())
                        .unwrap_or(Vec3::ZERO);
                    let z_axis = args
                        .get(2)
                        .and_then(|s| parse_step_ref(s))
                        .and_then(|did| directions.get(&did).copied())
                        .unwrap_or(Vec3::Z);
                    let raw_x = args
                        .get(3)
                        .and_then(|s| parse_step_ref(s))
                        .and_then(|did| directions.get(&did).copied())
                        .unwrap_or(Vec3::X);
                    // Any perpendicular will do when the reference direction is missing/parallel
                    let x_axis = (raw_x - z_axis * raw_x.dot(z_axis))
                        .try_normalize()
                        .unwrap_or_else(|| z_axis.any_orthonormal_vector());
                    placements.insert(id, (origin, z_axis, x_axis));
                }
            }
        }

        Self {
            entities,
            points,
            vertices,
            placements,
            budget: WorkBudget::for_text(text),
        }
    }

    /// Arguments of entity `id`, charged to the work budget because entities are re-read on
    /// every reference.
    fn args(&self, ent: &StepEntity) -> anyhow::Result<Vec<String>> {
        self.budget.spend(ent.args_raw.len() + 16)?;
        Ok(split_step_args(&ent.args_raw))
    }

    /// Metres per length unit of the unit entity `id` (`None` for angles, solid angles, ...).
    fn metres_per_unit(&self, id: u64, depth: usize) -> Option<f64> {
        if depth > 4 {
            return None;
        }
        let ent = self.entities.get(&id)?;
        let parts = if ent.kind.is_empty() {
            split_complex_parts(&ent.args_raw)
        } else {
            vec![(ent.kind.clone(), ent.args_raw.clone())]
        };
        let part = |name: &str| parts.iter().find(|p| p.0 == name).map(|p| &p.1);
        if let Some(raw) = part("CONVERSION_BASED_UNIT") {
            let args = split_step_args(raw);
            let from_definition = || {
                let def = self.entities.get(&parse_step_ref(args.last()?)?)?;
                let def_args = split_step_args(&def.args_raw);
                let measure = def_args.first()?;
                let value = measure
                    .rsplit_once('(')
                    .map_or(measure.as_str(), |(_, v)| v)
                    .trim_end_matches(')');
                let base = self.metres_per_unit(parse_step_ref(def_args.get(1)?)?, depth + 1)?;
                Some(value.trim().parse::<f64>().ok()? * base)
            };
            let by_name = || match unquote_step(args.first()?).to_ascii_uppercase().as_str() {
                "INCH" | "INCHES" => Some(0.0254),
                "FOOT" | "FEET" => Some(0.3048),
                _ => None,
            };
            return from_definition()
                .or_else(by_name)
                .filter(|v| v.is_finite() && *v > 0.0);
        }
        let args = split_step_args(part("SI_UNIT")?);
        let (name, prefix) = (args.last()?, args.len().checked_sub(2).map(|i| &args[i]));
        if !name.eq_ignore_ascii_case(".METRE.") {
            return None;
        }
        match prefix
            .map_or("$", |p| p.as_str())
            .to_ascii_uppercase()
            .as_str()
        {
            ".NANO." => Some(1e-9),
            ".MICRO." => Some(1e-6),
            ".MILLI." => Some(1e-3),
            ".CENTI." => Some(1e-2),
            ".DECI." => Some(1e-1),
            ".KILO." => Some(1e3),
            "$" | "*" => Some(1.0),
            _ => None,
        }
    }

    fn detect_unit(&self) -> Option<f64> {
        let mut ids: Vec<u64> = self.entities.keys().copied().collect();
        ids.sort_unstable();
        // The unit in force is the one assigned to the geometric context ...
        let assigned = ids.iter().find_map(|id| {
            let ent = &self.entities[id];
            let refs = if ent.kind == "GLOBAL_UNIT_ASSIGNED_CONTEXT" {
                ent.args_raw.clone()
            } else if ent.kind.is_empty() && ent.args_raw.contains("GLOBAL_UNIT_ASSIGNED_CONTEXT") {
                split_complex_parts(&ent.args_raw)
                    .into_iter()
                    .find(|p| p.0 == "GLOBAL_UNIT_ASSIGNED_CONTEXT")?
                    .1
            } else {
                return None;
            };
            split_step_args(&refs)
                .iter()
                .flat_map(|a| parse_step_ref_list(a))
                .find_map(|u| self.metres_per_unit(u, 0))
        });
        // ... otherwise a customary (converted) unit wins over the SI unit it is derived from
        let first_of = |name: &str| {
            ids.iter()
                .filter(|id| {
                    let ent = &self.entities[*id];
                    ent.kind == name || (ent.kind.is_empty() && ent.args_raw.contains(name))
                })
                .find_map(|id| self.metres_per_unit(*id, 0))
        };
        assigned
            .or_else(|| first_of("CONVERSION_BASED_UNIT"))
            .or_else(|| first_of("SI_UNIT"))
    }

    /// Samples curve `curve_id` from `p_start` to `p_end`; `None` means a straight segment.
    fn sample_curve(
        &self,
        curve_id: u64,
        p_start: Vec3,
        p_end: Vec3,
        same_sense: bool,
        depth: usize,
    ) -> anyhow::Result<Option<Vec<Vec3>>> {
        let Some(ent) = self.entities.get(&curve_id).filter(|_| depth < 8) else {
            return Ok(None);
        };
        let args = self.args(ent)?;
        let forward = |mut pts: Vec<Vec3>| {
            if !same_sense {
                pts.reverse();
            }
            pts
        };
        let mut pts = match ent.kind.as_str() {
            // The 3D curve is wrapped together with its parameter-space twins
            "SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" | "BOUNDED_SURFACE_CURVE" => {
                let Some(basis) = args.get(1).and_then(|s| parse_step_ref(s)) else {
                    return Ok(None);
                };
                return self.sample_curve(basis, p_start, p_end, same_sense, depth + 1);
            }
            "TRIMMED_CURVE" => {
                let Some(basis) = args.get(1).and_then(|s| parse_step_ref(s)) else {
                    return Ok(None);
                };
                let sense = args.get(4).is_none_or(|s| parse_step_bool(s));
                return self.sample_curve(basis, p_start, p_end, same_sense == sense, depth + 1);
            }
            "CIRCLE" | "ELLIPSE" => {
                let axis = args
                    .get(1)
                    .and_then(|s| parse_step_ref(s))
                    .and_then(|id| self.placements.get(&id));
                let a = args.get(2).and_then(|s| parse_coord(s));
                let b = if ent.kind == "CIRCLE" {
                    a
                } else {
                    args.get(3).and_then(|s| parse_coord(s))
                };
                let (Some(&(origin, z_ax, x_ax)), Some(a), Some(b)) = (axis, a, b) else {
                    return Ok(None);
                };
                if a <= 0.0 || b <= 0.0 {
                    return Ok(None);
                }
                sample_ellipse(
                    origin,
                    x_ax,
                    z_ax.cross(x_ax),
                    [a, b],
                    p_start,
                    p_end,
                    same_sense,
                )
            }
            "POLYLINE" => {
                let ids = args
                    .get(1)
                    .map(|s| parse_step_ref_list(s))
                    .unwrap_or_default();
                forward(
                    ids.iter()
                        .filter_map(|p| self.points.get(p).copied())
                        .collect(),
                )
            }
            _ => match self.sample_bspline_entity(ent, &args)? {
                Some(pts) => {
                    // An edge may use only part of its curve: cut at the samples next to its ends
                    let pts = forward(pts);
                    let nearest = |p: Vec3| {
                        (0..pts.len()).min_by(|&i, &j| {
                            pts[i]
                                .distance_squared(p)
                                .total_cmp(&pts[j].distance_squared(p))
                        })
                    };
                    match (nearest(p_start), nearest(p_end)) {
                        (Some(i), Some(j)) if i < j => pts[i..=j].to_vec(),
                        _ => pts,
                    }
                }
                None => return Ok(None),
            },
        };
        if pts.len() < 2 {
            return Ok(None);
        }
        // Neighbouring edges share these vertices exactly
        let last = pts.len() - 1;
        pts[0] = p_start;
        pts[last] = p_end;
        Ok(Some(pts))
    }

    fn sample_bspline_entity(
        &self,
        ent: &StepEntity,
        args: &[String],
    ) -> anyhow::Result<Option<Vec<Vec3>>> {
        let (degree, ctrl, mults, knots, weights);
        if ent.kind.is_empty() {
            let parts = split_complex_parts(&ent.args_raw);
            let part = |name: &str| {
                parts
                    .iter()
                    .find(|p| p.0 == name)
                    .map(|p| split_step_args(&p.1))
            };
            let Some(base) = part("B_SPLINE_CURVE") else {
                return Ok(None);
            };
            let with_knots = part("B_SPLINE_CURVE_WITH_KNOTS").unwrap_or_default();
            degree = base.first().cloned();
            ctrl = base.get(1).cloned();
            mults = with_knots.first().cloned();
            knots = with_knots.get(1).cloned();
            weights = part("RATIONAL_B_SPLINE_CURVE").and_then(|w| w.first().cloned());
        } else if matches!(
            ent.kind.as_str(),
            "B_SPLINE_CURVE_WITH_KNOTS" | "B_SPLINE_CURVE" | "BEZIER_CURVE" | "QUASI_UNIFORM_CURVE"
        ) {
            degree = args.get(1).cloned();
            ctrl = args.get(2).cloned();
            mults = args.get(6).cloned();
            knots = args.get(7).cloned();
            weights = None;
        } else {
            return Ok(None);
        }
        let Some(ctrl) = ctrl else {
            return Ok(None);
        };
        let ctrl: Vec<Vec3> = parse_step_ref_list(&ctrl)
            .iter()
            .filter_map(|id| self.points.get(id).copied())
            .collect();
        self.budget.spend(256 * ctrl.len())?;
        let expanded = match (mults, knots) {
            (Some(m), Some(k)) => {
                let m: Vec<usize> = split_step_args(strip_step_parens(&m))
                    .iter()
                    .filter_map(|v| v.parse().ok())
                    .collect();
                let k = parse_step_f64_list(&k).unwrap_or_default();
                // Bounds the expansion below: a knot vector is never longer than this
                let limit = ctrl.len() + MAX_BSPLINE_DEGREE + 1;
                let total = m.iter().try_fold(0usize, |a, &v| a.checked_add(v));
                (m.len() == k.len() && total.is_some_and(|n| n <= limit)).then(|| {
                    k.iter()
                        .zip(&m)
                        .flat_map(|(&k, &m)| std::iter::repeat_n(k, m))
                        .collect()
                })
            }
            _ => None,
        };
        let degree = degree.and_then(|d| d.trim().parse().ok()).unwrap_or(0);
        let weights = weights.and_then(|w| parse_step_f64_list(&w));
        // Unusable definition: the control polygon is still a better outline than a chord
        Ok(sample_bspline_curve(&ctrl, degree, expanded, weights)
            .or((ctrl.len() >= 2).then_some(ctrl)))
    }

    /// Evaluates an `EDGE_CURVE` into an ordered polyline from start to end.
    fn sample_edge_curve(
        &self,
        edge_id: u64,
        same_sense_override: bool,
    ) -> anyhow::Result<Vec<Vec3>> {
        let Some(ent) = self
            .entities
            .get(&edge_id)
            .filter(|e| e.kind == "EDGE_CURVE")
        else {
            return Ok(Vec::new());
        };
        let args = self.args(ent)?;
        let vertex = |i: usize| {
            args.get(i)
                .and_then(|s| parse_step_ref(s))
                .and_then(|v| self.vertices.get(&v).copied())
        };
        let (Some(p_start), Some(p_end)) = (vertex(1), vertex(2)) else {
            return Ok(Vec::new());
        };
        let edge_same_sense = args.get(4).is_none_or(|s| parse_step_bool(s));
        let curve = match args.get(3).and_then(|s| parse_step_ref(s)) {
            Some(cid) => self.sample_curve(cid, p_start, p_end, edge_same_sense, 0)?,
            None => None,
        };
        let mut pts = curve.unwrap_or_else(|| vec![p_start, p_end]);
        if !same_sense_override {
            pts.reverse();
        }
        Ok(pts)
    }

    fn extract_loop(&self, loop_id: u64) -> anyhow::Result<Vec<Vec3>> {
        let Some(ent) = self.entities.get(&loop_id) else {
            return Ok(Vec::new());
        };
        let args = self.args(ent)?;
        let Some(members) = args.get(1) else {
            return Ok(Vec::new());
        };
        match ent.kind.as_str() {
            "POLY_LOOP" => Ok(clean_loop(
                &parse_step_ref_list(members)
                    .into_iter()
                    .filter_map(|pid| self.points.get(&pid).copied())
                    .collect::<Vec<_>>(),
            )),
            "VERTEX_LOOP" => Ok(parse_step_ref(members)
                .and_then(|v| self.vertices.get(&v).copied())
                .into_iter()
                .collect()),
            "EDGE_LOOP" => {
                let mut loop_pts = Vec::new();
                for oe_id in parse_step_ref_list(members) {
                    let Some(oe) = self
                        .entities
                        .get(&oe_id)
                        .filter(|e| e.kind == "ORIENTED_EDGE")
                    else {
                        continue;
                    };
                    let oargs = self.args(oe)?;
                    let Some(ec_id) = oargs.get(3).and_then(|s| parse_step_ref(s)) else {
                        continue;
                    };
                    let orient = oargs.get(4).is_none_or(|s| parse_step_bool(s));
                    loop_pts.extend(self.sample_edge_curve(ec_id, orient)?);
                }
                self.budget.spend(8 * loop_pts.len())?;
                Ok(clean_loop(&loop_pts))
            }
            _ => Ok(Vec::new()),
        }
    }

    fn tessellate_advanced_face(&self, face_id: u64, mesh: &mut TriMesh) -> anyhow::Result<()> {
        let Some(ent) = self.entities.get(&face_id) else {
            return Ok(());
        };
        if !matches!(ent.kind.as_str(), "ADVANCED_FACE" | "FACE_SURFACE" | "FACE") {
            return Ok(());
        }
        let args = self.args(ent)?;
        let Some(bounds) = args.get(1) else {
            return Ok(());
        };
        let surface = args
            .get(2)
            .and_then(|s| parse_step_ref(s))
            .and_then(|sid| self.entities.get(&sid));
        let surf_kind = surface.map(|se| se.kind.as_str()).unwrap_or("");
        let same_sense = args.get(3).is_none_or(|s| parse_step_bool(s));

        let mut outer_loops: Vec<Vec<Vec3>> = Vec::new();
        let mut all_loops: Vec<Vec<Vec3>> = Vec::new();
        for bid in parse_step_ref_list(bounds) {
            let Some(bent) = self.entities.get(&bid) else {
                continue;
            };
            let bargs = self.args(bent)?;
            let Some(lid) = bargs.get(1).and_then(|s| parse_step_ref(s)) else {
                continue;
            };
            let mut lpts = self.extract_loop(lid)?;
            if !bargs.get(2).is_none_or(|s| parse_step_bool(s)) {
                lpts.reverse();
            }
            if bent.kind == "FACE_OUTER_BOUND" && lpts.len() >= 3 {
                outer_loops.push(lpts.clone());
            }
            all_loops.push(lpts);
        }

        if surf_kind == "CYLINDRICAL_SURFACE" || surf_kind == "CONICAL_SURFACE" {
            let sargs = surface
                .map(|s| self.args(s))
                .transpose()?
                .unwrap_or_default();
            let axis = sargs
                .get(1)
                .and_then(|s| parse_step_ref(s))
                .and_then(|id| self.placements.get(&id).copied());
            let radius = if surf_kind == "CONICAL_SURFACE" {
                None
            } else {
                let r = sargs.get(2).and_then(|s| parse_coord(s));
                Some(r.map_or(0.0, f64::from))
            };
            if let Some(axis) = axis.filter(|_| radius.is_none_or(|r| r > 0.0)) {
                if sweep_revolved_face_into(
                    mesh,
                    &all_loops,
                    axis,
                    radius,
                    same_sense,
                    &self.budget,
                )? {
                    return Ok(());
                }
            }
            all_loops.retain(|l| l.len() >= 3);
            if all_loops.len() >= 2 {
                stitch_loops_into(mesh, &all_loops[0], &all_loops[1]);
                return check_triangle_count(mesh);
            }
        }
        all_loops.retain(|l| l.len() >= 3);

        // Loops run counter-clockwise about the *face* normal (ISO 10303-42 face_bound), which
        // already accounts for `same_sense`; no further flip is needed.
        if matches!(surf_kind, "PLANE" | "")
            && all_loops.len() >= 2
            && outer_loops.len() <= 1
            && sweep_planar_face_into(mesh, &all_loops, &self.budget)?
        {
            return Ok(());
        }
        if !outer_loops.is_empty() {
            for lp in &outer_loops {
                triangulate_polygon_into(mesh, lp, &self.budget)?;
            }
        } else if let Some(first) = all_loops.first() {
            triangulate_polygon_into(mesh, first, &self.budget)?;
        }
        Ok(())
    }

    /// Appends all faces of a shell. An `ORIENTED_CLOSED_SHELL` with orientation `.F.` (the wall
    /// of a cavity) is appended inside out.
    fn tessellate_shell(&self, shell_id: u64, mesh: &mut TriMesh) -> anyhow::Result<()> {
        let Some(mut ent) = self.entities.get(&shell_id) else {
            return Ok(());
        };
        let mut args = self.args(ent)?;
        let mut flip = false;
        if ent.kind == "ORIENTED_CLOSED_SHELL" {
            flip = !args.get(3).is_none_or(|s| parse_step_bool(s));
            let Some(inner) = args
                .get(2)
                .and_then(|s| parse_step_ref(s))
                .and_then(|id| self.entities.get(&id))
            else {
                return Ok(());
            };
            ent = inner;
            args = self.args(ent)?;
        }
        let Some(faces) = args.get(1) else {
            return Ok(());
        };
        let first = mesh.indices.len();
        for fid in parse_step_ref_list(faces) {
            self.tessellate_advanced_face(fid, mesh)?;
        }
        if flip {
            mesh.indices[first..].iter_mut().for_each(|t| t.swap(1, 2));
        }
        Ok(())
    }

    /// Shell id an `ORIENTED_CLOSED_SHELL` refers to, or `id` itself.
    fn base_shell(&self, id: u64) -> u64 {
        self.entities
            .get(&id)
            .filter(|e| e.kind == "ORIENTED_CLOSED_SHELL")
            .and_then(|e| parse_step_ref(split_step_args(&e.args_raw).get(2)?))
            .unwrap_or(id)
    }
}

/// Samples an ellipse (semi-axes `a`, `b` along `x_ax`, `y_ax`) from `p_start` to `p_end`,
/// counter-clockwise if `same_sense`; coinciding ends mean the full ellipse.
fn sample_ellipse(
    origin: Vec3,
    x_ax: Vec3,
    y_ax: Vec3,
    [a, b]: [f32; 2],
    p_start: Vec3,
    p_end: Vec3,
    same_sense: bool,
) -> Vec<Vec3> {
    use std::f32::consts::TAU;
    let param = |p: Vec3| {
        let v = p - origin;
        (v.dot(y_ax) / b).atan2(v.dot(x_ax) / a)
    };
    let a0 = param(p_start);
    let full = p_start.distance(p_end) <= a.max(b) * 1e-4;
    let ccw = if full {
        TAU
    } else {
        (param(p_end) - a0).rem_euclid(TAU)
    };
    let da = match (same_sense, full) {
        (true, _) => ccw,
        (false, true) => -TAU,
        (false, false) => ccw - TAU,
    };
    let segs = ((da.abs() / TAU) * CIRCLE_SEGMENTS as f32 - 1e-3)
        .ceil()
        .clamp(4.0, CIRCLE_SEGMENTS as f32) as usize;
    (0..=segs)
        .map(|k| {
            let ang = a0 + da * (k as f32) / (segs as f32);
            origin + x_ax * (a * ang.cos()) + y_ax * (b * ang.sin())
        })
        .collect()
}

/// Maps a file unit to a [`CadLengthUnit`]; units without a variant of their own are converted to
/// millimetres by scaling the geometry.
fn apply_length_unit(
    metres_per_unit: Option<f64>,
    solids: &mut [ImportedCadSolid],
) -> anyhow::Result<Option<CadLengthUnit>> {
    let Some(mpu) = metres_per_unit else {
        return Ok(None);
    };
    for (unit, m) in [
        (CadLengthUnit::Millimeters, 1e-3),
        (CadLengthUnit::Meters, 1.0),
        (CadLengthUnit::Inches, 0.0254),
    ] {
        if (mpu / m - 1.0).abs() < 1e-4 {
            return Ok(Some(unit));
        }
    }
    let k = (mpu / 1e-3) as f32;
    for v in solids
        .iter_mut()
        .flat_map(|s| s.mesh.positions.iter_mut().flatten())
    {
        *v *= k;
        if !v.is_finite() {
            anyhow::bail!("CAD 좌표가 표현 범위를 벗어났습니다");
        }
    }
    Ok(Some(CadLengthUnit::Millimeters))
}

/// Parses an ISO 10303-21 STEP (`.step`/`.stp`) file into one or more named 3D solid meshes.
pub fn parse_step(text: &str) -> anyhow::Result<ParsedCadAssembly> {
    if !text.contains("ISO-10303-21") && !text.contains("DATA;") {
        anyhow::bail!("유효한 ISO-10303-21 STEP 파일 헤더를 찾을 수 없습니다");
    }
    let doc = StepDoc::parse(text);
    let entity_count = doc.entities.len();

    let mut solids: Vec<ImportedCadSolid> = Vec::new();
    let mut total_triangles = 0usize;
    let mut push_solid = |solids: &mut Vec<ImportedCadSolid>, name: String, mut mesh: TriMesh| {
        if mesh.indices.is_empty() {
            return Ok(());
        }
        total_triangles += mesh.indices.len();
        if total_triangles > MAX_CAD_TRIANGLES {
            anyhow::bail!("CAD 형상의 삼각형 수가 한도({MAX_CAD_TRIANGLES})를 초과합니다");
        }
        mesh.recompute_normals();
        solids.push(ImportedCadSolid { name, mesh });
        Ok(())
    };
    let name_or = |raw: Option<&String>, fallback: String| {
        let name = raw.map(|s| unquote_step(s)).unwrap_or_default();
        if name.trim().is_empty() || name == "NONE" || name == "$" {
            fallback
        } else {
            name
        }
    };
    let ids_of = |kinds: &[&str]| {
        let mut ids: Vec<u64> = doc
            .entities
            .iter()
            .filter(|(_, e)| kinds.contains(&e.kind.as_str()))
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable();
        ids
    };
    let mut visited_shells: HashSet<u64> = HashSet::new();

    // 1. Extract named solids first (including the cavities of BREP_WITH_VOIDS)
    let breps = ids_of(&["MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP"]);
    for (idx, bid) in breps.into_iter().enumerate() {
        let args = doc.args(&doc.entities[&bid])?;
        let name = name_or(args.first(), format!("STEP_Solid_{}", idx + 1));
        let mut mesh = TriMesh::new();
        let outer = args.get(1).and_then(|s| parse_step_ref(s));
        let voids = args.get(2).map(|s| parse_step_ref_list(s));
        for shell_id in outer.into_iter().chain(voids.into_iter().flatten()) {
            visited_shells.insert(doc.base_shell(shell_id));
            doc.tessellate_shell(shell_id, &mut mesh)?;
        }
        push_solid(&mut solids, name, mesh)?;
    }

    // 2. Remaining CLOSED_SHELL / OPEN_SHELL not bound to a solid
    let shells = ids_of(&["CLOSED_SHELL", "OPEN_SHELL"])
        .into_iter()
        .filter(|id| !visited_shells.contains(id));
    for (idx, sid) in shells.enumerate() {
        let args = doc.args(&doc.entities[&sid])?;
        let name = name_or(args.first(), format!("STEP_Shell_{}", idx + 1));
        let mut mesh = TriMesh::new();
        doc.tessellate_shell(sid, &mut mesh)?;
        push_solid(&mut solids, name, mesh)?;
    }

    // 3. Fallback: standalone ADVANCED_FACEs
    if solids.is_empty() {
        let mut mesh = TriMesh::new();
        for fid in ids_of(&["ADVANCED_FACE", "FACE_SURFACE"]) {
            doc.tessellate_advanced_face(fid, &mut mesh)?;
        }
        push_solid(&mut solids, "STEP_Part".into(), mesh)?;
    }

    // 4. Last-resort bounding box from CARTESIAN_POINT cloud if exotic freeform entities had no polygon loops
    if solids.is_empty() && doc.points.len() >= 4 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in doc.points.values() {
            mn = mn.min(p);
            mx = mx.max(p);
        }
        if (mx - mn).length() > 1e-6 {
            solids.push(ImportedCadSolid {
                name: "STEP_BoundingSolid".into(),
                mesh: TriMesh::box_solid(mn.to_array(), mx.to_array()),
            });
        }
    }

    if solids.is_empty() {
        anyhow::bail!("STEP 파일에서 테셀레이션 가능한 3D 형상을 찾지 못했습니다");
    }
    let detected_unit = apply_length_unit(doc.detect_unit(), &mut solids)?;

    Ok(ParsedCadAssembly {
        format: CadFormat::Step,
        detected_unit,
        solids,
        entity_count,
    })
}

// ============================================================================
// IGES (.iges / .igs) Parser (80-Column Fixed Record Format)
// ============================================================================

#[derive(Clone, Debug)]
struct IgesDirEntry {
    entity_type: u32,
    form: i32,
    param_data_ptr: usize,
    param_line_count: usize,
    label: String,
}

/// Splits one free-format IGES record into fields. Hollerith strings (`5HA,B;C`) are taken by
/// length, so delimiters inside them do not count; their text is returned without the prefix.
fn split_iges_record(s: &str, param_delim: char, record_delim: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut field = String::new();
    let mut chars = s.chars();
    let mut hollerith = false;
    while let Some(c) = chars.next() {
        if c == param_delim || c == record_delim {
            let done = std::mem::take(&mut field);
            out.push(if hollerith {
                done
            } else {
                done.trim().to_string()
            });
            hollerith = false;
            if c == record_delim {
                return out;
            }
        } else if c == 'H' && !hollerith {
            match field.trim().parse::<usize>() {
                Ok(n) => {
                    field = chars.by_ref().take(n).collect();
                    hollerith = true;
                }
                Err(_) => field.push(c),
            }
        } else if !hollerith {
            field.push(c);
        }
    }
    if hollerith || !field.trim().is_empty() {
        out.push(field.trim().to_string());
    }
    out
}

/// Reads the two delimiters at the start of the Global section (`1H,,1H;,` or defaults).
fn iges_delimiters(global: &str) -> (char, char) {
    let mut rest = global.trim_start();
    let mut next = |default: char, sep: Option<char>| {
        let Some(after) = rest.strip_prefix("1H") else {
            // Omitted: only the separator is present
            rest = sep
                .or(Some(default))
                .and_then(|s| rest.strip_prefix(s))
                .unwrap_or(rest);
            return default;
        };
        let mut chars = after.chars();
        let delim = chars.next().unwrap_or(default);
        rest = chars.as_str().trim_start();
        rest = rest.strip_prefix(sep.unwrap_or(delim)).unwrap_or(rest);
        delim
    };
    let param = next(',', None);
    let record = next(';', Some(param));
    if param == record || param.is_ascii_alphanumeric() || record.is_ascii_alphanumeric() {
        return (',', ';');
    }
    (param, record)
}

/// Metres per model unit from Global parameters 14 (unit flag) and 15 (unit name).
fn iges_metres_per_unit(flag: Option<&String>, name: Option<&String>) -> Option<f64> {
    match flag?.parse::<u32>().ok()? {
        1 => Some(0.0254),
        2 => Some(1e-3),
        3 => match name?.trim().to_ascii_uppercase().as_str() {
            "IN" | "INCH" => Some(0.0254),
            "MM" => Some(1e-3),
            "FT" => Some(0.3048),
            "MI" => Some(1609.344),
            "M" => Some(1.0),
            "KM" => Some(1e3),
            "MIL" => Some(2.54e-5),
            "UM" => Some(1e-6),
            "CM" => Some(1e-2),
            "UIN" => Some(2.54e-8),
            _ => None,
        },
        4 => Some(0.3048),
        5 => Some(1609.344),
        6 => Some(1.0),
        7 => Some(1e3),
        8 => Some(2.54e-5),
        9 => Some(1e-6),
        10 => Some(1e-2),
        11 => Some(2.54e-8),
        _ => None,
    }
}

/// Reads a non-negative integer count that cannot exceed the number of values available.
fn iges_count(v: Option<&f64>, max: usize) -> Option<usize> {
    let v = *v?;
    (v >= 0.0 && v.fract() == 0.0 && v <= max as f64).then_some(v as usize)
}

/// Evaluates an IGES Type 128 Rational B-Spline Surface into triangles inside `mesh`.
/// Inconsistent or non-finite definitions are skipped.
fn tessellate_iges_type128(params: &[f64], mesh: &mut TriMesh) -> Option<()> {
    // IGES 128 layout:
    // [0]=128, [1]=K1 (n_u-1), [2]=K2 (n_v-1), [3]=M1 (deg u), [4]=M2 (deg v),
    // [5..10]=PROP1..PROP5,
    // knots_u: K1+M1+2 values, knots_v: K2+M2+2 values,
    // weights: (K1+1)*(K2+1) values,
    // ctrl_pts: 3*(K1+1)*(K2+1) values,
    // U0, U1, V0, V1
    let max = params.len();
    let k1 = iges_count(params.get(1), max)?;
    let k2 = iges_count(params.get(2), max)?;
    let m1 = iges_count(params.get(3), MAX_BSPLINE_DEGREE)?;
    let m2 = iges_count(params.get(4), MAX_BSPLINE_DEGREE)?;
    let nu = k1 + 1;
    let nv = k2 + 1;
    let n_ku = k1 + m1 + 2;
    let n_kv = k2 + m2 + 2;
    let n_ctrl = nu.checked_mul(nv)?;

    let mut rest = params.get(10..)?;
    let mut take = |n: usize| -> Option<&[f64]> {
        let (head, tail) = rest.split_at_checked(n)?;
        rest = tail;
        head.iter().all(|v| v.is_finite()).then_some(head)
    };
    let knots_u = take(n_ku)?;
    let knots_v = take(n_kv)?;
    let weights = take(n_ctrl)?;
    let ctrl = take(n_ctrl.checked_mul(3)?)?;
    if !valid_knots(knots_u, nu, m1) || !valid_knots(knots_v, nv, m2) {
        return None;
    }
    let range = take(4).filter(|r| r[0] < r[1] && r[2] < r[3]);
    let (u0, u1, v0, v1) = match range {
        Some(r) => (r[0], r[1], r[2], r[3]),
        None => (knots_u[m1], knots_u[nu], knots_v[m2], knots_v[nv]),
    };

    let su = (nu * 3).clamp(4, 16);
    let sv = (nv * 3).clamp(4, 16);
    let mut grid = Vec::with_capacity((su + 1) * (sv + 1));

    for iu in 0..=su {
        let u = u0 + (u1 - u0) * (iu as f64 / su as f64);
        let (span_u, bu) = bspline_basis(nu, m1, u, knots_u);
        for iv in 0..=sv {
            let v = v0 + (v1 - v0) * (iv as f64 / sv as f64);
            let (span_v, bv) = bspline_basis(nv, m2, v, knots_v);
            let mut num = [0.0_f64; 3];
            let mut den = 0.0_f64;
            for (j, &bv_j) in bv.iter().enumerate() {
                for (i, &bu_i) in bu.iter().enumerate() {
                    let idx = (span_u - m1 + i) + (span_v - m2 + j) * nu;
                    let w = bu_i * bv_j * weights[idx];
                    for (n, c) in num.iter_mut().zip(&ctrl[3 * idx..3 * idx + 3]) {
                        *n += w * c;
                    }
                    den += w;
                }
            }
            let pt = num.map(|n| (n / den) as f32);
            if !pt.iter().all(|c| c.is_finite()) {
                return None;
            }
            grid.push(pt);
        }
    }

    let base = mesh.positions.len() as u32;
    mesh.positions.extend_from_slice(&grid);
    mesh.normals
        .extend(std::iter::repeat_n([0.0, 0.0, 1.0], grid.len()));
    let stride = sv + 1;
    for iu in 0..su {
        for iv in 0..sv {
            let a = base + (iu * stride + iv) as u32;
            let b = base + ((iu + 1) * stride + iv) as u32;
            let c = base + ((iu + 1) * stride + iv + 1) as u32;
            let d = base + (iu * stride + iv + 1) as u32;
            mesh.indices.push([a, b, c]);
            mesh.indices.push([a, c, d]);
        }
    }
    Some(())
}

/// Splits an 80-column record into `(columns 1-72, section letter, sequence number)`.
///
/// Columns are counted in characters, and the section letter is located from the right as well:
/// non-ASCII text (already decoded, so no longer one byte per column) would otherwise shift it.
fn split_iges_line(line: &str) -> Option<(Vec<char>, char, usize)> {
    let mut chars: Vec<char> = line.trim_end().chars().collect();
    let parse_at = |at: usize| {
        let sec = *chars.get(at)?;
        let seq: String = chars[at + 1..].iter().collect();
        matches!(sec, 'S' | 'G' | 'D' | 'P' | 'T')
            .then(|| seq.trim().parse::<usize>().ok())
            .flatten()
            .map(|seq| (at, sec, seq))
    };
    let (at, sec, seq) =
        parse_at(72).or_else(|| parse_at(chars.len().checked_sub(8).filter(|&n| n > 0)?))?;
    chars.truncate(at);
    Some((chars, sec, seq))
}

/// Parses an IGES (`.iges`/`.igs`) CAD file into named 3D solid/surface meshes.
pub fn parse_iges(text: &str) -> anyhow::Result<ParsedCadAssembly> {
    let mut g_buf = String::new();
    let mut d_lines: Vec<Vec<char>> = Vec::new();
    let mut p_lines: HashMap<usize, String> = HashMap::new();

    for raw_line in text.lines() {
        let Some((body, sec, seq)) = split_iges_line(raw_line) else {
            continue;
        };
        match sec {
            'G' => {
                g_buf.extend(&body);
                // Strings may continue on the next line: keep all 72 columns
                g_buf.extend(std::iter::repeat_n(' ', 72usize.saturating_sub(body.len())));
            }
            'D' => d_lines.push(body),
            'P' => {
                // Columns 65-72 hold the back pointer to the directory entry
                let data = body.len().min(64);
                p_lines.insert(seq, body[..data].iter().collect::<String>());
            }
            _ => {}
        }
    }

    if d_lines.is_empty() {
        anyhow::bail!("유효한 IGES Directory Entry(D 섹션)를 찾을 수 없습니다");
    }

    // Global section: delimiters, then unit flag (parameter 14) and unit name (parameter 15)
    let (param_delim, record_delim) = iges_delimiters(&g_buf);
    let g_fields = split_iges_record(&g_buf, param_delim, record_delim);
    let metres_per_unit = iges_metres_per_unit(g_fields.get(13), g_fields.get(14));

    // Pair odd/even Directory Entry lines
    let column = |line: &[char], a: usize, b: usize| -> String {
        line.iter()
            .skip(a)
            .take(b - a)
            .collect::<String>()
            .trim()
            .to_string()
    };
    let entries: Vec<IgesDirEntry> = d_lines
        .chunks_exact(2)
        .map(|pair| {
            let (l1, l2) = (&pair[0], &pair[1]);
            IgesDirEntry {
                entity_type: column(l1, 0, 8).parse().unwrap_or(0),
                param_data_ptr: column(l1, 8, 16).parse().unwrap_or(0),
                param_line_count: column(l2, 24, 32).parse().unwrap_or(1).max(1),
                form: column(l2, 32, 40).parse().unwrap_or(0),
                label: column(l2, 56, 64),
            }
        })
        .collect();

    let mut mesh = TriMesh::new();
    let mut loose_points: Vec<Vec3> = Vec::new();
    let budget = WorkBudget::for_text(text);

    for entry in &entries {
        // Copious data forms 20-40 are drawing annotation (centre, section and witness lines)
        let annotation = entry.entity_type == 106 && (20..=40).contains(&entry.form);
        if !matches!(entry.entity_type, 106 | 110 | 128) || annotation {
            continue;
        }
        let mut p_str = String::new();
        for offset in 0..entry.param_line_count {
            // The declared line count is not trusted: stop at the first line that is not there
            let line = entry.param_data_ptr.checked_add(offset);
            let Some(pl) = line.and_then(|l| p_lines.get(&l)) else {
                break;
            };
            p_str.push_str(pl);
        }
        budget.spend(p_str.len() + 16)?;
        // Omitted parameters default to zero but still occupy their position
        let nums: Vec<f64> = split_iges_record(&p_str, param_delim, record_delim)
            .iter()
            .map(|tok| match tok.as_str() {
                "" => 0.0,
                t => t.replace(['D', 'd'], "E").parse().unwrap_or(f64::NAN),
            })
            .collect();
        let point = |c: [f64; 3]| -> Option<Vec3> {
            let p = Vec3::from_array(c.map(|v| v as f32));
            p.is_finite().then_some(p)
        };

        match entry.entity_type {
            128 => {
                // Rational B-Spline Surface (NURBS)
                budget.spend(17 * 17 * 64)?;
                let _ = tessellate_iges_type128(&nums, &mut mesh);
                check_triangle_count(&mesh)?;
            }
            106 => {
                // Copious Data (Form 11/12/63: 3D polyline or planar closed loop)
                let Some(n_pts) = iges_count(nums.get(2), nums.len()) else {
                    continue;
                };
                let pts: Option<Vec<Vec3>> = match nums.get(1).map(|v| *v as i32) {
                    Some(1) => nums.get(4..4 + 2 * n_pts).and_then(|xy| {
                        xy.chunks_exact(2)
                            .map(|c| point([c[0], c[1], nums[3]]))
                            .collect()
                    }),
                    Some(2) => nums.get(3..3 + 3 * n_pts).and_then(|xyz| {
                        xyz.chunks_exact(3)
                            .map(|c| point([c[0], c[1], c[2]]))
                            .collect()
                    }),
                    _ => None,
                };
                let Some(pts) = pts else {
                    continue;
                };
                loose_points.extend_from_slice(&pts);
                triangulate_polygon_into(&mut mesh, &pts, &budget)?;
            }
            _ => {
                // 110, 3D line segment: endpoints for the fallback bounding solid
                if let Some(c) = nums.get(1..7) {
                    loose_points.extend(point([c[0], c[1], c[2]]));
                    loose_points.extend(point([c[3], c[4], c[5]]));
                }
            }
        }
    }

    if mesh.indices.is_empty() && loose_points.len() >= 4 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in &loose_points {
            mn = mn.min(p);
            mx = mx.max(p);
        }
        if (mx - mn).length() > 1e-6 {
            mesh = TriMesh::box_solid(mn.to_array(), mx.to_array());
        }
    }

    if mesh.indices.is_empty() {
        anyhow::bail!("IGES 파일에서 테셀레이션 가능한 3D 서피스/폴리곤을 찾지 못했습니다");
    }
    mesh.recompute_normals();
    let solid_name = entries
        .iter()
        .find(|e| !e.label.is_empty())
        .map(|e| e.label.clone())
        .unwrap_or_else(|| "IGES_Part".into());
    let mut solids = vec![ImportedCadSolid {
        name: solid_name,
        mesh,
    }];
    let detected_unit = apply_length_unit(metres_per_unit, &mut solids)?;

    Ok(ParsedCadAssembly {
        format: CadFormat::Iges,
        detected_unit,
        solids,
        entity_count: entries.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_step_box_mm() -> String {
        // Minimal standards-compliant ISO-10303-21 STEP file defining a 80×80×10 mm box in mm
        let mut s = String::from(
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('KThermo Test'),'2;1');\nFILE_NAME('heatsink_base.step','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n",
        );
        s.push_str("#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\n");
        let pts = [
            (0.0, 0.0, 0.0),
            (80.0, 0.0, 0.0),
            (80.0, 80.0, 0.0),
            (0.0, 80.0, 0.0),
            (0.0, 0.0, 10.0),
            (80.0, 0.0, 10.0),
            (80.0, 80.0, 10.0),
            (0.0, 80.0, 10.0),
        ];
        for (i, (x, y, z)) in pts.iter().enumerate() {
            s.push_str(&format!(
                "#{} = CARTESIAN_POINT('',({x},{y},{z}));\n",
                10 + i
            ));
            s.push_str(&format!("#{} = VERTEX_POINT('',#{});\n", 20 + i, 10 + i));
        }
        // 6 faces using POLY_LOOP inside FACE_OUTER_BOUND
        let faces = [
            [0, 3, 2, 1], // bottom -Z
            [4, 5, 6, 7], // top +Z
            [0, 1, 5, 4], // front -Y
            [2, 3, 7, 6], // back +Y
            [1, 2, 6, 5], // right +X
            [3, 0, 4, 7], // left -X
        ];
        let mut fids = Vec::new();
        for (fi, f) in faces.iter().enumerate() {
            let pid = 100 + fi * 10;
            let bid = pid + 1;
            let fid = pid + 2;
            s.push_str(&format!(
                "#{pid} = POLY_LOOP('',(#{},#{},#{},#{}));\n",
                10 + f[0],
                10 + f[1],
                10 + f[2],
                10 + f[3]
            ));
            s.push_str(&format!("#{bid} = FACE_OUTER_BOUND('',#{pid},.T.);\n"));
            s.push_str(&format!("#{fid} = ADVANCED_FACE('',(#{bid}),#999,.T.);\n"));
            fids.push(format!("#{fid}"));
        }
        s.push_str(&format!("#300 = CLOSED_SHELL('',({}));\n", fids.join(",")));
        s.push_str("#301 = MANIFOLD_SOLID_BREP('Al_Heatsink_Base',#300);\n");
        s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        s
    }

    fn sample_iges_nurbs_mm() -> String {
        // Minimal 80-column IGES file with Units=2 (mm) and a bilinear Type 128 NURBS patch 60x40 mm
        fn pad80(content: &str, sec: char, seq: usize) -> String {
            let mut body = content.to_string();
            while body.len() < 72 {
                body.push(' ');
            }
            format!("{}{}{:7}\n", &body[..72], sec, seq)
        }
        fn pad_p(content: &str, d_ptr: usize, seq: usize) -> String {
            let mut body = content.to_string();
            while body.len() < 64 {
                body.push(' ');
            }
            format!("{}{:8}P{:7}\n", &body[..64], d_ptr, seq)
        }
        let mut s = String::new();
        s.push_str(&pad80("KThermo IGES Test Plate", 'S', 1));
        // 15th global field = 2 (millimeters)
        s.push_str(&pad80(
            "1H,,1H;,4HTest,4HTest,4HCore,4H0.6 ,32,38,6,308,15,4HPart,1.0,2,2HMM;",
            'G',
            1,
        ));
        // Directory entry (2 lines, entity type 128, param ptr = 1, 2 param lines)
        s.push_str(&pad80(
            "     128       1       0       0       0       0       0       000000000",
            'D',
            1,
        ));
        s.push_str(&pad80(
            "     128       0       0       2       0                PLATE_01       0",
            'D',
            2,
        ));
        // Type 128: K1=1, K2=1, M1=1, M2=1, 5 props=0, knots_u(4)=0,0,1,1, knots_v(4)=0,0,1,1,
        // weights(4)=1,1,1,1, 4 ctrl pts (0,0,0), (60,0,0), (0,40,5), (60,40,5), U0=0,U1=1,V0=0,V1=1
        s.push_str(&pad_p(
            "128,1,1,1,1,0,0,1,0,0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,1,1,1,1,",
            1,
            1,
        ));
        s.push_str(&pad_p("0,0,0,60,0,0,0,40,5,60,40,5,0.0,1.0,0.0,1.0;", 1, 2));
        s.push_str(&pad80("S      1G      1D      2P      2", 'T', 1));
        s
    }

    #[test]
    fn step_and_iges_parsers_extract_units_solids_and_triangles() {
        let step = parse_step(&sample_step_box_mm()).expect("STEP parse");
        assert_eq!(step.format, CadFormat::Step);
        assert_eq!(step.detected_unit, Some(CadLengthUnit::Millimeters));
        assert_eq!(step.solids.len(), 1);
        assert_eq!(step.solids[0].name, "Al_Heatsink_Base");
        assert_eq!(step.solids[0].mesh.indices.len(), 12); // 6 faces × 2 triangles
        let (mn, mx) = step.solids[0].mesh.bounds();
        assert!((mx[0] - mn[0] - 80.0).abs() < 1e-3);
        assert!((mx[2] - mn[2] - 10.0).abs() < 1e-3);

        let iges = parse_iges(&sample_iges_nurbs_mm()).expect("IGES parse");
        assert_eq!(iges.format, CadFormat::Iges);
        assert_eq!(iges.detected_unit, Some(CadLengthUnit::Millimeters));
        assert_eq!(iges.solids.len(), 1);
        assert_eq!(iges.solids[0].name, "PLATE_01");
        assert!(iges.solids[0].mesh.indices.len() >= 32);
        let (imn, imx) = iges.solids[0].mesh.bounds();
        assert!((imx[0] - imn[0] - 60.0).abs() < 1e-2);
        assert!((imx[1] - imn[1] - 40.0).abs() < 1e-2);
    }

    // ---- Robustness & geometry regression tests -------------------------------------------

    /// Signed volume by the divergence theorem: positive when all faces wind outwards.
    fn signed_volume(m: &TriMesh) -> f64 {
        let p = |i: u32| Vec3::from_array(m.positions[i as usize]).as_dvec3();
        m.indices
            .iter()
            .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
            .sum()
    }

    fn area(m: &TriMesh) -> f64 {
        let p = |i: u32| Vec3::from_array(m.positions[i as usize]).as_dvec3();
        m.indices
            .iter()
            .map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() / 2.0)
            .sum()
    }

    /// Runs `f` on a worker thread and fails instead of hanging the test suite.
    fn within_seconds<T: Send + 'static>(
        secs: u64,
        what: &str,
        f: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(secs))
            .unwrap_or_else(|e| panic!("{what}: {e}"))
    }

    const MM: &str = "#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n";

    fn step_file(body: &str) -> String {
        format!("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP214'));\nENDSEC;\nDATA;\n{MM}{body}ENDSEC;\nEND-ISO-10303-21;\n")
    }

    /// Box with corners (0,0,0)-(sx,sy,sz); entity ids start at `base`; returns text + face ids.
    fn step_box_faces(base: usize, lo: [f32; 3], hi: [f32; 3]) -> (String, Vec<String>) {
        let mut s = String::new();
        for i in 0..8 {
            let c = |a: usize, bit: usize| if i >> bit & 1 == 1 { hi[a] } else { lo[a] };
            s.push_str(&format!(
                "#{}=CARTESIAN_POINT('',({:?},{:?},{:?}));\n",
                base + i,
                c(0, 0),
                c(1, 1),
                c(2, 2)
            ));
        }
        // Corner index bits: x=1, y=2, z=4; loops wind outwards
        let faces = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [1, 3, 7, 5],
            [0, 4, 6, 2],
        ];
        let mut ids = Vec::new();
        for (k, f) in faces.iter().enumerate() {
            let id = base + 10 + 3 * k;
            s.push_str(&format!(
                "#{id}=POLY_LOOP('',(#{},#{},#{},#{}));\n#{}=FACE_OUTER_BOUND('',#{id},.T.);\n#{}=ADVANCED_FACE('',(#{}),#999999,.T.);\n",
                base + f[0], base + f[1], base + f[2], base + f[3], id + 1, id + 2, id + 1
            ));
            ids.push(format!("#{}", id + 2));
        }
        (s, ids)
    }

    /// Cylinder r=10, h=20 the way OpenCASCADE / FreeCAD export it: one lateral face whose loop
    /// runs along a seam, and circles wrapped in SURFACE_CURVE.
    fn occ_cylinder() -> String {
        step_file(
            "#10=CARTESIAN_POINT('',(0.,0.,0.));\n#11=CARTESIAN_POINT('',(0.,0.,20.));\n\
             #12=DIRECTION('',(0.,0.,1.));\n#13=DIRECTION('',(1.,0.,0.));\n\
             #14=AXIS2_PLACEMENT_3D('',#10,#12,#13);\n#15=AXIS2_PLACEMENT_3D('',#11,#12,#13);\n\
             #20=CARTESIAN_POINT('',(10.,0.,0.));\n#21=CARTESIAN_POINT('',(10.,0.,20.));\n\
             #22=VERTEX_POINT('',#20);\n#23=VERTEX_POINT('',#21);\n\
             #30=CIRCLE('',#14,10.);\n#31=CIRCLE('',#15,10.);\n\
             #32=SURFACE_CURVE('',#30,(#90,#91),.PCURVE_S1.);\n#33=SURFACE_CURVE('',#31,(#90,#91),.PCURVE_S1.);\n\
             #34=VECTOR('',#12,1.);\n#35=LINE('',#20,#34);\n#36=SEAM_CURVE('',#35,(#90,#91),.PCURVE_S1.);\n\
             #40=EDGE_CURVE('',#22,#22,#32,.T.);\n#41=EDGE_CURVE('',#23,#23,#33,.T.);\n#42=EDGE_CURVE('',#22,#23,#36,.T.);\n\
             #50=ORIENTED_EDGE('',*,*,#40,.T.);\n#51=ORIENTED_EDGE('',*,*,#42,.T.);\n\
             #52=ORIENTED_EDGE('',*,*,#41,.F.);\n#53=ORIENTED_EDGE('',*,*,#42,.F.);\n\
             #54=EDGE_LOOP('',(#50,#51,#52,#53));\n#55=FACE_BOUND('',#54,.T.);\n\
             #56=CYLINDRICAL_SURFACE('',#14,10.);\n#57=ADVANCED_FACE('',(#55),#56,.T.);\n\
             #60=ORIENTED_EDGE('',*,*,#40,.F.);\n#61=EDGE_LOOP('',(#60));\n#62=FACE_BOUND('',#61,.T.);\n\
             #63=PLANE('',#14);\n#64=ADVANCED_FACE('',(#62),#63,.F.);\n\
             #70=ORIENTED_EDGE('',*,*,#41,.T.);\n#71=EDGE_LOOP('',(#70));\n#72=FACE_BOUND('',#71,.T.);\n\
             #73=PLANE('',#15);\n#74=ADVANCED_FACE('',(#72),#73,.T.);\n\
             #80=CLOSED_SHELL('',(#57,#64,#74));\n#81=MANIFOLD_SOLID_BREP('Cyl',#80);\n",
        )
    }

    #[test]
    fn step_cylinder_with_seam_and_surface_curves_keeps_its_volume() {
        let cad = parse_step(&occ_cylinder()).expect("parse");
        let m = &cad.solids[0].mesh;
        // 24-sided prism inscribed in r=10, h=20; outward winding everywhere
        let want = 12.0 * 100.0 * (std::f64::consts::TAU / 24.0).sin() * 20.0;
        let got = signed_volume(m);
        assert!((got - want).abs() < 1e-3 * want, "volume {got} vs {want}");
        let (mn, mx) = m.bounds();
        assert!((mx[0] - mn[0] - 20.0).abs() < 1e-3 && (mx[2] - mn[2] - 20.0).abs() < 1e-3);
    }

    #[test]
    fn step_cones_reach_their_tip() {
        // r=10, h=20, tip up; the rim is one bound, the tip a VERTEX_LOOP, no seam edge
        let vertex_loop = "#10=CARTESIAN_POINT('',(0.,0.,0.));\n#11=CARTESIAN_POINT('',(0.,0.,20.));\n\
             #12=DIRECTION('',(0.,0.,1.));\n#13=DIRECTION('',(1.,0.,0.));\n#14=AXIS2_PLACEMENT_3D('',#10,#12,#13);\n\
             #20=CARTESIAN_POINT('',(10.,0.,0.));\n#22=VERTEX_POINT('',#20);\n#23=VERTEX_POINT('',#11);\n\
             #30=CIRCLE('',#14,10.);\n#40=EDGE_CURVE('',#22,#22,#30,.T.);\n\
             #50=ORIENTED_EDGE('',*,*,#40,.T.);\n#54=EDGE_LOOP('',(#50));\n#55=FACE_BOUND('',#54,.T.);\n\
             #58=VERTEX_LOOP('',#23);\n#59=FACE_BOUND('',#58,.T.);\n\
             #56=CONICAL_SURFACE('',#14,10.,0.46364760900081);\n#57=ADVANCED_FACE('',(#55,#59),#56,.T.);\n\
             #60=ORIENTED_EDGE('',*,*,#40,.F.);\n#61=EDGE_LOOP('',(#60));\n#62=FACE_BOUND('',#61,.T.);\n\
             #63=PLANE('',#14);\n#64=ADVANCED_FACE('',(#62),#63,.F.);\n\
             #80=CLOSED_SHELL('',(#57,#64));\n#81=MANIFOLD_SOLID_BREP('Cone',#80);\n";
        // The same cone closed along a seam that runs up to the tip and back
        let seam = vertex_loop.replace(
            "#54=EDGE_LOOP('',(#50));",
            "#41=EDGE_CURVE('',#22,#23,$,.T.);\n#51=ORIENTED_EDGE('',*,*,#41,.T.);\n#52=ORIENTED_EDGE('',*,*,#41,.F.);\n#54=EDGE_LOOP('',(#50,#51,#52));",
        ).replace("(#55,#59)", "(#55)");
        let want = 12.0 * 100.0 * (std::f64::consts::TAU / 24.0).sin() * 20.0 / 3.0;
        for body in [vertex_loop, &seam] {
            let cad = parse_step(&step_file(body)).unwrap();
            let got = signed_volume(&cad.solids[0].mesh);
            assert!((got - want).abs() < 1e-3 * want, "volume {got} vs {want}");
        }
    }

    #[test]
    fn step_plane_holes_are_cut_and_hole_walls_face_inwards() {
        // 40x40x5 plate with a r=5 through hole; every loop is CCW about its *face* normal
        let mut s = String::new();
        let (z, x) = (
            "#12=DIRECTION('',(0.,0.,1.));\n",
            "#13=DIRECTION('',(1.,0.,0.));\n",
        );
        s.push_str(z);
        s.push_str(x);
        for (k, h) in [0.0f32, 5.0].iter().enumerate() {
            let b = 100 * (k + 1);
            s.push_str(&format!(
                "#{}=CARTESIAN_POINT('',(20.,20.,{h:?}));\n#{}=AXIS2_PLACEMENT_3D('',#{},#12,#13);\n\
                 #{}=CIRCLE('',#{},5.);\n#{}=CARTESIAN_POINT('',(25.,20.,{h:?}));\n#{}=VERTEX_POINT('',#{});\n\
                 #{}=EDGE_CURVE('',#{},#{},#{},.T.);\n#{}=PLANE('',#{});\n",
                b, b + 1, b, b + 2, b + 1, b + 3, b + 4, b + 3, b + 5, b + 4, b + 4, b + 2, b + 6, b + 1
            ));
        }
        let (box_txt, mut faces) = step_box_faces(1000, [0.0; 3], [40.0, 40.0, 5.0]);
        s.push_str(&box_txt);
        // Hole bounds: bottom face normal is -Z, so its hole runs CCW about +Z; top is reversed
        s.push_str("#300=ORIENTED_EDGE('',*,*,#105,.T.);\n#301=EDGE_LOOP('',(#300));\n#302=FACE_BOUND('',#301,.T.);\n");
        s.push_str("#303=ADVANCED_FACE('',(#1011,#302),#106,.F.);\n");
        s.push_str("#310=ORIENTED_EDGE('',*,*,#205,.F.);\n#311=EDGE_LOOP('',(#310));\n#312=FACE_BOUND('',#311,.T.);\n");
        s.push_str("#313=ADVANCED_FACE('',(#1014,#312),#206,.T.);\n");
        // Wall given as two circular bounds without a seam; same_sense=.F. (faces the axis)
        s.push_str("#320=ORIENTED_EDGE('',*,*,#105,.F.);\n#321=EDGE_LOOP('',(#320));\n#322=FACE_BOUND('',#321,.T.);\n");
        s.push_str("#330=ORIENTED_EDGE('',*,*,#205,.T.);\n#331=EDGE_LOOP('',(#330));\n#332=FACE_BOUND('',#331,.T.);\n");
        s.push_str(
            "#340=CYLINDRICAL_SURFACE('',#101,5.);\n#341=ADVANCED_FACE('',(#322,#332),#340,.F.);\n",
        );
        faces[0] = "#303".into();
        faces[1] = "#313".into();
        faces.push("#341".into());
        s.push_str(&format!(
            "#400=CLOSED_SHELL('',({}));\n#401=MANIFOLD_SOLID_BREP('Plate',#400);\n",
            faces.join(",")
        ));

        let cad = parse_step(&step_file(&s)).expect("parse");
        let m = &cad.solids[0].mesh;
        let hole = 12.0 * 25.0 * (std::f64::consts::TAU / 24.0).sin();
        let want = (1600.0 - hole) * 5.0;
        let got = signed_volume(m);
        assert!((got - want).abs() < 1e-3 * want, "volume {got} vs {want}");
        // No triangle may cover the hole axis on the top/bottom faces
        for t in &m.indices {
            let q: Vec<[f32; 2]> = t
                .iter()
                .map(|&i| m.positions[i as usize])
                .map(|p| [p[0], p[1]])
                .collect();
            let c = |a: [f32; 2], b: [f32; 2]| {
                (b[0] - a[0]) * (20.0 - a[1]) - (b[1] - a[1]) * (20.0 - a[0])
            };
            let (a, b, d) = (c(q[0], q[1]), c(q[1], q[2]), c(q[2], q[0]));
            assert!(!((a > 1e-3 && b > 1e-3 && d > 1e-3) || (a < -1e-3 && b < -1e-3 && d < -1e-3)));
        }
    }

    #[test]
    fn step_same_sense_false_does_not_turn_the_face_inside_out() {
        // First face of an OpenCASCADE box: plane normal +X, same_sense .F., bound .F.
        let (txt, faces) = step_box_faces(1000, [0.0; 3], [10.0, 20.0, 30.0]);
        let s = format!(
            "{txt}#400=CLOSED_SHELL('',({}));\n#401=MANIFOLD_SOLID_BREP('B',#400);\n",
            faces.join(",")
        );
        // Loop reversed twice (bound orientation) while the surface sense is .F.
        let s = s.replace(
            "#1025=POLY_LOOP('',(#1000,#1004,#1006,#1002));\n#1026=FACE_OUTER_BOUND('',#1025,.T.);\n#1027=ADVANCED_FACE('',(#1026),#999999,.T.);",
            "#1025=POLY_LOOP('',(#1002,#1006,#1004,#1000));\n#1026=FACE_OUTER_BOUND('',#1025,.F.);\n#1027=ADVANCED_FACE('',(#1026),#999999,.F.);",
        );
        assert!(s.contains("#999999,.F.)"));
        let cad = parse_step(&step_file(&s)).unwrap();
        for t in &cad.solids[0].mesh.indices {
            let p: Vec<Vec3> = t
                .iter()
                .map(|&i| Vec3::from_array(cad.solids[0].mesh.positions[i as usize]))
                .collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let out = (p[0] + p[1] + p[2]) / 3.0 - Vec3::new(5.0, 10.0, 15.0);
            assert!(n.dot(out) > 0.0, "inward triangle {p:?}");
        }
    }

    #[test]
    fn step_spline_and_ellipse_edges_follow_the_curve_not_the_control_polygon() {
        // Closed outline: straight base, then a quadratic Bezier with its control point at y=10
        // (curve apex is y=5). Rational complex form, as written by most kernels.
        let body = "#10=CARTESIAN_POINT('',(0.,0.,0.));\n#11=CARTESIAN_POINT('',(10.,0.,0.));\n#12=CARTESIAN_POINT('',(5.,10.,0.));\n\
            #20=VERTEX_POINT('',#10);\n#21=VERTEX_POINT('',#11);\n\
            #30=(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#11,#12,#10),.UNSPECIFIED.,.F.,.F.) B_SPLINE_CURVE_WITH_KNOTS((3,3),(0.,1.),.UNSPECIFIED.) CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,1.,1.)) REPRESENTATION_ITEM(''));\n\
            #31=DIRECTION('',(1.,0.,0.));\n#32=VECTOR('',#31,1.);\n#33=LINE('',#10,#32);\n\
            #40=EDGE_CURVE('',#20,#21,#33,.T.);\n#41=EDGE_CURVE('',#21,#20,#30,.T.);\n\
            #50=ORIENTED_EDGE('',*,*,#40,.T.);\n#51=ORIENTED_EDGE('',*,*,#41,.T.);\n#52=EDGE_LOOP('',(#50,#51));\n#53=FACE_OUTER_BOUND('',#52,.T.);\n\
            #54=ADVANCED_FACE('',(#53),#999,.T.);\n#60=OPEN_SHELL('',(#54));\n";
        let cad = parse_step(&step_file(body)).unwrap();
        let (_, mx) = cad.solids[0].mesh.bounds();
        assert!((mx[1] - 5.0).abs() < 0.05, "apex {}", mx[1]);
        let plain = body.replace(
            "(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#11,#12,#10),.UNSPECIFIED.,.F.,.F.) B_SPLINE_CURVE_WITH_KNOTS((3,3),(0.,1.),.UNSPECIFIED.) CURVE() GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,1.,1.)) REPRESENTATION_ITEM(''))",
            "B_SPLINE_CURVE_WITH_KNOTS('',2,(#11,#12,#10),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.)",
        );
        let (_, mx) = parse_step(&step_file(&plain)).unwrap().solids[0]
            .mesh
            .bounds();
        assert!((mx[1] - 5.0).abs() < 0.05, "apex {}", mx[1]);

        // Half ellipse a=5, b=2 from (10,0) back to (0,0)
        let ell = body.replace(
            "#30=(BOUNDED",
            "#70=CARTESIAN_POINT('',(5.,0.,0.));\n#71=DIRECTION('',(0.,0.,1.));\n#72=AXIS2_PLACEMENT_3D('',#70,#71,#31);\n#30=ELLIPSE('',#72,5.,2.);\n#73=(BOUNDED",
        );
        let m = &parse_step(&step_file(&ell)).unwrap().solids[0].mesh;
        assert!(
            (area(m) - std::f64::consts::PI * 5.0).abs() < 0.3,
            "area {}",
            area(m)
        );
    }

    #[test]
    fn step_cavity_belongs_to_its_solid_instead_of_becoming_a_second_part() {
        let (a, fa) = step_box_faces(1000, [0.0; 3], [10.0; 3]);
        let (b, fb) = step_box_faces(2000, [2.0; 3], [8.0; 3]);
        let s = format!(
            "{a}{b}#400=CLOSED_SHELL('',({}));\n#401=CLOSED_SHELL('',({}));\n#402=ORIENTED_CLOSED_SHELL('',*,#401,.F.);\n#403=BREP_WITH_VOIDS('Tank',#400,(#402));\n",
            fa.join(","), fb.join(",")
        );
        let cad = parse_step(&step_file(&s)).unwrap();
        assert_eq!(cad.solids.len(), 1);
        assert_eq!(cad.solids[0].name, "Tank");
        let v = signed_volume(&cad.solids[0].mesh);
        assert!((v - (1000.0 - 216.0)).abs() < 0.1, "volume {v}");
    }

    #[test]
    fn step_length_units_are_found_regardless_of_formatting() {
        let (txt, faces) = step_box_faces(1000, [0.0; 3], [1.0; 3]);
        let unit = |defs: &str| {
            let s = format!("{txt}#400=CLOSED_SHELL('',({}));\n", faces.join(","));
            let cad = parse_step(&step_file(&s).replace(MM, defs)).unwrap();
            let (mn, mx) = cad.solids[0].mesh.bounds();
            (cad.detected_unit, mx[0] - mn[0])
        };
        let near = |got: (Option<CadLengthUnit>, f32), u, len: f32| {
            assert_eq!(got.0, Some(u), "{got:?}");
            assert!((got.1 - len).abs() < 1e-3 * len, "{got:?} want {len}");
        };
        near(
            unit("#1=(LENGTH_UNIT()\n NAMED_UNIT(*)\n SI_UNIT (\n .MILLI. ,\n .METRE. ));\n"),
            CadLengthUnit::Millimeters,
            1.0,
        );
        near(
            unit("#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT( $,.METRE.));\n"),
            CadLengthUnit::Meters,
            1.0,
        );
        // Centimetres have no CadLengthUnit of their own: converted to 10 mm
        near(
            unit("#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.CENTI.,.METRE.));\n"),
            CadLengthUnit::Millimeters,
            10.0,
        );
        // An inch definition that exists but is not the unit in force must not win
        near(
            unit("#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n#2=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#1);\n#3=(CONVERSION_BASED_UNIT('INCH',#2)LENGTH_UNIT()NAMED_UNIT(*));\n#4=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#8,#9))REPRESENTATION_CONTEXT('',''));\n"),
            CadLengthUnit::Millimeters, 1.0,
        );
        near(
            unit("#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n#2=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#1);\n#3=(CONVERSION_BASED_UNIT ( 'inch' , #2 )LENGTH_UNIT()NAMED_UNIT(*));\n#4=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#3,#8,#9))REPRESENTATION_CONTEXT('',''));\n"),
            CadLengthUnit::Inches, 1.0,
        );
        near(
            unit("#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n#2=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.3048),#1);\n#3=(CONVERSION_BASED_UNIT('FOOT',#2)LENGTH_UNIT()NAMED_UNIT(*));\n#4=(GLOBAL_UNIT_ASSIGNED_CONTEXT((#3)));\n"),
            CadLengthUnit::Millimeters, 304.8,
        );
    }

    #[test]
    fn step_names_decode_utf8_and_iso_10303_escapes() {
        let (txt, faces) = step_box_faces(1000, [0.0; 3], [1.0; 3]);
        let name = |n: &str| {
            let s = format!(
                "{txt}#400=CLOSED_SHELL('',({}));\n#401=MANIFOLD_SOLID_BREP('{n}',#400);\n",
                faces.join(",")
            );
            parse_step(&step_file(&s)).unwrap().solids[0].name.clone()
        };
        assert_eq!(name("방열판"), "방열판");
        assert_eq!(name("\\X2\\BC29C5F4D310\\X0\\ A"), "방열판 A");
        assert_eq!(name("\\X\\B5m; O''Neil\\\\x"), "µm; O'Neil\\x");
        // Broken escapes stay readable instead of panicking
        assert!(!name("\\X2\\BC2").is_empty());
        assert!(!name("\\X2\\방\\X0\\").is_empty());
    }

    #[test]
    fn step_sections_and_strings_that_look_like_keywords_are_not_misread() {
        let (txt, faces) = step_box_faces(1000, [0.0; 3], [1.0; 3]);
        let s = format!(
            "{txt}#400=CLOSED_SHELL('',({}));\n#401=MANIFOLD_SOLID_BREP('a ENDSEC; b',#400);\n",
            faces.join(",")
        );
        let file = step_file(&s)
            .replace("FILE_SCHEMA(('AP214'));", "FILE_NAME('CAD_DATA;v2.step');")
            .replace("\nDATA;\n", "\nDATA('part 1',('AP214'));\n");
        assert_eq!(parse_step(&file).unwrap().solids[0].name, "a ENDSEC; b");
    }

    #[test]
    fn small_parts_in_metres_triangulate_like_large_ones() {
        // Concave L profile, 1 mm size, coordinates in metres
        let pts = [
            (0.0, 0.0),
            (1e-3, 0.0),
            (1e-3, 2e-4),
            (2e-4, 2e-4),
            (2e-4, 1e-3),
            (0.0, 1e-3),
        ];
        let mut s = String::new();
        for (i, (x, y)) in pts.iter().enumerate() {
            s.push_str(&format!(
                "#{}=CARTESIAN_POINT('',({x:?},{y:?},0.));\n",
                10 + i
            ));
        }
        s.push_str("#20=POLY_LOOP('',(#11,#12,#13,#14,#15,#10));\n#21=FACE_OUTER_BOUND('',#20,.T.);\n#22=ADVANCED_FACE('',(#21),#999,.T.);\n#23=OPEN_SHELL('',(#22));\n");
        let m = &parse_step(&step_file(&s)).unwrap().solids[0].mesh;
        assert!((area(m) - 3.6e-7).abs() < 1e-10, "area {:e}", area(m));
    }

    #[test]
    fn step_rejects_non_finite_coordinates() {
        let (txt, faces) = step_box_faces(1000, [0.0; 3], [1.0; 3]);
        for bad in ["nan", "inf", "1e40"] {
            let s = format!("{txt}#400=CLOSED_SHELL('',({}));\n#77=CARTESIAN_POINT('',({bad},0.,0.));\n#78=POLY_LOOP('',(#77,#1001,#1002));\n#79=FACE_OUTER_BOUND('',#78,.T.);\n#80=ADVANCED_FACE('',(#79),#999,.T.);\n#81=OPEN_SHELL('',(#80));\n", faces.join(","));
            if let Ok(cad) = parse_step(&step_file(&s)) {
                for sol in &cad.solids {
                    assert!(
                        sol.mesh.positions.iter().flatten().all(|v| v.is_finite()),
                        "{bad}"
                    );
                }
            }
        }
    }

    #[test]
    fn hostile_step_files_end_quickly() {
        // 1. One face with 6000 vertices in a zigzag (ear clipping degenerates to O(n^3))
        let n = 6000;
        let mut s = String::new();
        let mut refs = Vec::new();
        for i in 0..n {
            let x = if i < n / 2 { i } else { n - i };
            let y = if i < n / 2 {
                (i % 2) as f64 * 50.0
            } else {
                100.0 + (i % 2) as f64 * 50.0
            };
            s.push_str(&format!(
                "#{}=CARTESIAN_POINT('',({x}.,{y:?},0.));\n",
                10 + i
            ));
            refs.push(format!("#{}", 10 + i));
        }
        s.push_str(&format!("#8000=POLY_LOOP('',({}));\n#8001=FACE_OUTER_BOUND('',#8000,.T.);\n#8002=ADVANCED_FACE('',(#8001),#9999,.T.);\n", refs.join(",")));
        let one = step_file(&format!("{s}#8003=OPEN_SHELL('',(#8002));\n"));
        assert!(within_seconds(20, "large face", move || parse_step(&one).is_ok()));

        // 2. "Billion laughs": the same large face referenced 200 000 times from 200 shells
        let many = vec!["#8002"; 200_000].join(",");
        let mut bomb = format!("{s}#8003=OPEN_SHELL('',({many}));\n");
        for i in 0..200 {
            bomb.push_str(&format!("#{}=MANIFOLD_SOLID_BREP('',#8003);\n", 9000 + i));
        }
        let bomb = step_file(&bomb);
        let err = within_seconds(30, "reference bomb", move || parse_step(&bomb).map(|_| ()));
        assert!(err.is_err());

        // 3. Truncated / unbalanced input must not panic
        let good = occ_cylinder();
        for cut in (0..good.len()).step_by(37) {
            let _ = parse_step(&good[..cut]);
        }
        for junk in [
            "ISO-10303-21;DATA;#1=;#=();#2=((((;#3=CIRCLE(",
            "DATA;#1=X(';",
            "DATA;#1=)(;ENDSEC;",
            "DATA;/*",
        ] {
            let _ = parse_step(junk);
        }
    }

    // -- IGES ------------------------------------------------------------------------------------

    fn iges_file(global: &str, dir: &[(u32, u32, usize, usize)], params: &[&str]) -> String {
        let mut s = format!("{:<72}S{:>7}\n", "test", 1);
        for (i, g) in global.as_bytes().chunks(72).enumerate() {
            s.push_str(&format!(
                "{:<72}G{:>7}\n",
                std::str::from_utf8(g).unwrap(),
                i + 1
            ));
        }
        for (i, (ty, form, ptr, count)) in dir.iter().enumerate() {
            s.push_str(&format!("{ty:>8}{ptr:>8}{:>56}D{:>7}\n", "", 2 * i + 1));
            s.push_str(&format!(
                "{ty:>8}{:>16}{count:>8}{form:>8}{:>32}D{:>7}\n",
                "",
                "",
                2 * i + 2
            ));
        }
        for (i, p) in params.iter().enumerate() {
            assert!(p.len() <= 64, "{p}");
            s.push_str(&format!("{p:<64}{:>8}P{:>7}\n", 1, i + 1));
        }
        s.push_str(&format!("{:<72}T{:>7}\n", "S1", 1));
        s
    }

    const G_MM: &str = "1H,,1H;,1HA,1HB,1HC,1HD,32,38,6,308,15,1HE,1.0,2,2HMM;";
    const SQUARE: &str = "106,1,4,0.,0.,0.,10.,0.,10.,10.,0.,10.;";

    #[test]
    fn iges_units_survive_commas_in_names_and_custom_delimiters() {
        let unit = |g: &str, p: &str| {
            let cad = parse_iges(&iges_file(g, &[(106, 63, 1, 1)], &[p])).unwrap();
            let (mn, mx) = cad.solids[0].mesh.bounds();
            (cad.detected_unit, mx[0] - mn[0])
        };
        let near = |got: (Option<CadLengthUnit>, f32), u, len: f32| {
            assert_eq!(got.0, Some(u), "{got:?}");
            assert!((got.1 - len).abs() < 1e-3 * len, "{got:?}");
        };
        // A comma and a semicolon inside Hollerith strings
        near(
            unit(
                "1H,,1H;,9HA,B;C,D,E,1HB,1HC,1HD,32,38,6,308,15,1HE,1.0,1,4HINCH;",
                SQUARE,
            ),
            CadLengthUnit::Inches,
            10.0,
        );
        // Both delimiters defaulted
        near(
            unit(",,1HA,1HB,1HC,1HD,32,38,6,308,15,1HE,1.0,2,2HMM;", SQUARE),
            CadLengthUnit::Millimeters,
            10.0,
        );
        // Custom delimiters, honoured in the parameter section too
        near(
            unit(
                "1H//1H#/1HA/1HB/1HC/1HD/32/38/6/308/15/1HE/1.0/6/1HM#",
                "106/1/4/0./0./0./10./0./10./10./0./10.# ;",
            ),
            CadLengthUnit::Meters,
            10.0,
        );
        // Centimetres (flag 10) and a named unit (flag 3)
        near(
            unit(
                "1H,,1H;,1HA,1HB,1HC,1HD,32,38,6,308,15,1HE,1.0,10,2HCM;",
                SQUARE,
            ),
            CadLengthUnit::Millimeters,
            100.0,
        );
        near(
            unit(
                "1H,,1H;,1HA,1HB,1HC,1HD,32,38,6,308,15,1HE,1.0,3,2HIN;",
                SQUARE,
            ),
            CadLengthUnit::Inches,
            10.0,
        );
    }

    #[test]
    fn iges_defaulted_parameters_keep_their_position() {
        // zt (4th parameter) left empty = 0; must not shift the coordinates
        let cad = parse_iges(&iges_file(
            G_MM,
            &[(106, 63, 1, 1)],
            &["106,1,4,,0.,0.,10.,0.,10.,20.,0.,20.;"],
        ))
        .unwrap();
        let (mn, mx) = cad.solids[0].mesh.bounds();
        assert_eq!((mn, mx), ([0.0; 3], [10.0, 20.0, 0.0]));
    }

    #[test]
    fn iges_annotation_lines_are_not_turned_into_surfaces() {
        let f = iges_file(
            G_MM,
            &[(106, 63, 1, 1), (106, 40, 2, 1)],
            &[SQUARE, "106,1,3,0.,500.,0.,500.,500.,900.,900.;"],
        );
        let (_, mx) = parse_iges(&f).unwrap().solids[0].mesh.bounds();
        assert_eq!(mx, [10.0, 10.0, 0.0]);
    }

    #[test]
    fn hostile_iges_files_return_an_error_or_finish() {
        let run = |what: &'static str, f: String| {
            within_seconds(20, what, move || {
                if let Ok(c) = parse_iges(&f) {
                    assert!(c.solids[0]
                        .mesh
                        .positions
                        .iter()
                        .flatten()
                        .all(|v| v.is_finite()));
                }
            })
        };
        // Huge / negative / NaN counts
        for p in [
            "106,1,99999999999999999999,0.,0.,0.;",
            "106,2,9223372036854775807,0.,0.,0.;",
            "106,1,-5,0.,0.,0.;",
            "106,1,nan,0.,0.,0.;",
            "106,1,4,nan,0.,0.,inf,0.,10.,10.,0.,1e300;",
        ] {
            run("copious data", iges_file(G_MM, &[(106, 63, 1, 1)], &[p]));
        }
        run(
            "nurbs count",
            iges_file(
                G_MM,
                &[(128, 0, 1, 2)],
                &[
                    "128,1e300,1e300,1,1,0,0,0,0,0,0.,0.,1.,1.,0.,0.,",
                    "1.,1.,1.;",
                ],
            ),
        );
        // Degree 40 surface: a recursive basis evaluation needs 2^40 calls
        let m = 40;
        let mut v = vec![
            "128".to_string(),
            m.to_string(),
            "1".into(),
            m.to_string(),
            "1".into(),
        ];
        v.extend(vec!["0".to_string(); 5]);
        v.extend(vec!["0.".to_string(); m + 1]);
        v.extend(vec!["1.".to_string(); m + 1]);
        v.extend(["0.", "0.", "1.", "1."].map(String::from));
        v.extend(vec!["1.".to_string(); 2 * (m + 1)]);
        for i in 0..2 * (m + 1) {
            v.extend([
                format!("{}.", i % (m + 1)),
                format!("{}.", i / (m + 1)),
                "0.".into(),
            ]);
        }
        v.extend(["0.", "1.", "0.", "1."].map(String::from));
        let mut lines: Vec<String> = vec![String::new()];
        for t in &v {
            if lines.last().unwrap().len() + t.len() + 1 > 64 {
                lines.push(String::new());
            }
            lines.last_mut().unwrap().push_str(&format!("{t},"));
        }
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        run(
            "degree 40",
            iges_file(G_MM, &[(128, 0, 1, refs.len())], &refs),
        );
        // Every directory entry claims 99 999 999 parameter lines
        run(
            "line count",
            iges_file(G_MM, &vec![(106, 63, 1, 99_999_999); 400], &[SQUARE]),
        );
        // Non-ASCII text shifts byte offsets: must neither panic nor lose the section letter
        let kr = iges_file(G_MM, &[(106, 63, 1, 1)], &[SQUARE]).replacen("test", "시험", 1);
        assert_eq!(parse_iges(&kr).unwrap().solids[0].mesh.indices.len(), 2);
        run("korean", format!("{}\n{kr}", "한글".repeat(40)));
        for cut in (0..kr.len())
            .filter(|&c| kr.is_char_boundary(c))
            .step_by(53)
        {
            let _ = parse_iges(&kr[..cut]);
        }
    }
}
