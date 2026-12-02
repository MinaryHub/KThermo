//! Pure-Rust ISO 10303-21 STEP (`.step`/`.stp`) and IGES (`.iges`/`.igs`) CAD B-Rep / Surface
//! parser & tessellator with automatic embedded unit detection and multi-body assembly support.

use std::collections::HashMap;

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
// Geometry helpers: 3D planar ear-clipping triangulation & cylindrical stitching
// ============================================================================

fn newell_normal(pts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    let len = n.length();
    if len > 1e-10 {
        n / len
    } else {
        Vec3::Z
    }
}

fn cross2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let c1 = cross2(a, b, p);
    let c2 = cross2(b, c, p);
    let c3 = cross2(c, a, p);
    let has_neg = c1 < -1e-6 || c2 < -1e-6 || c3 < -1e-6;
    let has_pos = c1 > 1e-6 || c2 > 1e-6 || c3 > 1e-6;
    !(has_neg && has_pos)
}

/// Deduplicates consecutive near-identical vertices in a 3D loop.
fn clean_loop(raw: &[Vec3]) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::with_capacity(raw.len());
    for &p in raw {
        if out
            .last()
            .map(|&prev| prev.distance_squared(p) > 1e-10)
            .unwrap_or(true)
        {
            out.push(p);
        }
    }
    while out.len() > 2 && out.first().unwrap().distance_squared(*out.last().unwrap()) <= 1e-10 {
        out.pop();
    }
    out
}

/// Triangulates a closed 3D polygon (convex or concave) using planar projection + ear-clipping
/// and appends triangles into `mesh`.
fn triangulate_polygon_into(mesh: &mut TriMesh, loop_pts: &[Vec3], flip: bool) {
    let mut pts = clean_loop(loop_pts);
    if pts.len() < 3 {
        return;
    }
    if flip {
        pts.reverse();
    }

    let n = newell_normal(&pts);
    let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let u_axis = ref_axis.cross(n).normalize_or_zero();
    let v_axis = n.cross(u_axis).normalize_or_zero();
    let origin = pts[0];

    let mut poly2d: Vec<[f32; 2]> = pts
        .iter()
        .map(|&p| {
            let d = p - origin;
            [d.dot(u_axis), d.dot(v_axis)]
        })
        .collect();

    // Ensure positive (CCW) 2D signed area for ear-clipping
    let mut signed_area2 = 0.0_f32;
    for i in 0..poly2d.len() {
        let a = poly2d[i];
        let b = poly2d[(i + 1) % poly2d.len()];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    let mut reversed_for_ccw = false;
    if signed_area2 < 0.0 {
        poly2d.reverse();
        pts.reverse();
        reversed_for_ccw = true;
    }

    let base_idx = mesh.positions.len() as u32;
    let face_nrm = if reversed_for_ccw { -n } else { n };
    for &p in &pts {
        mesh.positions.push(p.to_array());
        mesh.normals.push(face_nrm.to_array());
    }

    let mut idx_list: Vec<usize> = (0..pts.len()).collect();
    let mut guard = 0usize;
    let max_guard = pts.len() * pts.len() + 16;

    while idx_list.len() > 3 && guard < max_guard {
        guard += 1;
        let m = idx_list.len();
        let mut clipped = false;
        for k in 0..m {
            let i_prev = idx_list[(k + m - 1) % m];
            let i_curr = idx_list[k];
            let i_next = idx_list[(k + 1) % m];
            let a = poly2d[i_prev];
            let b = poly2d[i_curr];
            let c = poly2d[i_next];
            if cross2(a, b, c) <= 1e-8 {
                continue;
            }
            let mut has_inside = false;
            for &other in &idx_list {
                if other == i_prev || other == i_curr || other == i_next {
                    continue;
                }
                if point_in_tri_2d(poly2d[other], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                if reversed_for_ccw {
                    mesh.indices.push([
                        base_idx + i_prev as u32,
                        base_idx + i_next as u32,
                        base_idx + i_curr as u32,
                    ]);
                } else {
                    mesh.indices.push([
                        base_idx + i_prev as u32,
                        base_idx + i_curr as u32,
                        base_idx + i_next as u32,
                    ]);
                }
                idx_list.remove(k);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: fan remaining vertices
            for j in 1..(idx_list.len() - 1) {
                let a = base_idx + idx_list[0] as u32;
                let b = base_idx + idx_list[j] as u32;
                let c = base_idx + idx_list[j + 1] as u32;
                if reversed_for_ccw {
                    mesh.indices.push([a, c, b]);
                } else {
                    mesh.indices.push([a, b, c]);
                }
            }
            return;
        }
    }

    if idx_list.len() == 3 {
        let a = base_idx + idx_list[0] as u32;
        let b = base_idx + idx_list[1] as u32;
        let c = base_idx + idx_list[2] as u32;
        if reversed_for_ccw {
            mesh.indices.push([a, c, b]);
        } else {
            mesh.indices.push([a, b, c]);
        }
    }
}

/// Stitches two closed loops (e.g. top & bottom circles of a cylinder) into lateral quad triangles.
fn stitch_loops_into(mesh: &mut TriMesh, loop_a: &[Vec3], loop_b: &[Vec3]) {
    let a = clean_loop(loop_a);
    let b = clean_loop(loop_b);
    if a.len() < 3 || b.len() < 3 {
        return;
    }
    let n = a.len().max(b.len());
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

#[derive(Clone, Debug)]
struct StepEntity {
    kind: String,
    args_raw: String,
}

fn strip_step_comments(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let ch = bytes[i] as char;
        if ch == '\'' {
            in_str = !in_str;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Splits top-level comma-separated STEP arguments respecting parentheses and single-quoted strings.
fn split_step_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' {
            in_str = !in_str;
            cur.push(c);
        } else if !in_str {
            match c {
                '(' => {
                    depth += 1;
                    cur.push(c);
                }
                ')' => {
                    depth -= 1;
                    cur.push(c);
                }
                ',' if depth == 0 => {
                    out.push(cur.trim().to_string());
                    cur.clear();
                }
                _ => cur.push(c),
            }
        } else {
            cur.push(c);
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn unquote_step(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].replace("''", "'")
    } else {
        t.to_string()
    }
}

fn parse_step_ref(s: &str) -> Option<u64> {
    s.trim().strip_prefix('#')?.parse::<u64>().ok()
}

fn parse_step_ref_list(s: &str) -> Vec<u64> {
    let t = s.trim();
    let inner = t
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(t);
    split_step_args(inner)
        .into_iter()
        .filter_map(|tok| parse_step_ref(&tok))
        .collect()
}

fn parse_step_f32_tuple(s: &str) -> Option<Vec3> {
    let t = s.trim();
    let inner = t
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(t);
    let vals: Vec<f32> = split_step_args(inner)
        .into_iter()
        .filter_map(|v| v.parse::<f32>().ok())
        .collect();
    if vals.len() >= 3 {
        Some(Vec3::new(vals[0], vals[1], vals[2]))
    } else if vals.len() == 2 {
        Some(Vec3::new(vals[0], vals[1], 0.0))
    } else {
        None
    }
}

fn parse_step_bool(s: &str) -> bool {
    !s.trim().eq_ignore_ascii_case(".F.")
}

struct StepDoc {
    entities: HashMap<u64, StepEntity>,
    points: HashMap<u64, Vec3>,
    vertices: HashMap<u64, Vec3>,
    placements: HashMap<u64, (Vec3, Vec3, Vec3)>, // (origin, z_axis, x_axis)
}

impl StepDoc {
    fn parse(text: &str) -> Self {
        let cleaned = strip_step_comments(text);
        let data_body = cleaned
            .find("DATA;")
            .map(|i| &cleaned[i + 5..])
            .unwrap_or(&cleaned);
        let data_body = data_body
            .find("ENDSEC;")
            .map(|i| &data_body[..i])
            .unwrap_or(data_body);

        // Split statements by `;` outside quotes
        let mut stmts = Vec::new();
        let mut cur = String::new();
        let mut in_str = false;
        for ch in data_body.chars() {
            if ch == '\'' {
                in_str = !in_str;
            }
            if ch == ';' && !in_str {
                let tr = cur.trim();
                if !tr.is_empty() {
                    stmts.push(tr.to_string());
                }
                cur.clear();
            } else {
                cur.push(ch);
            }
        }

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
                        .unwrap_or_else(|| {
                            if z_axis.x.abs() < 0.9 {
                                Vec3::X
                            } else {
                                Vec3::Y
                            }
                        });
                    let x_axis = (raw_x - z_axis * raw_x.dot(z_axis)).normalize_or_zero();
                    let x_axis = if x_axis.length_squared() > 0.0 {
                        x_axis
                    } else {
                        Vec3::X
                    };
                    placements.insert(id, (origin, z_axis, x_axis));
                }
            }
        }

        Self {
            entities,
            points,
            vertices,
            placements,
        }
    }

    fn detect_unit(&self, raw_text: &str) -> Option<CadLengthUnit> {
        let upper = raw_text.to_ascii_uppercase();
        if upper.contains("CONVERSION_BASED_UNIT('INCH'")
            || upper.contains("CONVERSION_BASED_UNIT( 'INCH'")
        {
            return Some(CadLengthUnit::Inches);
        }
        if upper.contains("SI_UNIT(.MILLI.,.METRE.)")
            || upper.contains("SI_UNIT( .MILLI. , .METRE. )")
            || upper.contains("SI_UNIT(.MILLI., .METRE.)")
        {
            return Some(CadLengthUnit::Millimeters);
        }
        if upper.contains("SI_UNIT($,.METRE.)") || upper.contains("SI_UNIT( $ , .METRE. )") {
            return Some(CadLengthUnit::Meters);
        }
        None
    }

    /// Evaluates an `EDGE_CURVE` into an ordered polyline from start to end.
    fn sample_edge_curve(&self, edge_id: u64, same_sense_override: bool) -> Vec<Vec3> {
        let Some(ent) = self.entities.get(&edge_id) else {
            return Vec::new();
        };
        if ent.kind != "EDGE_CURVE" {
            return Vec::new();
        }
        let args = split_step_args(&ent.args_raw);
        if args.len() < 4 {
            return Vec::new();
        }
        let Some(p_start) = parse_step_ref(&args[1]).and_then(|v| self.vertices.get(&v).copied())
        else {
            return Vec::new();
        };
        let Some(p_end) = parse_step_ref(&args[2]).and_then(|v| self.vertices.get(&v).copied())
        else {
            return Vec::new();
        };
        let curve_id = parse_step_ref(&args[3]);
        let edge_same_sense = args.get(4).map(|s| parse_step_bool(s)).unwrap_or(true);

        let mut pts = Vec::new();
        if let Some(cid) = curve_id {
            if let Some(cent) = self.entities.get(&cid) {
                match cent.kind.as_str() {
                    "CIRCLE" => {
                        let cargs = split_step_args(&cent.args_raw);
                        if cargs.len() >= 3 {
                            if let (Some(ax_id), Ok(radius)) =
                                (parse_step_ref(&cargs[1]), cargs[2].parse::<f32>())
                            {
                                if let Some(&(origin, z_ax, x_ax)) = self.placements.get(&ax_id) {
                                    let y_ax = z_ax.cross(x_ax).normalize_or_zero();
                                    let segs = 24usize;
                                    if p_start.distance(p_end) < (radius * 1e-3).max(1e-5) {
                                        // Full 360° circular edge
                                        for k in 0..segs {
                                            let ang =
                                                std::f32::consts::TAU * (k as f32) / (segs as f32);
                                            pts.push(
                                                origin
                                                    + (x_ax * ang.cos() + y_ax * ang.sin())
                                                        * radius,
                                            );
                                        }
                                    } else {
                                        let v0 = p_start - origin;
                                        let v1 = p_end - origin;
                                        let a0 = v0.dot(y_ax).atan2(v0.dot(x_ax));
                                        let a1 = v1.dot(y_ax).atan2(v1.dot(x_ax));
                                        let mut da = a1 - a0;
                                        if edge_same_sense {
                                            if da <= 0.0 {
                                                da += std::f32::consts::TAU;
                                            }
                                        } else if da >= 0.0 {
                                            da -= std::f32::consts::TAU;
                                        }
                                        let arc_segs = ((da.abs() / std::f32::consts::TAU)
                                            * segs as f32)
                                            .ceil()
                                            .clamp(4.0, 24.0)
                                            as usize;
                                        for k in 0..=arc_segs {
                                            let ang = a0 + da * (k as f32) / (arc_segs as f32);
                                            pts.push(
                                                origin
                                                    + (x_ax * ang.cos() + y_ax * ang.sin())
                                                        * radius,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "B_SPLINE_CURVE_WITH_KNOTS" | "B_SPLINE_CURVE" => {
                        let cargs = split_step_args(&cent.args_raw);
                        if cargs.len() >= 3 {
                            let ctrl_ids = parse_step_ref_list(&cargs[2]);
                            let ctrls: Vec<Vec3> = ctrl_ids
                                .into_iter()
                                .filter_map(|pid| self.points.get(&pid).copied())
                                .collect();
                            if ctrls.len() >= 2 {
                                pts = ctrls;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if pts.is_empty() {
            pts.push(p_start);
            pts.push(p_end);
        }
        if !same_sense_override {
            pts.reverse();
        }
        pts
    }

    fn extract_loop(&self, loop_id: u64) -> Vec<Vec3> {
        let Some(ent) = self.entities.get(&loop_id) else {
            return Vec::new();
        };
        if ent.kind == "POLY_LOOP" {
            let args = split_step_args(&ent.args_raw);
            if args.len() >= 2 {
                return parse_step_ref_list(&args[1])
                    .into_iter()
                    .filter_map(|pid| self.points.get(&pid).copied())
                    .collect();
            }
            return Vec::new();
        }
        if ent.kind != "EDGE_LOOP" {
            return Vec::new();
        }
        let args = split_step_args(&ent.args_raw);
        if args.len() < 2 {
            return Vec::new();
        }
        let oe_ids = parse_step_ref_list(&args[1]);
        let mut loop_pts = Vec::new();
        for oe_id in oe_ids {
            let Some(oe) = self.entities.get(&oe_id) else {
                continue;
            };
            if oe.kind != "ORIENTED_EDGE" {
                continue;
            }
            let oargs = split_step_args(&oe.args_raw);
            if oargs.len() < 4 {
                continue;
            }
            let Some(ec_id) = parse_step_ref(&oargs[3]) else {
                continue;
            };
            let orient = oargs.get(4).map(|s| parse_step_bool(s)).unwrap_or(true);
            let seg = self.sample_edge_curve(ec_id, orient);
            for p in seg {
                if loop_pts
                    .last()
                    .map(|prev: &Vec3| prev.distance_squared(p) > 1e-10)
                    .unwrap_or(true)
                {
                    loop_pts.push(p);
                }
            }
        }
        clean_loop(&loop_pts)
    }

    fn tessellate_advanced_face(&self, face_id: u64, mesh: &mut TriMesh) {
        let Some(ent) = self.entities.get(&face_id) else {
            return;
        };
        if ent.kind != "ADVANCED_FACE" && ent.kind != "FACE_SURFACE" {
            return;
        }
        let args = split_step_args(&ent.args_raw);
        if args.len() < 3 {
            return;
        }
        let bound_ids = parse_step_ref_list(&args[1]);
        let surf_kind = parse_step_ref(&args[2])
            .and_then(|sid| self.entities.get(&sid))
            .map(|se| se.kind.as_str())
            .unwrap_or("");
        let same_sense = args.get(3).map(|s| parse_step_bool(s)).unwrap_or(true);

        let mut outer_loops: Vec<Vec<Vec3>> = Vec::new();
        let mut all_loops: Vec<Vec<Vec3>> = Vec::new();
        for bid in bound_ids {
            let Some(bent) = self.entities.get(&bid) else {
                continue;
            };
            let bargs = split_step_args(&bent.args_raw);
            if bargs.len() < 2 {
                continue;
            }
            let Some(lid) = parse_step_ref(&bargs[1]) else {
                continue;
            };
            let b_orient = bargs.get(2).map(|s| parse_step_bool(s)).unwrap_or(true);
            let mut lpts = self.extract_loop(lid);
            if !b_orient {
                lpts.reverse();
            }
            if lpts.len() >= 3 {
                if bent.kind == "FACE_OUTER_BOUND" {
                    outer_loops.push(lpts.clone());
                }
                all_loops.push(lpts);
            }
        }

        if (surf_kind == "CYLINDRICAL_SURFACE" || surf_kind == "CONICAL_SURFACE")
            && all_loops.len() >= 2
        {
            stitch_loops_into(mesh, &all_loops[0], &all_loops[1]);
            return;
        }

        if !outer_loops.is_empty() {
            for lp in &outer_loops {
                triangulate_polygon_into(mesh, lp, !same_sense);
            }
        } else if let Some(first) = all_loops.first() {
            triangulate_polygon_into(mesh, first, !same_sense);
        }
    }

    fn tessellate_shell(&self, shell_id: u64) -> TriMesh {
        let mut mesh = TriMesh::new();
        let Some(ent) = self.entities.get(&shell_id) else {
            return mesh;
        };
        let args = split_step_args(&ent.args_raw);
        if args.len() < 2 {
            return mesh;
        }
        for fid in parse_step_ref_list(&args[1]) {
            self.tessellate_advanced_face(fid, &mut mesh);
        }
        mesh
    }
}

/// Parses an ISO 10303-21 STEP (`.step`/`.stp`) file into one or more named 3D solid meshes.
pub fn parse_step(text: &str) -> anyhow::Result<ParsedCadAssembly> {
    if !text.contains("ISO-10303-21") && !text.contains("DATA;") {
        anyhow::bail!("유효한 ISO-10303-21 STEP 파일 헤더를 찾을 수 없습니다");
    }
    let doc = StepDoc::parse(text);
    let detected_unit = doc.detect_unit(text);
    let entity_count = doc.entities.len();

    let mut solids: Vec<ImportedCadSolid> = Vec::new();
    let mut visited_shells: HashMap<u64, bool> = HashMap::new();

    // 1. Extract named MANIFOLD_SOLID_BREP solids first
    let mut brep_ids: Vec<u64> = doc
        .entities
        .iter()
        .filter(|(_, e)| e.kind == "MANIFOLD_SOLID_BREP")
        .map(|(&id, _)| id)
        .collect();
    brep_ids.sort_unstable();

    for (idx, bid) in brep_ids.into_iter().enumerate() {
        let ent = &doc.entities[&bid];
        let args = split_step_args(&ent.args_raw);
        let raw_name = args.first().map(|s| unquote_step(s)).unwrap_or_default();
        let name = if raw_name.trim().is_empty() || raw_name == "NONE" {
            format!("STEP_Solid_{}", idx + 1)
        } else {
            raw_name
        };
        if let Some(shell_id) = args.get(1).and_then(|s| parse_step_ref(s)) {
            visited_shells.insert(shell_id, true);
            let mut mesh = doc.tessellate_shell(shell_id);
            if !mesh.indices.is_empty() {
                mesh.recompute_normals();
                solids.push(ImportedCadSolid { name, mesh });
            }
        }
    }

    // 2. Remaining CLOSED_SHELL / OPEN_SHELL not bound to a MANIFOLD_SOLID_BREP
    let mut shell_ids: Vec<u64> = doc
        .entities
        .iter()
        .filter(|(&id, e)| {
            (e.kind == "CLOSED_SHELL" || e.kind == "OPEN_SHELL")
                && !visited_shells.contains_key(&id)
        })
        .map(|(&id, _)| id)
        .collect();
    shell_ids.sort_unstable();

    for (idx, sid) in shell_ids.into_iter().enumerate() {
        let ent = &doc.entities[&sid];
        let args = split_step_args(&ent.args_raw);
        let raw_name = args.first().map(|s| unquote_step(s)).unwrap_or_default();
        let name = if raw_name.trim().is_empty() || raw_name == "NONE" {
            format!("STEP_Shell_{}", idx + 1)
        } else {
            raw_name
        };
        let mut mesh = doc.tessellate_shell(sid);
        if !mesh.indices.is_empty() {
            mesh.recompute_normals();
            solids.push(ImportedCadSolid { name, mesh });
        }
    }

    // 3. Fallback: standalone ADVANCED_FACEs
    if solids.is_empty() {
        let mut mesh = TriMesh::new();
        let mut face_ids: Vec<u64> = doc
            .entities
            .iter()
            .filter(|(_, e)| e.kind == "ADVANCED_FACE" || e.kind == "FACE_SURFACE")
            .map(|(&id, _)| id)
            .collect();
        face_ids.sort_unstable();
        for fid in face_ids {
            doc.tessellate_advanced_face(fid, &mut mesh);
        }
        if !mesh.indices.is_empty() {
            mesh.recompute_normals();
            solids.push(ImportedCadSolid {
                name: "STEP_Part".into(),
                mesh,
            });
        }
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
    param_data_ptr: usize,
    param_line_count: usize,
    label: String,
}

fn parse_iges_hollerith_or_str(s: &str) -> String {
    let t = s.trim();
    if let Some(h_pos) = t.find('H') {
        if t[..h_pos].trim().parse::<usize>().is_ok() {
            return t[h_pos + 1..].to_string();
        }
    }
    t.to_string()
}

fn bspline_basis(i: usize, p: usize, u: f64, knots: &[f64]) -> f64 {
    if p == 0 {
        let last_knot = knots.last().copied().unwrap_or(1.0);
        if (knots[i] <= u && u < knots[i + 1])
            || ((u - last_knot).abs() < 1e-9
                && knots[i] < knots[i + 1]
                && (knots[i + 1] - last_knot).abs() < 1e-9)
        {
            1.0
        } else {
            0.0
        }
    } else {
        let d1 = knots[i + p] - knots[i];
        let d2 = knots[i + p + 1] - knots[i + 1];
        let mut val = 0.0;
        if d1.abs() > 1e-12 {
            val += ((u - knots[i]) / d1) * bspline_basis(i, p - 1, u, knots);
        }
        if d2.abs() > 1e-12 {
            val += ((knots[i + p + 1] - u) / d2) * bspline_basis(i + 1, p - 1, u, knots);
        }
        val
    }
}

/// Evaluates an IGES Type 128 Rational B-Spline Surface into triangles inside `mesh`.
fn tessellate_iges_type128(params: &[f64], mesh: &mut TriMesh) {
    // IGES 128 layout:
    // [0]=128, [1]=K1 (n_u-1), [2]=K2 (n_v-1), [3]=M1 (deg u), [4]=M2 (deg v),
    // [5..10]=PROP1..PROP5,
    // knots_u: K1+M1+2 values, knots_v: K2+M2+2 values,
    // weights: (K1+1)*(K2+1) values,
    // ctrl_pts: 3*(K1+1)*(K2+1) values,
    // U0, U1, V0, V1
    if params.len() < 16 {
        return;
    }
    let k1 = params[1].max(0.0) as usize;
    let k2 = params[2].max(0.0) as usize;
    let m1 = params[3].max(0.0) as usize;
    let m2 = params[4].max(0.0) as usize;
    let nu = k1 + 1;
    let nv = k2 + 1;
    let n_ku = k1 + m1 + 2;
    let n_kv = k2 + m2 + 2;
    let n_ctrl = nu * nv;

    let mut off = 10usize;
    if params.len() < off + n_ku + n_kv + n_ctrl + 3 * n_ctrl {
        return;
    }
    let knots_u = &params[off..off + n_ku];
    off += n_ku;
    let knots_v = &params[off..off + n_kv];
    off += n_kv;
    let weights = &params[off..off + n_ctrl];
    off += n_ctrl;
    let mut ctrl = Vec::with_capacity(n_ctrl);
    for c in 0..n_ctrl {
        ctrl.push([
            params[off + 3 * c],
            params[off + 3 * c + 1],
            params[off + 3 * c + 2],
        ]);
    }
    off += 3 * n_ctrl;
    let u0 = params.get(off).copied().unwrap_or(knots_u[m1]);
    let u1 = params.get(off + 1).copied().unwrap_or(knots_u[nu]);
    let v0 = params.get(off + 2).copied().unwrap_or(knots_v[m2]);
    let v1 = params.get(off + 3).copied().unwrap_or(knots_v[nv]);

    let su = (nu * 3).clamp(4, 16);
    let sv = (nv * 3).clamp(4, 16);
    let mut grid = Vec::with_capacity((su + 1) * (sv + 1));

    for iu in 0..=su {
        let u = u0 + (u1 - u0) * (iu as f64 / su as f64);
        let bu: Vec<f64> = (0..nu).map(|i| bspline_basis(i, m1, u, knots_u)).collect();
        for iv in 0..=sv {
            let v = v0 + (v1 - v0) * (iv as f64 / sv as f64);
            let bv: Vec<f64> = (0..nv).map(|j| bspline_basis(j, m2, v, knots_v)).collect();
            let mut num = [0.0_f64; 3];
            let mut den = 0.0_f64;
            for (j, &bv_j) in bv.iter().enumerate() {
                for (i, &bu_i) in bu.iter().enumerate() {
                    let idx = i + j * nu;
                    let w = bu_i * bv_j * weights[idx];
                    num[0] += w * ctrl[idx][0];
                    num[1] += w * ctrl[idx][1];
                    num[2] += w * ctrl[idx][2];
                    den += w;
                }
            }
            let pt = if den.abs() > 1e-12 {
                [
                    (num[0] / den) as f32,
                    (num[1] / den) as f32,
                    (num[2] / den) as f32,
                ]
            } else {
                [0.0; 3]
            };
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
}

/// Parses an IGES (`.iges`/`.igs`) CAD file into named 3D solid/surface meshes.
pub fn parse_iges(text: &str) -> anyhow::Result<ParsedCadAssembly> {
    let mut g_buf = String::new();
    let mut d_lines: Vec<(usize, String)> = Vec::new();
    let mut p_lines: HashMap<usize, String> = HashMap::new();

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.len() < 73 {
            continue;
        }
        let sec = line.as_bytes()[72] as char;
        let seq = line[73..].trim().parse::<usize>().unwrap_or(0);
        match sec {
            'G' => g_buf.push_str(&line[..72]),
            'D' => d_lines.push((seq, line[..72].to_string())),
            'P' => {
                p_lines.insert(seq, line[..64].trim().to_string());
            }
            _ => {}
        }
    }

    if d_lines.is_empty() {
        anyhow::bail!("유효한 IGES Directory Entry(D 섹션)를 찾을 수 없습니다");
    }

    // Parse Global section delimiters & Units Flag (field 15, 1-indexed)
    let mut param_delim = ',';
    let mut record_delim = ';';
    let g_trimmed = g_buf.trim();
    if let Some(after) = g_trimmed.strip_prefix("1H") {
        if let Some(ch) = after.chars().next() {
            param_delim = ch;
        }
    }
    let g_fields: Vec<&str> = g_trimmed.split(param_delim).collect();
    if let Some(f1) = g_fields.get(1) {
        let s = parse_iges_hollerith_or_str(f1);
        if let Some(ch) = s.chars().next() {
            record_delim = ch;
        }
    }
    let detected_unit = g_fields
        .get(14)
        .and_then(|s| s.trim().parse::<u32>().ok())
        .and_then(|u| match u {
            1 => Some(CadLengthUnit::Inches),
            2 => Some(CadLengthUnit::Millimeters),
            6 => Some(CadLengthUnit::Meters),
            _ => None,
        });

    // Pair odd/even Directory Entry lines
    let mut entries: Vec<IgesDirEntry> = Vec::new();
    let mut idx = 0;
    while idx + 1 < d_lines.len() {
        let l1 = &d_lines[idx].1;
        let l2 = &d_lines[idx + 1].1;
        let entity_type = l1
            .get(0..8)
            .unwrap_or("")
            .trim()
            .parse::<u32>()
            .unwrap_or(0);
        let param_data_ptr = l1
            .get(8..16)
            .unwrap_or("")
            .trim()
            .parse::<usize>()
            .unwrap_or(0);
        let param_line_count = l2
            .get(24..32)
            .unwrap_or("")
            .trim()
            .parse::<usize>()
            .unwrap_or(1);
        let label = l2.get(56..64).unwrap_or("").trim().to_string();
        entries.push(IgesDirEntry {
            entity_type,
            param_data_ptr,
            param_line_count: param_line_count.max(1),
            label,
        });
        idx += 2;
    }

    let mut mesh = TriMesh::new();
    let mut loose_points: Vec<Vec3> = Vec::new();

    for entry in &entries {
        let mut p_str = String::new();
        for offset in 0..entry.param_line_count {
            if let Some(pl) = p_lines.get(&(entry.param_data_ptr + offset)) {
                p_str.push_str(pl);
            }
        }
        let body = p_str.split(record_delim).next().unwrap_or(&p_str);
        let nums: Vec<f64> = body
            .split(param_delim)
            .filter_map(|tok| tok.trim().replace('D', "E").parse::<f64>().ok())
            .collect();

        match entry.entity_type {
            128 => {
                // Rational B-Spline Surface (NURBS)
                tessellate_iges_type128(&nums, &mut mesh);
            }
            106 => {
                // Copious Data (Form 11/12/63: 3D polyline or planar closed loop)
                if nums.len() >= 5 {
                    let ip = nums[1] as i32;
                    let n_pts = nums[2] as usize;
                    let mut pts = Vec::with_capacity(n_pts);
                    if ip == 1 && nums.len() >= 4 + 2 * n_pts {
                        let zt = nums[3] as f32;
                        for k in 0..n_pts {
                            pts.push(Vec3::new(
                                nums[4 + 2 * k] as f32,
                                nums[4 + 2 * k + 1] as f32,
                                zt,
                            ));
                        }
                    } else if ip == 2 && nums.len() >= 3 + 3 * n_pts {
                        for k in 0..n_pts {
                            pts.push(Vec3::new(
                                nums[3 + 3 * k] as f32,
                                nums[3 + 3 * k + 1] as f32,
                                nums[3 + 3 * k + 2] as f32,
                            ));
                        }
                    }
                    loose_points.extend_from_slice(&pts);
                    if pts.len() >= 3 {
                        triangulate_polygon_into(&mut mesh, &pts, false);
                    }
                }
            }
            110 => {
                // 3D Line segment: collect endpoints for fallback bounding solid if needed
                if nums.len() >= 7 {
                    loose_points.push(Vec3::new(nums[1] as f32, nums[2] as f32, nums[3] as f32));
                    loose_points.push(Vec3::new(nums[4] as f32, nums[5] as f32, nums[6] as f32));
                }
            }
            _ => {}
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

    Ok(ParsedCadAssembly {
        format: CadFormat::Iges,
        detected_unit,
        solids: vec![ImportedCadSolid {
            name: solid_name,
            mesh,
        }],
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
}
