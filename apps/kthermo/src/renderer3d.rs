//! Hardware-accelerated `wgpu` 3D Thermal Field Renderer (`wgpu 29`):
//! - Scientific colormaps (Ironbow, Turbo, Inferno, Viridis, Coolwarm)
//! - Isotherm contour lines directly on 3D surfaces
//! - Interactive X/Y/Z cross-section slicing plane with two-sided lighting
//! - Heat-flux 3D vector arrows (`q'' = -k \nabla T`) & reference coordinate grid
//! - Offscreen PNG capture (`capture_png_bytes`) for MCP `capture_thermal_viewport` and headless tests!

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use kthermo_core::solver3d::ThermalSolution3D;
use kthermo_core::ColormapKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldMode3D {
    Temperature,
    HeatFlux,
    ThermalStress,
    DeltaT,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceAxis {
    None,
    X,
    Y,
    Z,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ThermalVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub scalar_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Interactive 3D flow visualization style controls (density, thickness, speed, particles, pulses).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowVizSettings {
    /// Streamline density multiplier (`0.35..=1.50`, default `1.0`).
    pub density: f32,
    /// Streamtube, dart, and particle thickness scale (`0.45..=2.20`, default `1.0`).
    pub thickness: f32,
    /// Animated comet pulse & particle advection speed multiplier (`0.25..=2.50`, default `1.0`).
    pub speed: f32,
    /// Render real-time advected 3D luminous particles & curved comet wake trails.
    pub show_particles: bool,
    /// Render animated luminous comet pulses traveling along streamtubes.
    pub show_pulses: bool,
}

impl Default for FlowVizSettings {
    fn default() -> Self {
        Self {
            density: 1.0,
            thickness: 1.0,
            speed: 1.0,
            show_particles: true,
            show_pulses: true,
        }
    }
}

impl FlowVizSettings {
    pub fn is_default(&self) -> bool {
        (self.density - 1.0).abs() < 0.01
            && (self.thickness - 1.0).abs() < 0.01
            && (self.speed - 1.0).abs() < 0.01
            && self.show_particles
            && self.show_pulses
    }
}

/// Vertex for 3D shaded cylindrical streamtubes & sculpted directional arrowhead cones.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FlowVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    /// `x` = normalized arc length `0..=1`, `y` = flow kind + staggered phase offset
    pub flow_uv: [f32; 2],
}

/// Vertex for real-time advected 3D luminous optical particles & curved comet wake ribbons.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ParticleVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
    /// `kind < 0.5`: billboard quad coords `[-1..1] x [-1..1]`; `kind >= 0.5`: `[t_along 0..1, v_across -1..1]`
    pub uv: [f32; 2],
    /// `0.0` = optical radiant pearl orb, `1.0` = curved tapered comet wake ribbon
    pub kind: f32,
}

const MAX_PARTICLE_VERTS: usize = 24_576;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GlobalsUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    /// `xyz` = clip plane normal, `w` = max signed coord (`dot(pos, xyz) > w` discards when `params.x > 0.5`)
    clip_plane: [f32; 4],
    /// `x` = clip_enabled, `y` = isotherms_enabled, `z` = num_isotherm_bands, `w` = mesh_alpha
    params: [f32; 4],
    /// `x` = flow_anim_time_s, `y` = flow_opacity, `z` = pulse_strength, `w` = pulse_freq
    flow_params: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
    /// Distance that shows the whole model; zoom limits and clip planes scale with it.
    pub fit_distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 0.015),
            yaw: -0.68,
            pitch: 0.52,
            distance: 0.19,
            fov_y_rad: 42.0_f32.to_radians(),
            fit_distance: 0.19,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraViewPreset {
    Iso,
    Top,
    Front,
    Right,
}

impl OrbitCamera {
    pub fn fit_bounds(&mut self, min_b: [f32; 3], max_b: [f32; 3]) {
        let mn = Vec3::from_array(min_b);
        let mx = Vec3::from_array(max_b);
        self.target = 0.5 * (mn + mx);
        let radius = (0.5 * (mx - mn)).length();
        let radius = if radius.is_finite() {
            radius.max(1e-5)
        } else {
            0.05
        };
        // Slightly more than radius / sin(fov / 2): the whole bounding sphere is visible.
        self.fit_distance = radius * 2.85;
        self.distance = self.fit_distance;
    }

    /// Multiplies the distance by `factor`, within limits that suit the size of the model.
    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.distance =
                (self.distance * factor).clamp(0.05 * self.fit_distance, 20.0 * self.fit_distance);
        }
    }

    pub fn set_preset(&mut self, preset: CameraViewPreset) {
        match preset {
            CameraViewPreset::Iso => {
                self.yaw = -0.68;
                self.pitch = 0.52;
            }
            CameraViewPreset::Top => {
                self.yaw = 0.0;
                self.pitch = 1.54;
            }
            CameraViewPreset::Front => {
                self.yaw = 0.0;
                self.pitch = 0.02;
            }
            CameraViewPreset::Right => {
                self.yaw = -std::f32::consts::FRAC_PI_2;
                self.pitch = 0.02;
            }
        }
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        // Z-up engineering coordinate system (matching Kreate!)
        self.target + self.distance * Vec3::new(cp * sy, -cp * cy, sp)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye();
        let view = Mat4::look_at_rh(eye, self.target, Vec3::Z);
        let near = self.distance * 0.01;
        let far = (self.distance * 25.0).max(self.fit_distance * 6.0);
        // The field of view applies to the shorter side, or a portrait phone would crop the model.
        let aspect = aspect.max(0.1);
        let half = (0.5 * self.fov_y_rad).tan() / aspect.min(1.0);
        let proj = Mat4::perspective_rh(2.0 * half.atan(), aspect, near, far);
        proj * view
    }

    /// Computes a world-space pick ray `(origin, unit_dir)` from normalized screen coords `(nx, ny)` in `0..=1`.
    pub fn screen_ray(&self, aspect: f32, nx: f32, ny: f32) -> (Vec3, Vec3) {
        let ndc_x = nx * 2.0 - 1.0;
        let ndc_y = 1.0 - ny * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let p_near = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let p_far = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near_w = p_near.truncate() / p_near.w.abs().max(1e-6) * p_near.w.signum();
        let far_w = p_far.truncate() / p_far.w.abs().max(1e-6) * p_far.w.signum();
        let dir = (far_w - near_w).normalize_or_zero();
        (self.eye(), dir)
    }

    /// Projects a 3D world-space point `[x, y, z]` to normalized screen coordinates `(nx, ny)` in `0.0..=1.0`.
    pub fn project_to_screen(&self, aspect: f32, world_pos: [f32; 3]) -> Option<(f32, f32)> {
        let clip =
            self.view_proj(aspect) * Vec4::new(world_pos[0], world_pos[1], world_pos[2], 1.0);
        if clip.w <= 1e-9 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        let nx = (ndc.x * 0.5 + 0.5).clamp(0.0, 1.0);
        let ny = (0.5 - ndc.y * 0.5).clamp(0.0, 1.0);
        Some((nx, ny))
    }
}

/// Interactive 3D surface ray-pick reading at the exact clicked triangle point.
#[derive(Clone, Debug)]
pub struct PickedSurfacePoint {
    pub pos_m: [f32; 3],
    pub temp_c: f32,
    pub flux_w_m2: f32,
    pub stress_mpa: f32,
}

/// Performs exact Möller–Trumbore ray-triangle intersection against `sol.combined_mesh`
/// and barycentrically interpolates temperature, heat flux, and thermal stress at the hit point.
pub fn pick_surface_point(
    camera: &OrbitCamera,
    aspect: f32,
    nx: f32,
    ny: f32,
    sol: &ThermalSolution3D,
    transient_frame: Option<usize>,
) -> Option<PickedSurfacePoint> {
    pick_surface_point_ex(
        camera,
        aspect,
        nx,
        ny,
        sol,
        None,
        transient_frame,
        SliceAxis::None,
        1.0,
    )
}

/// Möller–Trumbore intersection returning `(t, u, v)`.
///
/// Computed in `f64` and with a tolerance relative to the triangle: the determinant scales with
/// the triangle's area, so a fixed cutoff would make the sub-0.1 mm facets of small parts
/// (areas of 1e-10 m²) impossible to pick.
fn ray_triangle(ray_o: Vec3, ray_d: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<(f32, f32, f32)> {
    let (o, d, v0) = (ray_o.as_dvec3(), ray_d.as_dvec3(), v0.as_dvec3());
    let e1 = v1.as_dvec3() - v0;
    let e2 = v2.as_dvec3() - v0;
    let pvec = d.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() <= 1e-9 * e1.length() * e2.length() {
        return None;
    }
    let tvec = o - v0;
    let u = tvec.dot(pvec) / det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = d.dot(qvec) / det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    Some(((e2.dot(qvec) / det) as f32, u as f32, v as f32))
}

/// Clip-plane-aware and display-mesh-aware Möller–Trumbore 3D surface ray-picking.
#[allow(clippy::too_many_arguments)]
pub fn pick_surface_point_ex(
    camera: &OrbitCamera,
    aspect: f32,
    nx: f32,
    ny: f32,
    sol: &ThermalSolution3D,
    override_mesh: Option<&kthermo_core::mesh3d::TriMesh>,
    transient_frame: Option<usize>,
    slice_axis: SliceAxis,
    slice_frac: f32,
) -> Option<PickedSurfacePoint> {
    let (ray_o, ray_d) = camera.screen_ray(aspect, nx, ny);
    let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
    let temps: &[f32] = transient_frame
        .and_then(|fi| sol.transient_frames.get(fi))
        .map(|f| f.vertex_temps_k.as_slice())
        .unwrap_or(sol.vertex_temps_k.as_slice());

    let (mn, mx) = (sol.grid_min, sol.grid_max);
    let clip_test = |pos: Vec3| -> bool {
        match slice_axis {
            SliceAxis::None => false,
            SliceAxis::X => pos.x > mn[0] + slice_frac.clamp(0.02, 1.0) * (mx[0] - mn[0]),
            SliceAxis::Y => pos.y > mn[1] + slice_frac.clamp(0.02, 1.0) * (mx[1] - mn[1]),
            SliceAxis::Z => pos.z > mn[2] + slice_frac.clamp(0.02, 1.0) * (mx[2] - mn[2]),
        }
    };

    let min_t = 1e-6 * camera.distance;
    let mut best_t = f32::INFINITY;
    let mut best_hit: Option<PickedSurfacePoint> = None;

    for &[i0, i1, i2] in &mesh.indices {
        let (Some(&p0), Some(&p1), Some(&p2)) = (
            mesh.positions.get(i0 as usize),
            mesh.positions.get(i1 as usize),
            mesh.positions.get(i2 as usize),
        ) else {
            continue;
        };
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        let Some((t, u, v)) = ray_triangle(ray_o, ray_d, v0, v1, v2) else {
            continue;
        };
        if t > min_t && t < best_t {
            let w0 = 1.0 - u - v;
            let hit_pos = v0 * w0 + v1 * u + v2 * v;
            if clip_test(hit_pos) {
                continue;
            }
            best_t = t;
            let interp = |arr: &[f32]| -> f32 {
                let a = arr.get(i0 as usize).copied().unwrap_or(0.0);
                let b = arr.get(i1 as usize).copied().unwrap_or(0.0);
                let c = arr.get(i2 as usize).copied().unwrap_or(0.0);
                a * w0 + b * u + c * v
            };
            best_hit = Some(PickedSurfacePoint {
                pos_m: hit_pos.to_array(),
                temp_c: interp(temps) - 273.15,
                flux_w_m2: interp(&sol.vertex_flux_w_m2),
                stress_mpa: interp(&sol.vertex_stress_mpa),
            });
        }
    }
    best_hit
}

/// Result of directly clicking a 3D body face in the viewport for interactive Boundary Condition assignment.
#[derive(Clone, Debug)]
pub struct PickedBodyFace {
    pub body_idx: usize,
    pub body_name: String,
    pub face_side: kthermo_core::mesh3d::FaceSide,
    pub pos_m: [f32; 3],
}

/// Ray-casts against all individual bodies in `scene` and identifies the exact clicked `(body_idx, FaceSide)`.
pub fn pick_body_face(
    camera: &OrbitCamera,
    aspect: f32,
    nx: f32,
    ny: f32,
    scene: &kthermo_core::mesh3d::ThermalScene3D,
) -> Option<PickedBodyFace> {
    pick_body_face_ex(camera, aspect, nx, ny, scene, &[], SliceAxis::None, 1.0)
}

/// Visibility- and clip-plane-aware 3D body & face picker for interactive in-viewport part manipulation.
#[allow(clippy::too_many_arguments)]
pub fn pick_body_face_ex(
    camera: &OrbitCamera,
    aspect: f32,
    nx: f32,
    ny: f32,
    scene: &kthermo_core::mesh3d::ThermalScene3D,
    hidden_bodies: &[bool],
    slice_axis: SliceAxis,
    slice_frac: f32,
) -> Option<PickedBodyFace> {
    let (ray_o, ray_d) = camera.screen_ray(aspect, nx, ny);
    let (mn, mx) = scene.bounds();
    let clip_test = |pos: Vec3| -> bool {
        match slice_axis {
            SliceAxis::None => false,
            SliceAxis::X => pos.x > mn[0] + slice_frac.clamp(0.02, 1.0) * (mx[0] - mn[0]),
            SliceAxis::Y => pos.y > mn[1] + slice_frac.clamp(0.02, 1.0) * (mx[1] - mn[1]),
            SliceAxis::Z => pos.z > mn[2] + slice_frac.clamp(0.02, 1.0) * (mx[2] - mn[2]),
        }
    };

    let min_t = 1e-6 * camera.distance;
    let mut best_t = f32::INFINITY;
    let mut best: Option<PickedBodyFace> = None;

    for (bi, body) in scene.bodies.iter().enumerate() {
        if hidden_bodies.get(bi).copied().unwrap_or(false) {
            continue;
        }
        let mesh = &body.mesh;
        for &[i0, i1, i2] in &mesh.indices {
            let (Some(&p0), Some(&p1), Some(&p2)) = (
                mesh.positions.get(i0 as usize),
                mesh.positions.get(i1 as usize),
                mesh.positions.get(i2 as usize),
            ) else {
                continue;
            };
            let v0 = Vec3::from_array(p0);
            let v1 = Vec3::from_array(p1);
            let v2 = Vec3::from_array(p2);
            let Some((t, _, _)) = ray_triangle(ray_o, ray_d, v0, v1, v2) else {
                continue;
            };
            if t > min_t && t < best_t {
                let hit_pos = ray_o + ray_d * t;
                if clip_test(hit_pos) {
                    continue;
                }
                best_t = t;
                let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
                let face_side = if ax >= ay && ax >= az {
                    if n.x >= 0.0 {
                        kthermo_core::mesh3d::FaceSide::PosX
                    } else {
                        kthermo_core::mesh3d::FaceSide::NegX
                    }
                } else if ay >= ax && ay >= az {
                    if n.y >= 0.0 {
                        kthermo_core::mesh3d::FaceSide::PosY
                    } else {
                        kthermo_core::mesh3d::FaceSide::NegY
                    }
                } else if n.z >= 0.0 {
                    kthermo_core::mesh3d::FaceSide::PosZ
                } else {
                    kthermo_core::mesh3d::FaceSide::NegZ
                };
                best = Some(PickedBodyFace {
                    body_idx: bi,
                    body_name: body.name.clone(),
                    face_side,
                    pos_m: hit_pos.to_array(),
                });
            }
        }
    }
    best
}

const SHADER_WGSL: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    clip_plane: vec4<f32>,
    params: vec4<f32>,
    flow_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_globals: Globals;

struct MeshIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) scalar_norm: f32,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) scalar_norm: f32,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var out: MeshOut;
    out.clip_pos = u_globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_nrm = in.normal;
    out.color = in.color;
    out.scalar_norm = in.scalar_norm;
    return out;
}

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if u_globals.params.x > 0.5 {
        let d = dot(in.world_pos, u_globals.clip_plane.xyz);
        if d > u_globals.clip_plane.w {
            discard;
        }
    }

    var n = normalize(in.world_nrm);
    if !front {
        n = -n;
    }
    let v = normalize(u_globals.eye_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.48, -0.55, 0.68));
    let l2 = normalize(vec3<f32>(-0.62, 0.45, 0.35));

    let ndl1 = max(dot(n, l1), 0.0);
    let ndl2 = max(dot(n, l2), 0.0);
    let h1 = normalize(l1 + v);
    let spec = pow(max(dot(n, h1), 0.0), 36.0) * 0.18;
    let hemi = 0.38 + 0.12 * (0.5 * n.z + 0.5);
    let shade = hemi + 0.50 * ndl1 + 0.18 * ndl2;

    // Linearize vertex sRGB color so hardware Rgba8UnormSrgb encodes once accurately
    let base_lin = pow(clamp(in.color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    var lit = base_lin * shade + vec3<f32>(spec);

    // Crisp anti-aliased isotherm contour lines
    if u_globals.params.y > 0.5 {
        let bands = max(u_globals.params.z, 4.0);
        let scaled = in.scalar_norm * bands;
        let dist = abs(fract(scaled + 0.5) - 0.5);
        let fw = max(fwidth(scaled), 0.002);
        // No line at the ends of the scale: whole surfaces lie there when values are clamped to
        // the range, and would be painted over.
        let inside = step(0.5, scaled) * step(scaled, bands - 0.5);
        let line_alpha = inside * (1.0 - smoothstep(0.0, fw * 1.35, dist));
        lit = mix(lit, lit * 0.16 + vec3<f32>(0.02), line_alpha * 0.72);
    }

    // Highlight cut cross-section rim slightly
    if !front && u_globals.params.x > 0.5 {
        lit = mix(lit, lit * 0.82 + vec3<f32>(0.03, 0.03, 0.04), 0.35);
    }

    var alpha = u_globals.params.w;
    if alpha < 0.99 {
        let fresnel = pow(1.0 - abs(dot(n, v)), 1.6);
        alpha = clamp(alpha + fresnel * 0.38, 0.12, 0.85);
    }
    return vec4<f32>(lit, alpha);
}

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineIn) -> LineOut {
    var out: LineOut;
    out.clip_pos = u_globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = vec4<f32>(pow(in.color.rgb, vec3<f32>(2.2)), in.color.a);
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}

struct FlowIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) flow_uv: vec2<f32>,
};

struct FlowOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_nrm: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) flow_uv: vec2<f32>,
};

@vertex
fn vs_flow(in: FlowIn) -> FlowOut {
    var out: FlowOut;
    out.clip_pos = u_globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_nrm = in.normal;
    out.color = in.color;
    out.flow_uv = in.flow_uv;
    return out;
}

fn eval_flow_color(in: FlowOut, ghost_scale: f32) -> vec4<f32> {
    if u_globals.params.x > 0.5 {
        let d = dot(in.world_pos, u_globals.clip_plane.xyz);
        if d > u_globals.clip_plane.w {
            discard;
        }
    }

    let n = normalize(in.world_nrm);
    let v = normalize(u_globals.eye_pos.xyz - in.world_pos);
    let l1 = normalize(vec3<f32>(0.45, -0.52, 0.72));
    let h1 = normalize(l1 + v);

    let ndl = max(dot(n, l1), 0.0);
    let spec = pow(max(dot(n, h1), 0.0), 56.0) * 0.42;
    let fresnel = pow(1.0 - abs(dot(n, v)), 2.2);

    let base_lin = pow(clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));

    // Animated traveling luminous comet pulses with golden-ratio per-streamline staggered phase
    // `flow_uv.y` packs `kind` (0.0=CFD, 1.0=HeatFlux) + `phase_offset` in [0.0..0.48].
    let s = clamp(in.flow_uv.x, 0.0, 1.0);
    let is_flux = in.flow_uv.y >= 0.5;
    let phase_off = fract(in.flow_uv.y * 2.0);
    let anim_t = u_globals.flow_params.x;
    let freq = max(u_globals.flow_params.w, 1.0);
    let speed = select(0.58, 0.44, is_flux);
    let phase = fract(s * freq - anim_t * speed + phase_off);
    let trail = pow(smoothstep(0.18, 0.96, phase), 1.8);
    let head = pow(phase, 13.0);
    let pulse = (0.30 * trail + 1.25 * head) * u_globals.flow_params.z;

    let pulse_tint = select(
        vec3<f32>(0.72, 0.97, 1.0),
        vec3<f32>(1.0, 0.93, 0.58),
        is_flux
    );

    let shade = 0.50 + 0.56 * ndl;
    let lit = base_lin * shade + vec3<f32>(spec) + pulse_tint * (pulse * 0.62 + fresnel * 0.28);

    // Delicate silk fade-in / fade-out at streamline tips + luminous opacity surge at comet head
    let tip_fade = smoothstep(0.0, 0.09, s) * smoothstep(1.0, 0.89, s);
    let body_alpha = (0.48 + 0.34 * tip_fade + 0.32 * head + 0.14 * trail);
    let alpha = clamp(
        in.color.a * u_globals.flow_params.y * body_alpha * ghost_scale,
        0.03,
        0.95
    );
    return vec4<f32>(lit, alpha);
}

@fragment
fn fs_flow(in: FlowOut) -> @location(0) vec4<f32> {
    return eval_flow_color(in, 1.0);
}

@fragment
fn fs_flow_ghost(in: FlowOut) -> @location(0) vec4<f32> {
    return eval_flow_color(in, 0.34);
}

struct ParticleIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) kind: f32,
};

struct ParticleOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) kind: f32,
};

@vertex
fn vs_particle(in: ParticleIn) -> ParticleOut {
    var out: ParticleOut;
    out.clip_pos = u_globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.color = in.color;
    out.uv = in.uv;
    out.kind = in.kind;
    return out;
}

fn eval_particle_color(in: ParticleOut, ghost_scale: f32) -> vec4<f32> {
    if u_globals.params.x > 0.5 {
        let d = dot(in.world_pos, u_globals.clip_plane.xyz);
        if d > u_globals.clip_plane.w {
            discard;
        }
    }
    let base_lin = pow(clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    if in.kind < 0.5 {
        // Radiant optical bokeh pearl orb (incandescent pinpoint core + silky soft halo)
        let r2 = dot(in.uv, in.uv);
        if r2 > 1.0 {
            discard;
        }
        let core = exp(-r2 * 14.0);
        let halo = exp(-r2 * 3.8) * (1.0 - r2);
        let lit = base_lin * (0.85 + 1.35 * halo) + vec3<f32>(1.0, 0.99, 0.96) * (core * 1.25);
        let alpha = clamp((halo * 0.78 + core * 0.96) * in.color.a * ghost_scale, 0.0, 1.0);
        return vec4<f32>(lit, alpha);
    } else {
        // Silky curved comet wake ribbon tapering smoothly from pearl head (u=1) to tail tip (u=0)
        let t_along = clamp(in.uv.x, 0.0, 1.0);
        let v_across = abs(in.uv.y);
        let edge = pow(max(1.0 - v_across, 0.0), 1.6);
        let wake = pow(t_along, 2.2);
        let head_glow = pow(t_along, 6.0) * 0.45;
        let lit = base_lin * (0.85 + 0.90 * t_along) + vec3<f32>(head_glow);
        let alpha = clamp(wake * edge * in.color.a * 0.72 * ghost_scale, 0.0, 1.0);
        return vec4<f32>(lit, alpha);
    }
}

@fragment
fn fs_particle(in: ParticleOut) -> @location(0) vec4<f32> {
    return eval_particle_color(in, 1.0);
}

@fragment
fn fs_particle_ghost(in: ParticleOut) -> @location(0) vec4<f32> {
    return eval_particle_color(in, 0.28);
}
"#;

/// Smoothed polyline cached for zero-allocation real-time 3D particle advection along streamlines.
#[derive(Clone)]
struct CachedFlowCurve {
    nodes: Vec<StreamNode>,
    total_len: f32,
    speed_scale: f32,
    phase_offset: f32,
}

pub struct ThermalRenderer3D {
    mesh_pipeline: wgpu::RenderPipeline,
    xray_mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    flow_pipeline: wgpu::RenderPipeline,
    flow_ghost_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    particle_ghost_pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buf: Option<wgpu::Buffer>,
    index_buf: Option<wgpu::Buffer>,
    index_count: u32,
    vertex_count: usize,
    /// The last mesh exceeded the device's buffer limit and is not drawn.
    pub mesh_too_large: bool,
    wireframe_line_buf: Option<wgpu::Buffer>,
    wireframe_line_count: u32,
    grid_line_buf: Option<wgpu::Buffer>,
    grid_line_count: u32,
    flux_tube_vbuf: Option<wgpu::Buffer>,
    flux_tube_ibuf: Option<wgpu::Buffer>,
    flux_tube_icount: u32,
    cfd_tube_vbuf: Option<wgpu::Buffer>,
    cfd_tube_ibuf: Option<wgpu::Buffer>,
    cfd_tube_icount: u32,
    flux_particle_vbuf: wgpu::Buffer,
    cfd_particle_vbuf: wgpu::Buffer,
    iso_vbuf: Option<wgpu::Buffer>,
    iso_ibuf: Option<wgpu::Buffer>,
    iso_icount: u32,
    cached_flux_curves: Vec<CachedFlowCurve>,
    cached_cfd_curves: Vec<CachedFlowCurve>,
    flow_ext: f32,
    pub flow_style: FlowVizSettings,
    pub scene_bounds: ([f32; 3], [f32; 3]),
    pub scalar_range: (f32, f32),
}

pub struct OffscreenViewport {
    pub color_tex: wgpu::Texture,
    pub render_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub egui_tex_id: Option<egui::TextureId>,
    pub width: u32,
    pub height: u32,
}

/// `scalar_norm` half way between two of the 14 isotherm bands, so that surfaces of a single
/// colour are not painted over by a contour line.
const NO_ISOTHERM_NORM: f32 = 7.5 / 14.0;

/// Vertex buffer for `data`; `None` when empty or larger than the device allows.
fn vertex_buffer<T: bytemuck::NoUninit>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    extra: wgpu::BufferUsages,
) -> Option<wgpu::Buffer> {
    let contents: &[u8] = bytemuck::cast_slice(data);
    let fits = contents.len() as u64 <= device.limits().max_buffer_size;
    (fits && !contents.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::VERTEX | extra,
        })
    })
}

fn index_buffer(device: &wgpu::Device, label: &str, data: &[u32]) -> Option<wgpu::Buffer> {
    let contents: &[u8] = bytemuck::cast_slice(data);
    let fits = contents.len() as u64 <= device.limits().max_buffer_size;
    (fits && !contents.is_empty()).then(|| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::INDEX,
        })
    })
}

/// Mean temperature of the solid cells that meet at a vertex of the topology mesh, whose
/// vertices are the corners of the optimiser's cells.
fn topology_temperature_c(
    topo: &kthermo_core::topology_opt::TopologyOptResult,
    pos: [f32; 3],
) -> f32 {
    let dims = topo.dims;
    let origin = [
        -0.5 * topo.domain_size_m[0],
        -0.5 * topo.domain_size_m[1],
        0.0,
    ];
    let corner: [i64; 3] = std::array::from_fn(|a| {
        let cell = topo.domain_size_m[a] / dims[a] as f32;
        ((pos[a] - origin[a]) / cell).round() as i64
    });
    let (mut sum, mut weight) = (0.0_f32, 0.0_f32);
    for k in 0..8i64 {
        let c = [
            corner[0] - (k & 1),
            corner[1] - ((k >> 1) & 1),
            corner[2] - ((k >> 2) & 1),
        ];
        if (0..3).any(|a| c[a] < 0 || c[a] >= dims[a] as i64) {
            continue;
        }
        let i = c[0] as usize + c[1] as usize * dims[0] + c[2] as usize * dims[0] * dims[1];
        if let (Some(&t), Some(&rho)) = (topo.temps_c.get(i), topo.densities.get(i)) {
            let w = if rho >= 0.45 { 1.0 } else { 1e-3 };
            sum += w * t;
            weight += w;
        }
    }
    if weight > 0.0 {
        sum / weight
    } else {
        topo.t_max_c as f32
    }
}

/// Texture size for a viewport of `width`×`height` pixels: the same aspect ratio, because the
/// camera projection and mouse picking both assume it, but never above the device limit.
fn viewport_size(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let (w, h) = (width.max(64), height.max(64));
    let longest = w.max(h);
    if longest <= max_dim {
        return (w, h);
    }
    let fit = |v: u32| ((v as u64 * max_dim as u64) / longest as u64).max(1) as u32;
    (fit(w), fit(h))
}

impl OffscreenViewport {
    pub const RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    pub const SAMPLED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    pub fn new(
        device: &wgpu::Device,
        egui_renderer: Option<&mut egui_wgpu::Renderer>,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(64);
        let h = height.max(64);
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kthermo thermal viewport"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::RENDER_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[Self::SAMPLED_FORMAT],
        });
        let render_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampled_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
            format: Some(Self::SAMPLED_FORMAT),
            ..Default::default()
        });
        let egui_tex_id = egui_renderer
            .map(|r| r.register_native_texture(device, &sampled_view, wgpu::FilterMode::Linear));

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kthermo depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            color_tex,
            render_view,
            depth_view,
            egui_tex_id,
            width: w,
            height: h,
        }
    }

    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        let (rw, rh) = viewport_size(width, height, device.limits().max_texture_dimension_2d);
        if rw == self.width && rh == self.height {
            return;
        }
        let existing_id = self.egui_tex_id;
        let mut next = Self::new(device, None, rw, rh);
        if let Some(id) = existing_id {
            let sampled_view = next.color_tex.create_view(&wgpu::TextureViewDescriptor {
                format: Some(Self::SAMPLED_FORMAT),
                ..Default::default()
            });
            egui_renderer.update_egui_texture_from_wgpu_texture(
                device,
                &sampled_view,
                wgpu::FilterMode::Linear,
                id,
            );
            next.egui_tex_id = Some(id);
        } else {
            let sampled_view = next.color_tex.create_view(&wgpu::TextureViewDescriptor {
                format: Some(Self::SAMPLED_FORMAT),
                ..Default::default()
            });
            next.egui_tex_id = Some(egui_renderer.register_native_texture(
                device,
                &sampled_view,
                wgpu::FilterMode::Linear,
            ));
        }
        *self = next;
    }

    /// Reads the rendered `Rgba8UnormSrgb` viewport texture back from GPU into PNG bytes.
    pub fn capture_png_bytes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> anyhow::Result<Vec<u8>> {
        let bytes_per_pixel = 4u32;
        let unpadded_bpr = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr * self.height) as u64;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kthermo png readback"),
            size: buf_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("kthermo png copy"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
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
        rx.recv()??;

        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in 0..self.height {
            let start = (row * padded_bpr) as usize;
            let end = start + unpadded_bpr as usize;
            pixels.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();

        let img = image::RgbaImage::from_raw(self.width, self.height, pixels)
            .ok_or_else(|| anyhow::anyhow!("invalid viewport image buffer"))?;
        let mut png_bytes = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )?;
        Ok(png_bytes)
    }
}

impl ThermalRenderer3D {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kthermo 3d shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kthermo globals layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kthermo globals uniform"),
            contents: bytemuck::bytes_of(&GlobalsUniform {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                eye_pos: [0.0, -0.2, 0.2, 1.0],
                clip_plane: [0.0, 0.0, 1.0, 10.0],
                params: [0.0, 1.0, 12.0, 1.0],
                flow_params: [0.35, 0.90, 1.0, 2.6],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kthermo globals bg"),
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kthermo pipeline layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo mesh pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ThermalVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x3,
                        2 => Float32x3,
                        3 => Float32
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None, // Two-sided so cross-section slicing shows interior faces cleanly!
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let xray_mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo xray mesh pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ThermalVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x3,
                        2 => Float32x3,
                        3 => Float32
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo line pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3,
                        1 => Float32x4
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let flow_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<FlowVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x3,
                2 => Float32x4,
                3 => Float32x2
            ],
        };

        let flow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo flow streamtube pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_flow"),
                compilation_options: Default::default(),
                buffers: std::slice::from_ref(&flow_vbuf_layout),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_flow"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let flow_ghost_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo flow ghost vein pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_flow"),
                compilation_options: Default::default(),
                buffers: &[flow_vbuf_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_flow_ghost"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let particle_vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ParticleVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32x4,
                2 => Float32x2,
                3 => Float32
            ],
        };
        let additive_luminous = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo flow particle advection pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_particle"),
                compilation_options: Default::default(),
                buffers: std::slice::from_ref(&particle_vbuf_layout),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_particle"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(additive_luminous),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OffscreenViewport::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let particle_ghost_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("kthermo flow particle ghost pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_particle"),
                    compilation_options: Default::default(),
                    buffers: &[particle_vbuf_layout],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_particle_ghost"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OffscreenViewport::RENDER_FORMAT,
                        blend: Some(additive_luminous),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: OffscreenViewport::DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        let particle_buf_bytes =
            (MAX_PARTICLE_VERTS * std::mem::size_of::<ParticleVertex>()) as u64;
        let flux_particle_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kthermo flux particle advection vbuf"),
            size: particle_buf_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cfd_particle_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kthermo cfd particle advection vbuf"),
            size: particle_buf_bytes,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            mesh_pipeline,
            xray_mesh_pipeline,
            line_pipeline,
            flow_pipeline,
            flow_ghost_pipeline,
            particle_pipeline,
            particle_ghost_pipeline,
            uniform_buf,
            bind_group,
            vertex_buf: None,
            index_buf: None,
            index_count: 0,
            vertex_count: 0,
            mesh_too_large: false,
            wireframe_line_buf: None,
            wireframe_line_count: 0,
            grid_line_buf: None,
            grid_line_count: 0,
            flux_tube_vbuf: None,
            flux_tube_ibuf: None,
            flux_tube_icount: 0,
            cfd_tube_vbuf: None,
            cfd_tube_ibuf: None,
            cfd_tube_icount: 0,
            flux_particle_vbuf,
            cfd_particle_vbuf,
            iso_vbuf: None,
            iso_ibuf: None,
            iso_icount: 0,
            cached_flux_curves: Vec::new(),
            cached_cfd_curves: Vec::new(),
            flow_ext: 0.08,
            flow_style: FlowVizSettings::default(),
            scene_bounds: ([-0.05; 3], [0.05; 3]),
            scalar_range: (25.0, 75.0),
        }
    }

    pub fn upload_solution(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
    ) {
        self.upload_solution_with_mesh(device, sol, None, colormap, field_mode, transient_frame);
    }

    pub fn upload_solution_with_mesh(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        override_mesh: Option<&kthermo_core::mesh3d::TriMesh>,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
    ) {
        self.upload_solution_with_mesh_ex(
            device,
            sol,
            override_mesh,
            colormap,
            field_mode,
            transient_frame,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_solution_with_mesh_ex(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        override_mesh: Option<&kthermo_core::mesh3d::TriMesh>,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
        manual_range: Option<(f32, f32)>,
    ) {
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        self.scene_bounds = (sol.grid_min, sol.grid_max);
        let verts = self.colored_vertices(
            sol,
            mesh,
            colormap,
            field_mode,
            transient_frame,
            manual_range,
        );
        self.set_surface(device, mesh, &verts);
        self.set_floor_grid(device);
        let style = self.flow_style;
        self.rebuild_flow_geometry(device, sol, style);
    }

    /// Updates only the surface colours of the mesh uploaded last (transient playback, colour map
    /// and range changes). Returns `false` when the geometry differs and needs a full upload.
    #[allow(clippy::too_many_arguments)]
    pub fn recolor_solution(
        &mut self,
        queue: &wgpu::Queue,
        sol: &ThermalSolution3D,
        override_mesh: Option<&kthermo_core::mesh3d::TriMesh>,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
        manual_range: Option<(f32, f32)>,
    ) -> bool {
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        if self.vertex_buf.is_none() || self.vertex_count != mesh.positions.len() {
            return false;
        }
        let verts = self.colored_vertices(
            sol,
            mesh,
            colormap,
            field_mode,
            transient_frame,
            manual_range,
        );
        if let Some(ref buf) = self.vertex_buf {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&verts));
        }
        true
    }

    /// Colours `mesh` by the chosen field and sets the legend range.
    fn colored_vertices(
        &mut self,
        sol: &ThermalSolution3D,
        mesh: &kthermo_core::mesh3d::TriMesh,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
        manual_range: Option<(f32, f32)>,
    ) -> Vec<ThermalVertex> {
        let scalars: Vec<f32> = match field_mode {
            FieldMode3D::Temperature => {
                if let Some(fi) = transient_frame.and_then(|idx| sol.transient_frames.get(idx)) {
                    fi.vertex_temps_k.iter().map(|&k| k - 273.15).collect()
                } else {
                    sol.vertex_temps_k.iter().map(|&k| k - 273.15).collect()
                }
            }
            FieldMode3D::HeatFlux => sol.vertex_flux_w_m2.clone(),
            FieldMode3D::ThermalStress => sol.vertex_stress_mpa.clone(),
            FieldMode3D::DeltaT => vec![0.0; mesh.positions.len()],
        };

        // Keep color legend fixed across the full transient range during animation playback
        let (s_min, s_max) = if let Some((mlo, mhi)) = manual_range {
            if mlo.is_finite() && mhi.is_finite() && mhi > mlo + 1e-3 {
                (mlo, mhi)
            } else {
                (mlo, mlo + 1.0)
            }
        } else if field_mode == FieldMode3D::Temperature
            && transient_frame.is_some()
            && sol.transient_frames.len() >= 2
        {
            let mut g_min = f32::INFINITY;
            let mut g_max = f32::NEG_INFINITY;
            for f in &sol.transient_frames {
                g_min = g_min.min((f.t_min_k - 273.15) as f32);
                g_max = g_max.max((f.t_max_k - 273.15) as f32);
            }
            (g_min, g_max)
        } else {
            (
                scalars.iter().copied().fold(f32::INFINITY, f32::min),
                scalars.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            )
        };
        let (lo, hi) = if s_min.is_finite() && s_max.is_finite() {
            if (s_max - s_min).abs() < 1e-3 {
                (s_min - 0.5, s_max + 0.5)
            } else {
                (s_min, s_max)
            }
        } else {
            (20.0, 80.0)
        };
        self.scalar_range = (lo, hi);
        let span = (hi - lo).max(1e-4);

        let mut verts = Vec::with_capacity(mesh.positions.len());
        for (i, &pos) in mesh.positions.iter().enumerate() {
            let nrm = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let val = scalars
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(lo);
            let norm = ((val - lo) / span).clamp(0.0, 1.0);
            let col = colormap.sample(norm);
            verts.push(ThermalVertex {
                pos,
                normal: nrm,
                color: col,
                scalar_norm: norm,
            });
        }

        verts
    }

    /// Uploads the surface mesh and its wireframe, replacing whatever was shown before.
    fn set_surface(
        &mut self,
        device: &wgpu::Device,
        mesh: &kthermo_core::mesh3d::TriMesh,
        verts: &[ThermalVertex],
    ) {
        let flat_indices: Vec<u32> = mesh.indices.iter().flatten().copied().collect();
        self.vertex_count = verts.len();
        self.vertex_buf = vertex_buffer(
            device,
            "kthermo mesh vbuf",
            verts,
            wgpu::BufferUsages::COPY_DST,
        );
        self.index_buf = index_buffer(device, "kthermo mesh ibuf", &flat_indices);
        self.mesh_too_large = (self.vertex_buf.is_none() && !verts.is_empty())
            || (self.index_buf.is_none() && !flat_indices.is_empty());
        self.index_count = if self.vertex_buf.is_some() && self.index_buf.is_some() {
            flat_indices.len() as u32
        } else {
            0
        };

        // Deduplicated wireframe edge overlay buffer (capped for huge meshes to stay crisp & 60 FPS)
        let mut wf_lines = Vec::new();
        if !mesh.indices.is_empty() && mesh.indices.len() <= 60_000 {
            let mut seen = std::collections::HashSet::with_capacity(mesh.indices.len() * 2);
            let edge_col = [0.82, 0.90, 1.0, 0.28];
            for &[a, b, c] in &mesh.indices {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    if seen.insert(key) {
                        if let (Some(&p0), Some(&p1)) = (
                            mesh.positions.get(u as usize),
                            mesh.positions.get(v as usize),
                        ) {
                            wf_lines.push(LineVertex {
                                pos: p0,
                                color: edge_col,
                            });
                            wf_lines.push(LineVertex {
                                pos: p1,
                                color: edge_col,
                            });
                        }
                    }
                }
            }
        }
        self.wireframe_line_count = wf_lines.len() as u32;
        self.wireframe_line_buf = vertex_buffer(
            device,
            "kthermo wireframe lines",
            &wf_lines,
            wgpu::BufferUsages::empty(),
        );
    }

    /// Reference floor grid + XYZ axis triad around `scene_bounds`.
    fn set_floor_grid(&mut self, device: &wgpu::Device) {
        let mn = Vec3::from_array(self.scene_bounds.0);
        let mx = Vec3::from_array(self.scene_bounds.1);
        let center = 0.5 * (mn + mx);
        let ext = (mx - mn).max_element().max(0.04) * 0.85;
        let z_floor = mn.z - ext * 0.03;
        let mut grid_lines = Vec::new();
        let n_ticks = 10;
        for i in -n_ticks..=n_ticks {
            let f = i as f32 / n_ticks as f32;
            let o = f * ext;
            let alpha = if i == 0 { 0.45 } else { 0.18 };
            let c = [0.42, 0.48, 0.58, alpha];
            grid_lines.push(LineVertex {
                pos: [center.x - ext, center.y + o, z_floor],
                color: c,
            });
            grid_lines.push(LineVertex {
                pos: [center.x + ext, center.y + o, z_floor],
                color: c,
            });
            grid_lines.push(LineVertex {
                pos: [center.x + o, center.y - ext, z_floor],
                color: c,
            });
            grid_lines.push(LineVertex {
                pos: [center.x + o, center.y + ext, z_floor],
                color: c,
            });
        }
        // Axis triad at corner
        let ax_len = ext * 0.25;
        let corner = [center.x - ext, center.y - ext, z_floor + 0.0005];
        for (dir, col) in [
            ([ax_len, 0.0, 0.0], [0.95, 0.28, 0.28, 0.95]),
            ([0.0, ax_len, 0.0], [0.28, 0.88, 0.42, 0.95]),
            ([0.0, 0.0, ax_len], [0.32, 0.62, 0.98, 0.95]),
        ] {
            grid_lines.push(LineVertex {
                pos: corner,
                color: col,
            });
            grid_lines.push(LineVertex {
                pos: [corner[0] + dir[0], corner[1] + dir[1], corner[2] + dir[2]],
                color: col,
            });
        }
        self.grid_line_count = grid_lines.len() as u32;
        self.grid_line_buf = vertex_buffer(
            device,
            "kthermo grid lines",
            &grid_lines,
            wgpu::BufferUsages::empty(),
        );
    }

    /// Shows the geometry of a scene that has no solution yet in a neutral colour.
    pub fn upload_unsolved_scene(
        &mut self,
        device: &wgpu::Device,
        scene: &kthermo_core::mesh3d::ThermalScene3D,
        hidden_bodies: &[bool],
    ) {
        let mut mesh = kthermo_core::mesh3d::TriMesh::default();
        for (i, body) in scene.bodies.iter().enumerate() {
            if hidden_bodies.get(i).copied().unwrap_or(false) {
                continue;
            }
            let base = mesh.positions.len() as u32;
            mesh.positions.extend_from_slice(&body.mesh.positions);
            mesh.normals.extend_from_slice(&body.mesh.normals);
            mesh.normals.resize(mesh.positions.len(), [0.0, 0.0, 1.0]);
            mesh.indices.extend(
                body.mesh
                    .indices
                    .iter()
                    .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
            );
        }
        self.scene_bounds = scene.bounds();
        let verts: Vec<ThermalVertex> = mesh
            .positions
            .iter()
            .zip(&mesh.normals)
            .map(|(&pos, &normal)| ThermalVertex {
                pos,
                normal,
                color: [0.55, 0.58, 0.62],
                scalar_norm: NO_ISOTHERM_NORM,
            })
            .collect();
        self.set_surface(device, &mesh, &verts);
        self.set_floor_grid(device);
        self.clear_flow();
        self.upload_isosurface(device, None, [0.0; 3]);
    }

    /// Removes streamtubes and particles that belong to another field.
    fn clear_flow(&mut self) {
        self.cached_flux_curves.clear();
        self.cached_cfd_curves.clear();
        self.flux_tube_icount = 0;
        self.flux_tube_vbuf = None;
        self.flux_tube_ibuf = None;
        self.cfd_tube_icount = 0;
        self.cfd_tube_vbuf = None;
        self.cfd_tube_ibuf = None;
    }

    /// Rebuilds 3D heat-flux & CFD streamtube GPU buffers + cached advection curves instantaneously
    /// when flow density or thickness controls change (zero 3D solver re-run required).
    pub fn rebuild_flow_geometry(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        style: FlowVizSettings,
    ) {
        self.flow_style = style;
        let mn = Vec3::from_array(sol.grid_min);
        let mx = Vec3::from_array(sol.grid_max);
        let ext = (mx - mn).max_element().max(0.04) * 0.85;
        self.flow_ext = ext;

        let density = style.density.clamp(0.35, 1.50);
        let thickness = style.thickness.clamp(0.45, 2.20);
        // Pool holds up to ~1.5x streamlines, so `density / 1.5` maps 1.0 -> ~68% airy default, 1.5 -> 100% rich web!
        let keep_frac = (density / 1.50).clamp(0.20, 1.0);

        // 1. Delicate 3D Shaded Heat-Flux Streamtubes + Cached Curves for Particle Advection
        let mut flux_verts: Vec<FlowVertex> = Vec::new();
        let mut flux_indices: Vec<u32> = Vec::new();
        self.cached_flux_curves.clear();
        let base_flux_r = (ext * 0.0029 * thickness).max(0.00010);
        if !sol.flux_streamlines.is_empty() {
            let max_q = sol
                .flux_streamlines
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.flux_w_m2))
                .fold(1.0_f32, f32::max);
            let t_lo = sol.t_min_k as f32;
            let t_span = (sol.t_max_k - sol.t_min_k).abs().max(1.0) as f32;
            // Heat-flux seeds are already Poisson-ordered, so taking the top `want` preserves uniform 3D spacing!
            let want = ((sol.flux_streamlines.len() as f32 * keep_frac).round() as usize)
                .max(4)
                .min(sol.flux_streamlines.len());

            for (sl_idx, sl) in sol.flux_streamlines.iter().take(want).enumerate() {
                let mut q_mean = 0.0_f32;
                let raw: Vec<StreamNode> = sl
                    .points
                    .iter()
                    .map(|pt| {
                        let tf = ((pt.temp_k - t_lo) / t_span).clamp(0.0, 1.0);
                        let qf = (pt.flux_w_m2 / max_q).clamp(0.0, 1.0).sqrt();
                        q_mean += qf;
                        let color = heat_flux_color(tf, qf);
                        let radius = base_flux_r * (0.64 + 0.54 * qf);
                        StreamNode {
                            pos: Vec3::from_array(pt.pos),
                            radius,
                            color,
                            arc_norm: pt.arc_norm,
                        }
                    })
                    .collect();
                q_mean /= sl.points.len().max(1) as f32;
                let smooth = chaikin_smooth_nodes(&raw, 3);
                let total_len = polyline_length(&smooth);
                let stations: &[f32] = if total_len < ext * 0.24 {
                    &[0.56]
                } else if total_len < ext * 0.56 {
                    &[0.34, 0.72]
                } else {
                    &[0.22, 0.54, 0.84]
                };
                let phase_off = (sl_idx as f32 * 0.618_034).fract();
                let phase_pack = 1.0 + phase_off * 0.48;
                append_streamtube(
                    &smooth,
                    phase_pack,
                    stations,
                    &mut flux_verts,
                    &mut flux_indices,
                );
                self.cached_flux_curves.push(CachedFlowCurve {
                    nodes: smooth,
                    total_len,
                    speed_scale: 0.65 + 0.85 * q_mean,
                    phase_offset: phase_off,
                });
            }
        } else {
            let max_q = sol
                .flux_vectors
                .iter()
                .map(|(_, q)| Vec3::from_array(*q).length())
                .fold(1.0_f32, f32::max);
            let arrow_scale = ext * 0.14;
            for (idx, &(orig, q)) in sol.flux_vectors.iter().enumerate() {
                let qv = Vec3::from_array(q);
                let qf = (qv.length() / max_q).clamp(0.0, 1.0).sqrt();
                let len = (0.35 + 0.65 * qf) * arrow_scale;
                if let Some(dir) = qv.try_normalize() {
                    let p0 = Vec3::from_array(orig);
                    let p1 = p0 + dir * len;
                    let nodes = vec![
                        StreamNode {
                            pos: p0,
                            radius: base_flux_r * 0.85,
                            color: heat_flux_color(0.95, qf),
                            arc_norm: 0.0,
                        },
                        StreamNode {
                            pos: p0.lerp(p1, 0.5),
                            radius: base_flux_r * 1.0,
                            color: heat_flux_color(0.55, qf),
                            arc_norm: 0.5,
                        },
                        StreamNode {
                            pos: p1,
                            radius: base_flux_r * 0.75,
                            color: heat_flux_color(0.15, qf),
                            arc_norm: 1.0,
                        },
                    ];
                    let phase_pack = 1.0 + ((idx as f32 * 0.618_034).fract() * 0.48);
                    append_streamtube(
                        &nodes,
                        phase_pack,
                        &[0.80],
                        &mut flux_verts,
                        &mut flux_indices,
                    );
                }
            }
        }
        self.flux_tube_icount = flux_indices.len() as u32;
        if !flux_indices.is_empty() {
            self.flux_tube_vbuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo flux streamtube verts"),
                    contents: bytemuck::cast_slice(&flux_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                },
            ));
            self.flux_tube_ibuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo flux streamtube indices"),
                    contents: bytemuck::cast_slice(&flux_indices),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
        } else {
            self.flux_tube_vbuf = None;
            self.flux_tube_ibuf = None;
        }

        // 2. Delicate 3D Shaded CFD Fluid Streamtubes + Cached Curves for Particle Advection
        let mut cfd_verts: Vec<FlowVertex> = Vec::new();
        let mut cfd_indices: Vec<u32> = Vec::new();
        self.cached_cfd_curves.clear();
        let base_cfd_r = (ext * 0.0028 * thickness).max(0.00010);
        if let Some(ref cfd) = sol.cfd_result {
            let max_u = cfd.max_velocity_m_s.max(0.1) as f32;
            let t_in = cfd.t_inlet_k as f32;
            let dt_span = (cfd.t_outlet_k - cfd.t_inlet_k).abs().max(0.5) as f32;

            if !cfd.streamlines.is_empty() {
                let selected = select_evenly_spaced(cfd.streamlines.len(), keep_frac, 6);
                for (out_idx, sl_idx) in selected.into_iter().enumerate() {
                    let sl = &cfd.streamlines[sl_idx];
                    let mut u_mean = 0.0_f32;
                    let raw: Vec<StreamNode> = sl
                        .points
                        .iter()
                        .map(|pt| {
                            let tf = ((pt.t_fluid_k - t_in) / dt_span).clamp(0.0, 1.0);
                            let uf = (pt.speed_m_s / max_u).clamp(0.0, 1.0);
                            u_mean += uf;
                            let color = cfd_fluid_color(tf, uf);
                            let radius = base_cfd_r * (0.70 + 0.48 * uf);
                            StreamNode {
                                pos: Vec3::from_array(pt.pos),
                                radius,
                                color,
                                arc_norm: pt.arc_norm,
                            }
                        })
                        .collect();
                    u_mean /= sl.points.len().max(1) as f32;
                    let smooth = chaikin_smooth_nodes(&raw, 3);
                    let total_len = polyline_length(&smooth);
                    let stations: &[f32] = if total_len < ext * 0.35 {
                        &[0.52]
                    } else if total_len < ext * 0.85 {
                        &[0.32, 0.72]
                    } else {
                        &[0.16, 0.50, 0.84]
                    };
                    let phase_off = (out_idx as f32 * 0.618_034).fract();
                    let phase_pack = phase_off * 0.48;
                    append_streamtube(
                        &smooth,
                        phase_pack,
                        stations,
                        &mut cfd_verts,
                        &mut cfd_indices,
                    );
                    self.cached_cfd_curves.push(CachedFlowCurve {
                        nodes: smooth,
                        total_len,
                        speed_scale: 0.70 + 0.75 * u_mean,
                        phase_offset: phase_off,
                    });
                }
            } else {
                let cfd_scale = ext * 0.18;
                for (idx, arrow) in cfd.flow_arrows.iter().enumerate() {
                    let vel = Vec3::from_array(arrow.velocity_m_s);
                    let speed = vel.length();
                    if let Some(dir) = vel.try_normalize() {
                        let uf = (speed / max_u).clamp(0.0, 1.0);
                        let len = (0.35 + 0.65 * uf) * cfd_scale;
                        let p0 = Vec3::from_array(arrow.origin) - dir * (0.4 * len);
                        let p1 = p0 + dir * len;
                        let tf = ((arrow.t_fluid_k - t_in) / dt_span).clamp(0.0, 1.0);
                        let col = cfd_fluid_color(tf, uf);
                        let nodes = vec![
                            StreamNode {
                                pos: p0,
                                radius: base_cfd_r * 0.8,
                                color: [col[0], col[1], col[2], 0.72],
                                arc_norm: 0.0,
                            },
                            StreamNode {
                                pos: p1,
                                radius: base_cfd_r * 0.95,
                                color: col,
                                arc_norm: 1.0,
                            },
                        ];
                        let phase_pack = (idx as f32 * 0.618_034).fract() * 0.48;
                        append_streamtube(
                            &nodes,
                            phase_pack,
                            &[0.82],
                            &mut cfd_verts,
                            &mut cfd_indices,
                        );
                    }
                }
            }
        }
        self.cfd_tube_icount = cfd_indices.len() as u32;
        if !cfd_indices.is_empty() {
            self.cfd_tube_vbuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo cfd streamtube verts"),
                    contents: bytemuck::cast_slice(&cfd_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                },
            ));
            self.cfd_tube_ibuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo cfd streamtube indices"),
                    contents: bytemuck::cast_slice(&cfd_indices),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
        } else {
            self.cfd_tube_vbuf = None;
            self.cfd_tube_ibuf = None;
        }
    }

    /// Uploads (or clears) a watertight 3D Marching-Tetrahedra isosurface shell (`T == iso_temp_c`).
    pub fn upload_isosurface(
        &mut self,
        device: &wgpu::Device,
        mesh: Option<&kthermo_core::mesh3d::TriMesh>,
        color: [f32; 3],
    ) {
        let Some(m) = mesh else {
            self.iso_vbuf = None;
            self.iso_ibuf = None;
            self.iso_icount = 0;
            return;
        };
        if m.positions.is_empty() || m.indices.is_empty() {
            self.iso_vbuf = None;
            self.iso_ibuf = None;
            self.iso_icount = 0;
            return;
        }
        let verts: Vec<ThermalVertex> = m
            .positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| ThermalVertex {
                pos,
                normal: m.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]),
                color,
                scalar_norm: NO_ISOTHERM_NORM,
            })
            .collect();
        let flat: Vec<u32> = m.indices.iter().flatten().copied().collect();
        self.iso_icount = flat.len() as u32;
        self.iso_vbuf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo isosurface vbuf"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
        self.iso_ibuf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo isosurface ibuf"),
                contents: bytemuck::cast_slice(&flat),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
    }

    /// Uploads an A/B Baseline `ΔT` diverging Cool-Warm surface color map (`Blue = Cooled, Red = Heated`).
    pub fn upload_ab_diff_overlay(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        diff: &kthermo_core::post3d::AbDiffSummary,
        override_mesh: Option<&kthermo_core::mesh3d::TriMesh>,
    ) {
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        self.scene_bounds = (sol.grid_min, sol.grid_max);
        let max_abs = diff
            .min_vertex_dt_c
            .abs()
            .max(diff.max_vertex_dt_c.abs())
            .max(0.5);
        self.scalar_range = (-max_abs, max_abs);
        let verts: Vec<ThermalVertex> = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| {
                let dt = diff.vertex_delta_t_c.get(i).copied().unwrap_or(0.0);
                let norm = ((dt + max_abs) / (2.0 * max_abs)).clamp(0.0, 1.0);
                let col = ColormapKind::Coolwarm.sample(norm);
                ThermalVertex {
                    pos,
                    normal: mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]),
                    color: col,
                    scalar_norm: norm,
                }
            })
            .collect();
        self.set_surface(device, mesh, &verts);
        self.set_floor_grid(device);
        let style = self.flow_style;
        self.rebuild_flow_geometry(device, sol, style);
    }

    /// Uploads True 3D Navier-Stokes + Boussinesq Natural Convection streamlines directly into the
    /// 8-sided streamtube & optical particle advection renderer!
    pub fn upload_cfd_3d_streamlines(
        &mut self,
        device: &wgpu::Device,
        cfd3d: &kthermo_core::cfd3d::Cfd3DSolution,
        style: FlowVizSettings,
    ) {
        self.flow_style = style;
        let mn = Vec3::from_array(cfd3d.grid_min);
        let mx = Vec3::from_array(cfd3d.grid_max);
        let ext = (mx - mn).max_element().max(0.04) * 0.72;
        self.flow_ext = ext;

        let mut cfd_verts: Vec<FlowVertex> = Vec::new();
        let mut cfd_indices: Vec<u32> = Vec::new();
        self.cached_cfd_curves.clear();

        let thickness = style.thickness.clamp(0.45, 2.20);
        let base_r = (ext * 0.0028 * thickness).max(0.00010);
        let max_u = cfd3d.max_speed_m_s.max(0.05) as f32;
        let mut t_lo = f32::INFINITY;
        let mut t_hi = f32::NEG_INFINITY;
        for sl in &cfd3d.streamlines {
            for pt in &sl.points {
                t_lo = t_lo.min(pt.t_fluid_k);
                t_hi = t_hi.max(pt.t_fluid_k);
            }
        }
        let dt_span = (t_hi - t_lo).abs().max(1.0);
        let keep_frac = (style.density.clamp(0.35, 1.50) / 1.50).clamp(0.25, 1.0);
        let selected = select_evenly_spaced(cfd3d.streamlines.len(), keep_frac, 6);

        for (out_idx, sl_idx) in selected.into_iter().enumerate() {
            let sl = &cfd3d.streamlines[sl_idx];
            let mut u_mean = 0.0_f32;
            let raw: Vec<StreamNode> = sl
                .points
                .iter()
                .map(|pt| {
                    let tf = ((pt.t_fluid_k - t_lo) / dt_span).clamp(0.0, 1.0);
                    let uf = (pt.speed_m_s / max_u).clamp(0.0, 1.0);
                    u_mean += uf;
                    StreamNode {
                        pos: Vec3::from_array(pt.pos),
                        radius: base_r * (0.72 + 0.48 * uf),
                        color: cfd_fluid_color(tf, uf),
                        arc_norm: pt.arc_norm,
                    }
                })
                .collect();
            u_mean /= sl.points.len().max(1) as f32;
            let smooth = chaikin_smooth_nodes(&raw, 3);
            let total_len = polyline_length(&smooth);
            let stations: &[f32] = if total_len < ext * 0.30 {
                &[0.52]
            } else if total_len < ext * 0.70 {
                &[0.32, 0.72]
            } else {
                &[0.18, 0.50, 0.82]
            };
            let phase_off = (out_idx as f32 * 0.618_034).fract();
            append_streamtube(
                &smooth,
                phase_off * 0.48,
                stations,
                &mut cfd_verts,
                &mut cfd_indices,
            );
            self.cached_cfd_curves.push(CachedFlowCurve {
                nodes: smooth,
                total_len,
                speed_scale: 0.70 + 0.80 * u_mean,
                phase_offset: phase_off,
            });
        }

        self.cfd_tube_icount = cfd_indices.len() as u32;
        if !cfd_indices.is_empty() {
            self.cfd_tube_vbuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo 3d ns cfd vbuf"),
                    contents: bytemuck::cast_slice(&cfd_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                },
            ));
            self.cfd_tube_ibuf = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo 3d ns cfd ibuf"),
                    contents: bytemuck::cast_slice(&cfd_indices),
                    usage: wgpu::BufferUsages::INDEX,
                },
            ));
        } else {
            self.cfd_tube_vbuf = None;
            self.cfd_tube_ibuf = None;
        }
    }

    /// Uploads a 3D SIMP Topology Optimization organic mesh for live 3D inspection in the viewport.
    pub fn upload_topology_preview(
        &mut self,
        device: &wgpu::Device,
        topo: &kthermo_core::topology_opt::TopologyOptResult,
        colormap: ColormapKind,
    ) {
        let m = &topo.extracted_mesh;
        self.clear_flow();
        self.upload_isosurface(device, None, [0.0; 3]);
        if m.positions.is_empty() || m.indices.is_empty() {
            self.set_surface(device, m, &[]);
            return;
        }
        self.scene_bounds = m.bounds();
        let temps: Vec<f32> = m
            .positions
            .iter()
            .map(|&p| topology_temperature_c(topo, p))
            .collect();
        let t_lo = temps.iter().copied().fold(f32::INFINITY, f32::min);
        let t_hi = temps
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(t_lo + 0.1);
        self.scalar_range = (t_lo, t_hi);

        let verts: Vec<ThermalVertex> = m
            .positions
            .iter()
            .zip(&temps)
            .enumerate()
            .map(|(i, (&pos, &t))| {
                let norm = ((t - t_lo) / (t_hi - t_lo)).clamp(0.0, 1.0);
                ThermalVertex {
                    pos,
                    normal: m.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]),
                    color: colormap.sample(norm),
                    scalar_norm: norm,
                }
            })
            .collect();
        self.set_surface(device, m, &verts);
        self.set_floor_grid(device);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenViewport,
        camera: &OrbitCamera,
        slice_axis: SliceAxis,
        slice_frac: f32,
        show_isotherms: bool,
        show_flux_arrows: bool,
        show_cfd_arrows: bool,
    ) {
        self.render_ex_flow(
            queue,
            encoder,
            target,
            camera,
            slice_axis,
            slice_frac,
            show_isotherms,
            show_flux_arrows,
            show_cfd_arrows,
            false,
            false,
            0.35,
            self.flow_style,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_ex(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenViewport,
        camera: &OrbitCamera,
        slice_axis: SliceAxis,
        slice_frac: f32,
        show_isotherms: bool,
        show_flux_arrows: bool,
        show_cfd_arrows: bool,
        show_wireframe: bool,
        xray_mode: bool,
    ) {
        self.render_ex_flow(
            queue,
            encoder,
            target,
            camera,
            slice_axis,
            slice_frac,
            show_isotherms,
            show_flux_arrows,
            show_cfd_arrows,
            show_wireframe,
            xray_mode,
            0.35,
            self.flow_style,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_ex_animated(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenViewport,
        camera: &OrbitCamera,
        slice_axis: SliceAxis,
        slice_frac: f32,
        show_isotherms: bool,
        show_flux_arrows: bool,
        show_cfd_arrows: bool,
        show_wireframe: bool,
        xray_mode: bool,
        flow_anim_time: f32,
    ) {
        self.render_ex_flow(
            queue,
            encoder,
            target,
            camera,
            slice_axis,
            slice_frac,
            show_isotherms,
            show_flux_arrows,
            show_cfd_arrows,
            show_wireframe,
            xray_mode,
            flow_anim_time,
            self.flow_style,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_ex_flow(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &OffscreenViewport,
        camera: &OrbitCamera,
        slice_axis: SliceAxis,
        slice_frac: f32,
        show_isotherms: bool,
        show_flux_arrows: bool,
        show_cfd_arrows: bool,
        show_wireframe: bool,
        xray_mode: bool,
        flow_anim_time: f32,
        flow_style: FlowVizSettings,
    ) {
        let aspect = target.width as f32 / target.height.max(1) as f32;
        let vp = camera.view_proj(aspect);
        let eye = camera.eye();
        let (mn, mx) = self.scene_bounds;
        let (clip_enabled, clip_plane) = match slice_axis {
            SliceAxis::None => (0.0, Vec4::new(0.0, 0.0, 1.0, 1e6)),
            SliceAxis::X => {
                let w = mn[0] + slice_frac.clamp(0.02, 1.0) * (mx[0] - mn[0]);
                (1.0, Vec4::new(1.0, 0.0, 0.0, w))
            }
            SliceAxis::Y => {
                let w = mn[1] + slice_frac.clamp(0.02, 1.0) * (mx[1] - mn[1]);
                (1.0, Vec4::new(0.0, 1.0, 0.0, w))
            }
            SliceAxis::Z => {
                let w = mn[2] + slice_frac.clamp(0.02, 1.0) * (mx[2] - mn[2]);
                (1.0, Vec4::new(0.0, 0.0, 1.0, w))
            }
        };

        let globals = GlobalsUniform {
            view_proj: vp.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            clip_plane: clip_plane.to_array(),
            params: [
                clip_enabled,
                if show_isotherms { 1.0 } else { 0.0 },
                14.0,
                if xray_mode { 0.34 } else { 1.0 },
            ],
            flow_params: [
                flow_anim_time,
                0.90,
                if flow_style.show_pulses { 1.0 } else { 0.0 },
                2.6,
            ],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&globals));

        // Build & upload real-time advected 3D luminous particles + curved comet trails
        let fwd = (camera.target - eye).normalize_or_zero();
        let cam_right = fwd.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
        let cam_up = cam_right.cross(fwd).try_normalize().unwrap_or(Vec3::Z);
        let mut flux_pcount = 0u32;
        let mut cfd_pcount = 0u32;

        if flow_style.show_particles {
            if show_flux_arrows && !self.cached_flux_curves.is_empty() {
                let pverts = emit_advected_particles(
                    &self.cached_flux_curves,
                    eye,
                    cam_right,
                    cam_up,
                    self.flow_ext,
                    flow_anim_time,
                    flow_style,
                    true,
                );
                if !pverts.is_empty() {
                    flux_pcount = pverts.len() as u32;
                    queue.write_buffer(&self.flux_particle_vbuf, 0, bytemuck::cast_slice(&pverts));
                }
            }
            if show_cfd_arrows && !self.cached_cfd_curves.is_empty() {
                let pverts = emit_advected_particles(
                    &self.cached_cfd_curves,
                    eye,
                    cam_right,
                    cam_up,
                    self.flow_ext,
                    flow_anim_time,
                    flow_style,
                    false,
                );
                if !pverts.is_empty() {
                    cfd_pcount = pverts.len() as u32;
                    queue.write_buffer(&self.cfd_particle_vbuf, 0, bytemuck::cast_slice(&pverts));
                }
            }
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("kthermo 3d pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.render_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.014,
                        g: 0.018,
                        b: 0.026,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &target.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, &self.bind_group, &[]);

        if let Some(gbuf) = &self.grid_line_buf {
            if self.grid_line_count > 0 {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, gbuf.slice(..));
                pass.draw(0..self.grid_line_count, 0..1);
            }
        }

        if let (Some(vbuf), Some(ibuf)) = (&self.vertex_buf, &self.index_buf) {
            if self.index_count > 0 {
                pass.set_pipeline(if xray_mode {
                    &self.xray_mesh_pipeline
                } else {
                    &self.mesh_pipeline
                });
                pass.set_vertex_buffer(0, vbuf.slice(..));
                pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.index_count, 0, 0..1);
            }
        }

        // Optional 3D Temperature Isosurface Shell (Marching Tetrahedra)
        if let (Some(ivbuf), Some(iibuf)) = (&self.iso_vbuf, &self.iso_ibuf) {
            if self.iso_icount > 0 {
                pass.set_pipeline(&self.xray_mesh_pipeline);
                pass.set_vertex_buffer(0, ivbuf.slice(..));
                pass.set_index_buffer(iibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.iso_icount, 0, 0..1);
            }
        }

        if show_wireframe {
            if let Some(wbuf) = &self.wireframe_line_buf {
                if self.wireframe_line_count > 0 {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_vertex_buffer(0, wbuf.slice(..));
                    pass.draw(0..self.wireframe_line_count, 0..1);
                }
            }
        }

        // Render 3D Shaded Heat-Flux Streamtubes + Real-Time Advected Thermal Energy Particles
        if show_flux_arrows {
            if let (Some(vbuf), Some(ibuf)) = (&self.flux_tube_vbuf, &self.flux_tube_ibuf) {
                if self.flux_tube_icount > 0 {
                    if !xray_mode {
                        pass.set_pipeline(&self.flow_ghost_pipeline);
                        pass.set_vertex_buffer(0, vbuf.slice(..));
                        pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..self.flux_tube_icount, 0, 0..1);
                    }
                    pass.set_pipeline(&self.flow_pipeline);
                    pass.set_vertex_buffer(0, vbuf.slice(..));
                    pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..self.flux_tube_icount, 0, 0..1);
                }
            }
            if flux_pcount > 0 {
                if !xray_mode {
                    pass.set_pipeline(&self.particle_ghost_pipeline);
                    pass.set_vertex_buffer(0, self.flux_particle_vbuf.slice(..));
                    pass.draw(0..flux_pcount, 0..1);
                }
                pass.set_pipeline(&self.particle_pipeline);
                pass.set_vertex_buffer(0, self.flux_particle_vbuf.slice(..));
                pass.draw(0..flux_pcount, 0..1);
            }
        }

        // Render 3D Shaded CFD Fluid Streamtubes + Real-Time Advected Coolant Comet Particles
        if show_cfd_arrows {
            if let (Some(vbuf), Some(ibuf)) = (&self.cfd_tube_vbuf, &self.cfd_tube_ibuf) {
                if self.cfd_tube_icount > 0 {
                    pass.set_pipeline(&self.flow_pipeline);
                    pass.set_vertex_buffer(0, vbuf.slice(..));
                    pass.set_index_buffer(ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..self.cfd_tube_icount, 0, 0..1);
                }
            }
            if cfd_pcount > 0 {
                pass.set_pipeline(&self.particle_pipeline);
                pass.set_vertex_buffer(0, self.cfd_particle_vbuf.slice(..));
                pass.draw(0..cfd_pcount, 0..1);
            }
        }
    }
}

/// Evenly selects `round(total * keep_frac)` indices across `0..total` preserving spatial balance.
fn select_evenly_spaced(total: usize, keep_frac: f32, min_keep: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let want = ((total as f32 * keep_frac).round() as usize).clamp(min_keep.min(total), total);
    if want >= total {
        return (0..total).collect();
    }
    let mut out = Vec::with_capacity(want);
    for k in 0..want {
        let idx = ((k as f32 + 0.5) * (total as f32) / (want as f32)).floor() as usize;
        out.push(idx.min(total - 1));
    }
    out.dedup();
    out
}

/// Samples position, unit tangent, and color at normalized arc-length `u in [0..1]` along a curve.
fn sample_curve_at(nodes: &[StreamNode], u: f32) -> (Vec3, Vec3, [f32; 4]) {
    let n = nodes.len();
    if n == 0 {
        return (Vec3::ZERO, Vec3::X, [1.0; 4]);
    }
    if n == 1 {
        return (nodes[0].pos, Vec3::X, nodes[0].color);
    }
    let u = u.clamp(0.0, 1.0);
    // Binary search on monotonically increasing `arc_norm`
    let mut lo = 0usize;
    let mut hi = n - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if nodes[mid].arc_norm <= u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a = &nodes[lo];
    let b = &nodes[hi];
    let span = (b.arc_norm - a.arc_norm).max(1e-5);
    let w = ((u - a.arc_norm) / span).clamp(0.0, 1.0);
    let pos = a.pos.lerp(b.pos, w);
    let tan = (b.pos - a.pos).try_normalize().unwrap_or(Vec3::X);
    let col = [
        a.color[0] + (b.color[0] - a.color[0]) * w,
        a.color[1] + (b.color[1] - a.color[1]) * w,
        a.color[2] + (b.color[2] - a.color[2]) * w,
        a.color[3] + (b.color[3] - a.color[3]) * w,
    ];
    (pos, tan, col)
}

/// Generates camera-facing optical pearl orbs + curved 5-segment luminous comet wake ribbons
/// advecting along cached 3D streamlines with velocity/flux-modulated motion.
#[allow(clippy::too_many_arguments)]
fn emit_advected_particles(
    curves: &[CachedFlowCurve],
    eye: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    ext: f32,
    anim_time: f32,
    style: FlowVizSettings,
    is_flux: bool,
) -> Vec<ParticleVertex> {
    let mut out = Vec::with_capacity((curves.len() * 120).min(MAX_PARTICLE_VERTS));
    let thickness = style.thickness.clamp(0.45, 2.20);
    let orb_r = (ext * 0.0088 * (0.55 + 0.45 * thickness)).max(0.00035);
    let tail_half_w = orb_r * 0.48;
    let base_advect_rate = if is_flux { 0.24 } else { 0.34 };
    const TAIL_SEGS: usize = 5;

    for curve in curves {
        if curve.nodes.len() < 2 {
            continue;
        }
        let n_particles: usize = if curve.total_len < ext * 0.28 {
            2
        } else if curve.total_len < ext * 0.72 {
            3
        } else {
            4
        };
        let tail_arc = (if is_flux { 0.13 } else { 0.11 } * (0.75 + 0.35 * curve.speed_scale))
            .clamp(0.06, 0.18);

        for p_idx in 0..n_particles {
            if out.len() + 6 + TAIL_SEGS * 6 > MAX_PARTICLE_VERTS {
                return out;
            }
            let spacing = p_idx as f32 / n_particles as f32;
            let u_head =
                (curve.phase_offset + spacing + anim_time * base_advect_rate * curve.speed_scale)
                    .rem_euclid(1.0);
            // Smooth materialize/dissolve fade at streamline entry & exit
            let edge_fade =
                (u_head / 0.08).clamp(0.0, 1.0) * ((1.0 - u_head) / 0.10).clamp(0.0, 1.0);
            if edge_fade < 0.04 {
                continue;
            }

            // 1. Emit silky curved 5-segment comet wake ribbon hugging the 3D curve behind u_head
            let u_tail = (u_head - tail_arc).max(0.0);
            if u_head > u_tail + 0.008 {
                let mut prev_l = Vec3::ZERO;
                let mut prev_r = Vec3::ZERO;
                let mut prev_col = [1.0_f32; 4];
                let mut prev_t = 0.0_f32;
                for s_i in 0..=TAIL_SEGS {
                    let frac = s_i as f32 / TAIL_SEGS as f32;
                    let u_s = u_tail + (u_head - u_tail) * frac;
                    let (pos, tan, mut col) = sample_curve_at(&curve.nodes, u_s);
                    col[3] *= edge_fade;
                    let view_dir = (eye - pos).normalize_or_zero();
                    let side = view_dir.cross(tan).try_normalize().unwrap_or(cam_right);
                    let hw = tail_half_w * (0.20 + 0.80 * frac);
                    let pl = pos - side * hw;
                    let pr = pos + side * hw;
                    if s_i > 0 {
                        out.push(ParticleVertex {
                            pos: prev_l.to_array(),
                            color: prev_col,
                            uv: [prev_t, -1.0],
                            kind: 1.0,
                        });
                        out.push(ParticleVertex {
                            pos: prev_r.to_array(),
                            color: prev_col,
                            uv: [prev_t, 1.0],
                            kind: 1.0,
                        });
                        out.push(ParticleVertex {
                            pos: pr.to_array(),
                            color: col,
                            uv: [frac, 1.0],
                            kind: 1.0,
                        });
                        out.push(ParticleVertex {
                            pos: prev_l.to_array(),
                            color: prev_col,
                            uv: [prev_t, -1.0],
                            kind: 1.0,
                        });
                        out.push(ParticleVertex {
                            pos: pr.to_array(),
                            color: col,
                            uv: [frac, 1.0],
                            kind: 1.0,
                        });
                        out.push(ParticleVertex {
                            pos: pl.to_array(),
                            color: col,
                            uv: [frac, -1.0],
                            kind: 1.0,
                        });
                    }
                    prev_l = pl;
                    prev_r = pr;
                    prev_col = col;
                    prev_t = frac;
                }
            }

            // 2. Emit radiant camera-facing optical bokeh pearl orb at u_head
            let (head_pos, _, mut head_col) = sample_curve_at(&curve.nodes, u_head);
            head_col[3] = (head_col[3] * edge_fade).clamp(0.0, 1.0);
            let rx = cam_right * orb_r;
            let uy = cam_up * orb_r;
            let p00 = (head_pos - rx - uy).to_array();
            let p10 = (head_pos + rx - uy).to_array();
            let p11 = (head_pos + rx + uy).to_array();
            let p01 = (head_pos - rx + uy).to_array();
            out.push(ParticleVertex {
                pos: p00,
                color: head_col,
                uv: [-1.0, -1.0],
                kind: 0.0,
            });
            out.push(ParticleVertex {
                pos: p10,
                color: head_col,
                uv: [1.0, -1.0],
                kind: 0.0,
            });
            out.push(ParticleVertex {
                pos: p11,
                color: head_col,
                uv: [1.0, 1.0],
                kind: 0.0,
            });
            out.push(ParticleVertex {
                pos: p00,
                color: head_col,
                uv: [-1.0, -1.0],
                kind: 0.0,
            });
            out.push(ParticleVertex {
                pos: p11,
                color: head_col,
                uv: [1.0, 1.0],
                kind: 0.0,
            });
            out.push(ParticleVertex {
                pos: p01,
                color: head_col,
                uv: [-1.0, 1.0],
                kind: 0.0,
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Silky 3D Streamtube & Sculpted Arrowhead Cone Geometry Builders
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct StreamNode {
    pos: Vec3,
    radius: f32,
    color: [f32; 4],
    arc_norm: f32,
}

/// Computes total physical Euclidean arc length of a 3D streamline polyline.
fn polyline_length(nodes: &[StreamNode]) -> f32 {
    nodes
        .windows(2)
        .map(|w| (w[1].pos - w[0].pos).length())
        .sum()
}

/// Delicate CFD fluid aerodynamic palette: deep sapphire inlet -> luminous cyan/turquoise -> warm amber exhaust.
fn cfd_fluid_color(temp_frac: f32, speed_frac: f32) -> [f32; 4] {
    let t = temp_frac.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.55 {
        let u = t / 0.55;
        (0.10 + 0.10 * u, 0.56 + 0.36 * u, 1.00 - 0.06 * u)
    } else {
        let u = (t - 0.55) / 0.45;
        (0.20 + 0.80 * u, 0.92 - 0.28 * u, 0.94 - 0.72 * u)
    };
    let boost = 0.86 + 0.14 * speed_frac.clamp(0.0, 1.0);
    [
        (r * boost).min(1.0),
        (g * boost).min(1.0),
        (b * boost).min(1.0),
        0.88,
    ]
}

/// Radiant thermal-energy conduction palette (distinct from cool CFD airflow):
/// soft coral-rose cooled sink -> luminous solar amber-orange -> incandescent champagne white-gold heat source.
fn heat_flux_color(temp_frac: f32, flux_frac: f32) -> [f32; 4] {
    let t = temp_frac.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.5 {
        let u = t * 2.0;
        (0.94 + 0.06 * u, 0.34 + 0.34 * u, 0.52 - 0.34 * u)
    } else {
        let u = (t - 0.5) * 2.0;
        (1.00, 0.68 + 0.28 * u, 0.18 + 0.54 * u)
    };
    let alpha = 0.78 + 0.18 * flux_frac.clamp(0.0, 1.0);
    [r, g, b, alpha]
}

/// Applies Chaikin corner-cutting subdivision passes to turn discrete RK2 polylines into
/// buttery-smooth organic 3D curves while preserving exact endpoints.
fn chaikin_smooth_nodes(nodes: &[StreamNode], passes: usize) -> Vec<StreamNode> {
    if nodes.len() < 3 {
        return nodes.to_vec();
    }
    let lerp_node = |a: &StreamNode, b: &StreamNode, w: f32| StreamNode {
        pos: a.pos.lerp(b.pos, w),
        radius: a.radius + (b.radius - a.radius) * w,
        color: [
            a.color[0] + (b.color[0] - a.color[0]) * w,
            a.color[1] + (b.color[1] - a.color[1]) * w,
            a.color[2] + (b.color[2] - a.color[2]) * w,
            a.color[3] + (b.color[3] - a.color[3]) * w,
        ],
        arc_norm: a.arc_norm + (b.arc_norm - a.arc_norm) * w,
    };

    let mut cur = nodes.to_vec();
    for _ in 0..passes {
        if cur.len() < 3 || cur.len() > 220 {
            break;
        }
        let mut next = Vec::with_capacity(cur.len() * 2);
        next.push(cur[0]);
        for i in 0..cur.len() - 1 {
            next.push(lerp_node(&cur[i], &cur[i + 1], 0.25));
            next.push(lerp_node(&cur[i], &cur[i + 1], 0.75));
        }
        next.push(*cur.last().unwrap());
        cur = next;
    }
    cur
}

/// Extrudes a twist-free Parallel-Transport (Bishop) 8-sided cylindrical streamtube with fine
/// calligraphic tapered tips and sculpted 3D aerodynamic dart arrowheads at `cone_arc_positions`.
fn append_streamtube(
    nodes: &[StreamNode],
    flow_kind_phase: f32,
    cone_arc_positions: &[f32],
    verts: &mut Vec<FlowVertex>,
    indices: &mut Vec<u32>,
) {
    let n = nodes.len();
    if n < 2 {
        return;
    }
    const SIDES: usize = 8;
    let mut cos_sin = [(0.0_f32, 0.0_f32); SIDES];
    for (k, cs) in cos_sin.iter_mut().enumerate() {
        let ang = (k as f32 / SIDES as f32) * std::f32::consts::TAU;
        *cs = (ang.cos(), ang.sin());
    }

    // Compute smooth unit tangents along the polyline
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let d = if i == 0 {
            nodes[1].pos - nodes[0].pos
        } else if i == n - 1 {
            nodes[n - 1].pos - nodes[n - 2].pos
        } else {
            nodes[i + 1].pos - nodes[i - 1].pos
        };
        let t = d
            .try_normalize()
            .unwrap_or_else(|| tangents.last().copied().unwrap_or(Vec3::X));
        tangents.push(t);
    }

    // Parallel-Transport (Bishop) frame so the tube never twists awkwardly
    let mut normals = Vec::with_capacity(n);
    let mut binormals = Vec::with_capacity(n);
    let t0 = tangents[0];
    let ref_up = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let mut cur_n = t0.cross(ref_up).normalize_or_zero();
    if cur_n.length_squared() < 1e-6 {
        cur_n = Vec3::Y;
    }
    let mut cur_b = t0.cross(cur_n).normalize_or_zero();
    normals.push(cur_n);
    binormals.push(cur_b);

    for i in 1..n {
        let prev_t = tangents[i - 1];
        let next_t = tangents[i];
        let axis = prev_t.cross(next_t);
        let sin_a = axis.length();
        if sin_a > 1e-5 {
            let cos_a = prev_t.dot(next_t).clamp(-1.0, 1.0);
            let k = axis / sin_a;
            // Rodrigues rotation of cur_n around k by angle atan2(sin_a, cos_a)
            cur_n = (cur_n * cos_a + k.cross(cur_n) * sin_a + k * k.dot(cur_n) * (1.0 - cos_a))
                .normalize_or_zero();
        }
        cur_n = (cur_n - next_t * cur_n.dot(next_t)).normalize_or_zero();
        if cur_n.length_squared() < 1e-6 {
            let r_up = if next_t.z.abs() < 0.9 {
                Vec3::Z
            } else {
                Vec3::X
            };
            cur_n = next_t.cross(r_up).normalize_or_zero();
        }
        cur_b = next_t.cross(cur_n).normalize_or_zero();
        normals.push(cur_n);
        binormals.push(cur_b);
    }

    // Emit cylindrical tube rings with needle-fine calligraphic tip taper
    let base_v = verts.len() as u32;
    for i in 0..n {
        let nd = &nodes[i];
        let t_in = (nd.arc_norm / 0.12).clamp(0.0, 1.0);
        let t_out = ((1.0 - nd.arc_norm) / 0.12).clamp(0.0, 1.0);
        let smooth_end = {
            let e = t_in.min(t_out);
            e * e * (3.0 - 2.0 * e)
        };
        let r = nd.radius * (0.22 + 0.78 * smooth_end);
        let nrm = normals[i];
        let brm = binormals[i];
        for &(c, s) in &cos_sin {
            let radial = (nrm * c + brm * s).normalize_or_zero();
            verts.push(FlowVertex {
                pos: (nd.pos + radial * r).to_array(),
                normal: radial.to_array(),
                color: nd.color,
                flow_uv: [nd.arc_norm, flow_kind_phase],
            });
        }
    }

    for i in 0..n - 1 {
        let r0 = base_v + (i * SIDES) as u32;
        let r1 = base_v + ((i + 1) * SIDES) as u32;
        for k in 0..SIDES {
            let kn = (k + 1) % SIDES;
            let a = r0 + k as u32;
            let b = r0 + kn as u32;
            let c = r1 + k as u32;
            let d = r1 + kn as u32;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // Emit sculpted 3D sleek aerodynamic dart arrowheads at periodic stations along the tube
    for &target_s in cone_arc_positions {
        let mut best_i = 0usize;
        let mut best_d = f32::MAX;
        for (i, nd) in nodes.iter().enumerate() {
            let d = (nd.arc_norm - target_s).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        if best_d > 0.15 {
            continue;
        }
        let nd = &nodes[best_i];
        let t = tangents[best_i];
        let nrm = normals[best_i];
        let brm = binormals[best_i];
        let cone_r = nd.radius * 2.05;
        let cone_len = nd.radius * 6.8;
        let base_center = nd.pos - t * (cone_len * 0.42);
        let tip_pos = nd.pos + t * (cone_len * 0.58);
        let cone_col = [
            (nd.color[0] * 1.14).min(1.0),
            (nd.color[1] * 1.14).min(1.0),
            (nd.color[2] * 1.14).min(1.0),
            (nd.color[3] + 0.08).min(0.96),
        ];

        let tip_idx = verts.len() as u32;
        verts.push(FlowVertex {
            pos: tip_pos.to_array(),
            normal: t.to_array(),
            color: cone_col,
            flow_uv: [(nd.arc_norm + 0.025).min(1.0), flow_kind_phase],
        });
        let ring_start = verts.len() as u32;
        for &(c, s) in &cos_sin {
            let radial = (nrm * c + brm * s).normalize_or_zero();
            let side_nrm = (radial + t * 0.30).normalize_or_zero();
            verts.push(FlowVertex {
                pos: (base_center + radial * cone_r).to_array(),
                normal: side_nrm.to_array(),
                color: cone_col,
                flow_uv: [nd.arc_norm, flow_kind_phase],
            });
        }
        let cap_center_idx = verts.len() as u32;
        verts.push(FlowVertex {
            pos: base_center.to_array(),
            normal: (-t).to_array(),
            color: nd.color,
            flow_uv: [nd.arc_norm, flow_kind_phase],
        });

        for k in 0..SIDES {
            let kn = (k + 1) % SIDES;
            let a = ring_start + k as u32;
            let b = ring_start + kn as u32;
            indices.extend_from_slice(&[tip_idx, a, b]);
            indices.extend_from_slice(&[cap_center_idx, b, a]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kthermo_core::hx::HeatsinkParams;
    use kthermo_core::mesh3d::{ThermalScene3D, TriMesh};
    use kthermo_core::solver3d::solve_thermal_3d;

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()
    }

    fn small_solution() -> (ThermalScene3D, ThermalSolution3D) {
        let mut sc = ThermalScene3D::from_heatsink(&HeatsinkParams::default());
        sc.grid_resolution = 20;
        sc.transient_duration_s = 20.0;
        sc.transient_dt_s = 5.0;
        let sol = solve_thermal_3d(&sc).unwrap();
        (sc, sol)
    }

    fn shot(
        r: &ThermalRenderer3D,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: &OrbitCamera,
    ) -> image::RgbaImage {
        shot_with(r, device, queue, cam, true)
    }

    fn shot_with(
        r: &ThermalRenderer3D,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cam: &OrbitCamera,
        isotherms: bool,
    ) -> image::RgbaImage {
        let vp = OffscreenViewport::new(device, None, 320, 200);
        let mut enc = device.create_command_encoder(&Default::default());
        r.render_ex(
            queue,
            &mut enc,
            &vp,
            cam,
            SliceAxis::None,
            1.0,
            isotherms,
            false,
            false,
            false,
            false,
        );
        queue.submit(Some(enc.finish()));
        let png = vp.capture_png_bytes(device, queue).unwrap();
        image::load_from_memory(&png).unwrap().to_rgba8()
    }

    #[test]
    fn facets_of_tiny_parts_can_be_picked() {
        // A 0.2 mm cube of 0.01 mm facets, far below the old absolute determinant cutoff.
        let n = 20;
        let step = 1.0e-5_f32;
        let mut mesh = TriMesh::default();
        for j in 0..=n {
            for i in 0..=n {
                mesh.positions
                    .push([(i as f32 - 10.0) * step, (j as f32 - 10.0) * step, 0.0]);
                mesh.normals.push([0.0, 0.0, 1.0]);
            }
        }
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                mesh.indices.push([a, a + 1, a + n + 2]);
                mesh.indices.push([a, a + n + 2, a + n + 1]);
            }
        }
        let mut scene = ThermalScene3D::from_heatsink(&HeatsinkParams::default());
        scene.bodies.truncate(1);
        scene.bodies[0].mesh = mesh;
        let mut cam = OrbitCamera::default();
        cam.fit_bounds([-1e-4, -1e-4, -1e-5], [1e-4, 1e-4, 1e-5]);
        cam.set_preset(CameraViewPreset::Top);
        let hit = pick_body_face(&cam, 1.0, 0.47, 0.52, &scene).expect("face under the cursor");
        assert_eq!(hit.body_idx, 0);
        assert!(hit.pos_m[0].abs() < 1e-4 && hit.pos_m[1].abs() < 1e-4);
    }

    #[test]
    fn large_and_tiny_models_can_be_framed_and_zoomed() {
        for size in [1e-4_f32, 0.05, 30.0] {
            let mut cam = OrbitCamera::default();
            cam.fit_bounds([0.0; 3], [size; 3]);
            for aspect in [0.5, 1.0, 1.8] {
                for i in 0..8 {
                    let corner = std::array::from_fn(|a| if i >> a & 1 == 1 { size } else { 0.0 });
                    let (x, y) = cam.project_to_screen(aspect, corner).unwrap();
                    assert!(
                        (0.005..0.995).contains(&x) && (0.005..0.995).contains(&y),
                        "{size} m corner {corner:?} at {x}, {y} (aspect {aspect})"
                    );
                }
            }
            // The model fills a good part of the view instead of being a dot.
            let (x0, _) = cam.project_to_screen(1.0, [0.0; 3]).unwrap();
            let (x1, _) = cam.project_to_screen(1.0, [size, 0.0, 0.0]).unwrap();
            assert!((x1 - x0).abs() > 0.15, "{size} m model spans {x0}..{x1}");
            let fitted = cam.distance;
            cam.zoom(1.02);
            assert!((cam.distance / fitted - 1.02).abs() < 1e-3);
        }
    }

    #[test]
    fn viewport_keeps_its_aspect_ratio_within_the_device_limit() {
        assert_eq!(viewport_size(901, 703, 8192), (901, 703));
        let (w, h) = viewport_size(10_000, 2_500, 4096);
        assert_eq!((w, h), (4096, 1024));
    }

    #[test]
    fn single_colour_surfaces_are_not_on_an_isotherm() {
        let scaled = NO_ISOTHERM_NORM * 14.0;
        let dist = ((scaled + 0.5).fract() - 0.5).abs();
        assert!(dist > 0.45, "contour line at distance {dist}");
    }

    #[test]
    fn topology_colours_follow_the_computed_temperatures() {
        let cfg = kthermo_core::topology_opt::TopologyOptConfig {
            dims: [8, 8, 4],
            ..Default::default()
        };
        let topo = kthermo_core::topology_opt::run_thermal_topology_opt(&cfg).unwrap();
        let (lo, hi) = topo
            .temps_c
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &t| {
                (a.min(t), b.max(t))
            });
        let hottest = (0..topo.temps_c.len())
            .max_by(|&a, &b| topo.temps_c[a].total_cmp(&topo.temps_c[b]))
            .unwrap();
        let ts: Vec<(f32, [f32; 3])> = topo
            .extracted_mesh
            .positions
            .iter()
            .map(|&p| (topology_temperature_c(&topo, p), p))
            .collect();
        assert!(ts.iter().all(|(t, _)| *t >= lo - 1e-3 && *t <= hi + 1e-3));
        let (_, at) = ts.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        // The hottest vertex touches the neighbourhood of the hottest cell.
        let [nx, ny, _] = topo.dims;
        let cell = [hottest % nx, (hottest / nx) % ny, hottest / (nx * ny)];
        for a in 0..3 {
            let d = topo.domain_size_m[a] / topo.dims[a] as f32;
            let org = if a == 2 {
                0.0
            } else {
                -0.5 * topo.domain_size_m[a]
            };
            let center = org + (cell[a] as f32 + 0.5) * d;
            assert!((at[a] - center).abs() <= 2.6 * d, "axis {a}");
        }
    }

    #[test]
    fn a_solution_with_few_streamlines_uploads() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let (_, mut sol) = small_solution();
        sol.flux_streamlines.truncate(2);
        let mut r = ThermalRenderer3D::new(&device);
        r.upload_solution(
            &device,
            &sol,
            ColormapKind::Ironbow,
            FieldMode3D::Temperature,
            None,
        );
    }

    #[test]
    fn recolouring_a_frame_draws_the_same_picture_as_a_full_upload() {
        let Some((device, queue)) = test_device() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let (sc, sol) = small_solution();
        assert!(sol.transient_frames.len() >= 3);
        let mut cam = OrbitCamera::default();
        cam.fit_bounds(sol.grid_min, sol.grid_max);
        let mode = FieldMode3D::Temperature;
        let map = ColormapKind::Ironbow;
        let mut full = ThermalRenderer3D::new(&device);
        full.upload_solution(&device, &sol, map, mode, Some(1));
        let mut quick = ThermalRenderer3D::new(&device);
        quick.upload_solution(&device, &sol, map, mode, None);
        let steady = shot(&quick, &device, &queue, &cam);
        assert!(quick.recolor_solution(&queue, &sol, None, map, mode, Some(1), None));
        let a = shot(&full, &device, &queue, &cam);
        assert_eq!(a, shot(&quick, &device, &queue, &cam));
        assert_ne!(a, steady);

        // A scene without a solution shows its geometry, not the previous result.
        quick.upload_unsolved_scene(&device, &sc, &[]);
        let grey = shot(&quick, &device, &queue, &cam);
        assert_ne!(grey, a);
        let mid = grey.get_pixel(160, 110);
        let spread = mid.0[..3].iter().max().unwrap() - mid.0[..3].iter().min().unwrap();
        assert!(spread < 40, "neutral colour expected, got {mid:?}");
    }

    #[test]
    fn values_beyond_a_locked_range_keep_their_colour() {
        let Some((device, queue)) = test_device() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let (_, sol) = small_solution();
        let mut cam = OrbitCamera::default();
        cam.fit_bounds(sol.grid_min, sol.grid_max);
        let mut r = ThermalRenderer3D::new(&device);
        for range in [(-20.0, 0.0), (900.0, 1000.0)] {
            r.upload_solution_with_mesh_ex(
                &device,
                &sol,
                None,
                ColormapKind::Ironbow,
                FieldMode3D::Temperature,
                None,
                Some(range),
            );
            assert!(
                shot_with(&r, &device, &queue, &cam, true)
                    == shot_with(&r, &device, &queue, &cam, false),
                "contour lines on a surface that is entirely outside {range:?}"
            );
        }
    }

    /// `cargo test --release -- --ignored --nocapture playback_cost` prints the cost per frame.
    #[test]
    #[ignore = "timing only"]
    fn playback_cost() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut sc = ThermalScene3D::from_heatsink(&HeatsinkParams {
            fin_count: 24,
            ..Default::default()
        });
        sc.cfd.enabled = true;
        sc.transient_duration_s = 20.0;
        sc.transient_dt_s = 5.0;
        let sol = solve_thermal_3d(&sc).unwrap();
        let (map, mode) = (ColormapKind::Ironbow, FieldMode3D::Temperature);
        let mut r = ThermalRenderer3D::new(&device);
        let n = 50;
        let t0 = std::time::Instant::now();
        for i in 0..n {
            r.upload_solution(&device, &sol, map, mode, Some(i % 4));
        }
        let full = t0.elapsed() / n as u32;
        let t0 = std::time::Instant::now();
        for i in 0..n {
            assert!(r.recolor_solution(&queue, &sol, None, map, mode, Some(i % 4), None));
        }
        let quick = t0.elapsed() / n as u32;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            std::hint::black_box(sol.clone());
        }
        println!(
            "{} vertices: full upload {full:?}, recolour {quick:?}, solution clone {:?}",
            sol.combined_mesh.positions.len(),
            t0.elapsed() / n as u32
        );
    }
}
