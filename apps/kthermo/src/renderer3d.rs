//! Hardware-accelerated `wgpu` 3D Thermal Field Renderer (`wgpu 29`):
//! - Scientific colormaps (Ironbow, Turbo, Inferno, Viridis, Coolwarm)
//! - Isotherm contour lines directly on 3D surfaces
//! - Interactive X/Y/Z cross-section slicing plane with two-sided lighting
//! - Heat-flux 3D vector arrows (`q'' = -k \nabla T`) & reference coordinate grid
//! - Fragment-shader colormap LUT (smooth gradation), temperature cross-section caps with isotherms
//! - Movable vector-glyph slice plane (heat flux `-k grad T` / 3D CFD velocity) colored by magnitude
//! - Offscreen PNG capture (`capture_png_bytes`) for MCP `capture_thermal_viewport` and headless tests!

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;

use std::cell::{Cell, RefCell};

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
    /// Streamline density multiplier (`0.35..=FLOW_DENSITY_MAX`, default `1.5`).
    pub density: f32,
    /// Streamtube, dart, and particle thickness scale (`0.45..=2.20`, default `1.0`).
    pub thickness: f32,
    /// Animated comet pulse & particle advection speed multiplier (`0.25..=2.50`, default `1.0`).
    pub speed: f32,
    /// Render real-time advected 3D luminous particles & curved comet wake trails.
    pub show_particles: bool,
    /// Render animated luminous comet pulses traveling along streamtubes.
    pub show_pulses: bool,
    /// Color streamlines & particles by local speed / heat-flux magnitude (with a legend) instead
    /// of the artistic temperature-tinted palette.
    pub color_by_magnitude: bool,
}

/// Upper bound of the streamline density slider (fraction of the solver's streamline pool x 3).
pub const FLOW_DENSITY_MAX: f32 = 3.0;
/// Total streamtube node budget per flow kind (level-of-detail cap for dense streamline webs).
const FLOW_NODE_BUDGET: usize = 26_000;

impl Default for FlowVizSettings {
    fn default() -> Self {
        Self {
            density: 1.5,
            thickness: 1.0,
            speed: 1.0,
            show_particles: true,
            show_pulses: true,
            color_by_magnitude: true,
        }
    }
}

impl FlowVizSettings {
    pub fn is_default(&self) -> bool {
        (self.density - 1.5).abs() < 0.01
            && (self.thickness - 1.0).abs() < 0.01
            && (self.speed - 1.0).abs() < 0.01
            && self.show_particles
            && self.show_pulses
            && self.color_by_magnitude
    }

    /// Fraction of the streamline pool to draw for the current density.
    fn keep_frac(&self) -> f32 {
        (self.density.clamp(0.35, FLOW_DENSITY_MAX) / FLOW_DENSITY_MAX).clamp(0.12, 1.0)
    }
}

/// Flow-speed palette (Viridis lifted off black so slow flow stays visible on the dark backdrop).
pub fn flow_speed_color(frac: f32) -> [f32; 3] {
    ColormapKind::Viridis.sample(0.10 + 0.90 * frac.clamp(0.0, 1.0))
}

/// Heat-flux magnitude palette (Inferno lifted off black).
pub fn flux_mag_color(frac: f32) -> [f32; 3] {
    ColormapKind::Inferno.sample(0.22 + 0.76 * frac.clamp(0.0, 1.0))
}

/// Which vector field the glyph slice plane samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlyphField {
    /// Conduction heat flux `q'' = -k grad T` inside solids [W/m^2].
    HeatFlux,
    /// 3D Navier-Stokes fluid velocity [m/s] (needs a 3D CFD result).
    Velocity,
}

/// Movable vector-glyph slice plane settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphSliceSettings {
    pub enabled: bool,
    pub field: GlyphField,
    /// Plane normal axis (`SliceAxis::None` is treated as Z).
    pub axis: SliceAxis,
    /// Plane position along `axis` as a fraction of the domain (`0..=1`).
    pub frac: f32,
    /// Glyph count along the longer in-plane axis (`8..=56`).
    pub resolution: u32,
    /// Arrow length / thickness scale (`0.4..=2.5`).
    pub scale: f32,
}

impl Default for GlyphSliceSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            field: GlyphField::HeatFlux,
            axis: SliceAxis::Z,
            frac: 0.5,
            resolution: 24,
            scale: 1.0,
        }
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

const MAX_PARTICLE_VERTS: usize = 65_536;
/// Resolution of the fragment-shader colormap lookup texture.
const LUT_SIZE: u32 = 256;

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
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 0.015),
            yaw: -0.68,
            pitch: 0.52,
            distance: 0.19,
            fov_y_rad: 42.0_f32.to_radians(),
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
        // Empty scenes report ±inf bounds; never poison the camera with NaN/inf.
        if !mn.is_finite() || !mx.is_finite() || mx.cmplt(mn).any() {
            return;
        }
        self.target = 0.5 * (mn + mx);
        let radius = (0.5 * (mx - mn)).length().max(0.01);
        self.distance = radius * 2.55;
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
        let near = (self.distance * 0.01).max(0.0005);
        let far = (self.distance * 25.0).max(5.0);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), near, far);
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
}

/// Interactive 3D surface ray-pick reading at the exact clicked triangle point.
#[derive(Clone, Debug)]
pub struct PickedSurfacePoint {
    pub pos_m: [f32; 3],
    pub temp_c: f32,
    pub flux_w_m2: f32,
    pub stress_mpa: f32,
    /// Hit triangle vertex indices + barycentric weights (probe `T(t)` over transient frames).
    pub tri: [u32; 3],
    pub bary: [f32; 3],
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
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let pvec = ray_d.cross(e2);
        let det = e1.dot(pvec);
        if det.abs() < 1e-10 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tvec = ray_o - v0;
        let u = tvec.dot(pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qvec = tvec.cross(e1);
        let v = ray_d.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = e2.dot(qvec) * inv_det;
        if t > 1e-5 && t < best_t {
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
                tri: [i0, i1, i2],
                bary: [w0, u, v],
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
    let (ray_o, ray_d) = camera.screen_ray(aspect, nx, ny);
    let mut best_t = f32::INFINITY;
    let mut best: Option<PickedBodyFace> = None;

    for (bi, body) in scene.bodies.iter().enumerate() {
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
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let pvec = ray_d.cross(e2);
            let det = e1.dot(pvec);
            if det.abs() < 1e-10 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = ray_o - v0;
            let u = tvec.dot(pvec) * inv_det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qvec = tvec.cross(e1);
            let v = ray_d.dot(qvec) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = e2.dot(qvec) * inv_det;
            if t > 1e-5 && t < best_t {
                best_t = t;
                let n = e1.cross(e2).normalize_or_zero();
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
                    pos_m: (ray_o + ray_d * t).to_array(),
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
@group(0) @binding(1)
var lut_tex: texture_2d<f32>;
@group(0) @binding(2)
var lut_samp: sampler;

struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vi: u32) -> BgOut {
    var out: BgOut;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 1.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    // Studio backdrop: cool slate gradient (lighter horizon at top) + soft radial vignette.
    let top = vec3<f32>(0.150, 0.180, 0.245);
    let bottom = vec3<f32>(0.030, 0.036, 0.052);
    let t = smoothstep(0.0, 1.0, clamp(in.uv.y, 0.0, 1.0));
    var c = mix(bottom, top, t);
    let d = distance(in.uv, vec2<f32>(0.5, 0.56));
    c = c * (1.0 - 0.30 * smoothstep(0.35, 1.00, d));
    // Ordered-noise dither hides 8-bit gradient banding
    let n = fract(sin(dot(in.clip_pos.xy, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    c = c + vec3<f32>((n - 0.5) / 255.0);
    return vec4<f32>(pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2)), 1.0);
}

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
    // Soft wrap lighting on the fill light keeps shadowed fins readable
    let ndl2 = clamp((dot(n, l2) + 0.35) / 1.35, 0.0, 1.0);
    let h1 = normalize(l1 + v);
    let spec = pow(max(dot(n, h1), 0.0), 48.0) * 0.16;
    // Sky/ground hemispherical ambient (Z-up)
    let hemi = mix(0.38, 0.56, 0.5 * n.z + 0.5);
    let shade = hemi + 0.46 * ndl1 + 0.16 * ndl2;
    // Cool rim light separates silhouettes from the dark backdrop
    let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);

    // scalar_norm >= 0: sample the colormap LUT per fragment (smooth gradation across large
    // triangles); < 0: vertex-colored mesh (A/B diff, isosurface) encoded as `-s - 1`.
    var base_srgb = in.color;
    var s_iso = in.scalar_norm;
    if in.scalar_norm >= 0.0 {
        let u = (clamp(in.scalar_norm, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
        base_srgb = textureSampleLevel(lut_tex, lut_samp, vec2<f32>(u, 0.5), 0.0).rgb;
    } else {
        s_iso = -in.scalar_norm - 1.0;
    }
    // Linearize sRGB color so hardware Rgba8UnormSrgb encodes once accurately
    let base_lin = pow(clamp(base_srgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    var lit = base_lin * shade + vec3<f32>(spec) + vec3<f32>(0.30, 0.42, 0.62) * (rim * 0.10);

    // Crisp anti-aliased isotherm contour lines
    if u_globals.params.y > 0.5 {
        let bands = max(u_globals.params.z, 4.0);
        let scaled = s_iso * bands;
        let dist = abs(fract(scaled + 0.5) - 0.5);
        let fw = max(fwidth(scaled), 0.002);
        let line_alpha = 1.0 - smoothstep(0.0, fw * 1.35, dist);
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
    // flow_uv.y >= 2.0 marks static vector glyphs: no pulses and never clipped by the slice plane
    let is_static = in.flow_uv.y >= 2.0;
    if u_globals.params.x > 0.5 && !is_static {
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
    let is_flux = in.flow_uv.y >= 0.5 && !is_static;
    let phase_off = fract(in.flow_uv.y * 2.0);
    let anim_t = u_globals.flow_params.x;
    let freq = max(u_globals.flow_params.w, 1.0);
    let speed = select(0.58, 0.44, is_flux);
    let phase = fract(s * freq - anim_t * speed + phase_off);
    let trail = pow(smoothstep(0.18, 0.96, phase), 1.8);
    let head = pow(phase, 13.0);
    let pulse = (0.30 * trail + 1.25 * head) * u_globals.flow_params.z * select(1.0, 0.0, is_static);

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
    /// Normalized time-of-flight `0..=1` per node (`int ds / |u|`): particles accelerate through
    /// fast channels and linger in slow recirculation instead of moving at constant arc speed.
    time_norm: Vec<f32>,
    total_len: f32,
    speed_scale: f32,
    phase_offset: f32,
}

pub struct ThermalRenderer3D {
    bg_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    xray_mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    flow_pipeline: wgpu::RenderPipeline,
    flow_ghost_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    particle_ghost_pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buf: Option<wgpu::Buffer>,
    index_buf: Option<wgpu::Buffer>,
    index_count: u32,
    /// Vertex count of the last full thermal mesh upload (enables the recolor-only fast path).
    mesh_vertex_count: usize,
    /// `true` while `vertex_buf` holds the standard thermal mesh (not A/B diff or topology preview).
    recolor_ok: bool,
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
    /// Blend factor `0..1` between `transient_frame` and the next frame (smooth slow-motion playback).
    pub transient_alpha: f32,
    /// Number of isotherm contour bands drawn across the color range.
    pub isotherm_bands: f32,
    /// Max heat-flux magnitude of the drawn heat-flow streamlines [W/m^2] (legend range).
    pub flux_mag_max: Option<f32>,
    /// Fluid speed range `(min, max)` of the drawn CFD streamlines [m/s] (legend range).
    pub cfd_speed_range: Option<(f32, f32)>,
    /// Field and max magnitude of the glyph slice plane (legend range).
    pub glyph_legend: Option<(GlyphField, f32)>,
    /// `true` while the CFD tube buffers hold 3D Navier-Stokes streamlines (not channel CFD).
    pub cfd3d_active: bool,
    lut_texture: wgpu::Texture,
    /// Colormap the mesh scalars were last mapped with (drives the LUT texture).
    current_colormap: ColormapKind,
    lut_uploaded: Cell<Option<ColormapKind>>,
    vert_scratch: Vec<ThermalVertex>,
    particle_scratch: RefCell<Vec<ParticleVertex>>,
    cap_vbuf: Option<wgpu::Buffer>,
    cap_ibuf: Option<wgpu::Buffer>,
    cap_icount: u32,
    glyph_vbuf: Option<wgpu::Buffer>,
    glyph_ibuf: Option<wgpu::Buffer>,
    glyph_icount: u32,
    glyph_line_buf: Option<wgpu::Buffer>,
    glyph_line_count: u32,
}

pub struct OffscreenViewport {
    pub color_tex: wgpu::Texture,
    pub render_view: wgpu::TextureView,
    /// Multisampled color target (resolved into `render_view`) when MSAA is enabled.
    pub msaa_view: Option<wgpu::TextureView>,
    pub depth_view: wgpu::TextureView,
    pub egui_tex_id: Option<egui::TextureId>,
    pub width: u32,
    pub height: u32,
}

impl OffscreenViewport {
    pub const RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    pub const SAMPLED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
    /// 4× MSAA: guaranteed by WebGPU for `Rgba8UnormSrgb` + `Depth32Float` on every backend
    /// (Vulkan, Metal, DX12, GLES) and removes the jagged fin/edge aliasing of the 3D viewport.
    pub const MSAA_SAMPLES: u32 = 4;

    pub fn multisample_state() -> wgpu::MultisampleState {
        wgpu::MultisampleState {
            count: Self::MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }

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

        let msaa_view = (Self::MSAA_SAMPLES > 1).then(|| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("kthermo msaa color"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: Self::MSAA_SAMPLES,
                    dimension: wgpu::TextureDimension::D2,
                    format: Self::RENDER_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kthermo depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: Self::MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: Self::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            color_tex,
            render_view,
            msaa_view,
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
        let round = |v: u32| v.max(64).div_ceil(32) * 32;
        let (rw, rh) = (round(width), round(height));
        if rw == self.width && rh == self.height {
            return;
        }
        if let Some(id) = self.egui_tex_id.take() {
            egui_renderer.free_texture(&id);
        }
        *self = Self::new(device, Some(egui_renderer), rw, rh);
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
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // 256-entry colormap lookup texture: the mesh shader samples it per fragment so color
        // gradation stays smooth across large triangles (no RGB interpolation banding).
        let lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kthermo colormap lut"),
            size: wgpu::Extent3d {
                width: LUT_SIZE,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_view = lut_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("kthermo colormap lut sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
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
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&lut_sampler),
                },
            ],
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
            multisample: OffscreenViewport::multisample_state(),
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
            multisample: OffscreenViewport::multisample_state(),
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
            multisample: OffscreenViewport::multisample_state(),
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
            multisample: OffscreenViewport::multisample_state(),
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
            multisample: OffscreenViewport::multisample_state(),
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
            multisample: OffscreenViewport::multisample_state(),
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
                multisample: OffscreenViewport::multisample_state(),
                multiview_mask: None,
                cache: None,
            });

        // Full-screen studio backdrop (vertical gradient + vignette + dither), drawn first each frame.
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("kthermo backdrop pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bg"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bg"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OffscreenViewport::RENDER_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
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
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: OffscreenViewport::multisample_state(),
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

        let _ = &bind_layout;
        Self {
            bg_pipeline,
            mesh_pipeline,
            xray_mesh_pipeline,
            line_pipeline,
            flow_pipeline,
            flow_ghost_pipeline,
            particle_pipeline,
            particle_ghost_pipeline,
            bind_layout,
            uniform_buf,
            bind_group,
            vertex_buf: None,
            index_buf: None,
            index_count: 0,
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
            mesh_vertex_count: 0,
            recolor_ok: false,
            cached_flux_curves: Vec::new(),
            cached_cfd_curves: Vec::new(),
            flow_ext: 0.08,
            flow_style: FlowVizSettings::default(),
            scene_bounds: ([-0.05; 3], [0.05; 3]),
            scalar_range: (25.0, 75.0),
            transient_alpha: 0.0,
            isotherm_bands: 14.0,
            flux_mag_max: None,
            cfd_speed_range: None,
            glyph_legend: None,
            cfd3d_active: false,
            lut_texture,
            current_colormap: ColormapKind::Ironbow,
            lut_uploaded: Cell::new(None),
            vert_scratch: Vec::new(),
            particle_scratch: RefCell::new(Vec::with_capacity(8192)),
            cap_vbuf: None,
            cap_ibuf: None,
            cap_icount: 0,
            glyph_vbuf: None,
            glyph_ibuf: None,
            glyph_icount: 0,
            glyph_line_buf: None,
            glyph_line_count: 0,
        }
    }

    /// Uploads the colormap lookup texture when the mapped colormap changed.
    fn ensure_lut(&self, queue: &wgpu::Queue) {
        if self.lut_uploaded.get() == Some(self.current_colormap) {
            return;
        }
        let mut texels = Vec::with_capacity((LUT_SIZE * 4) as usize);
        for i in 0..LUT_SIZE {
            let c = self
                .current_colormap
                .sample(i as f32 / (LUT_SIZE - 1) as f32);
            for ch in c {
                texels.push((ch.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            texels.push(255);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.lut_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_SIZE * 4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: LUT_SIZE,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        self.lut_uploaded.set(Some(self.current_colormap));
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

    /// Maps the selected scalar field (temperature / heat flux / stress, optionally at a transient
    /// frame blended with the next one by `transient_alpha`) to colormapped vertices in
    /// `vert_scratch` (reused across frames) and updates `scalar_range` for the legend.
    fn build_colored_vertices(
        &mut self,
        sol: &ThermalSolution3D,
        mesh: &kthermo_core::mesh3d::TriMesh,
        colormap: ColormapKind,
        field_mode: FieldMode3D,
        transient_frame: Option<usize>,
        manual_range: Option<(f32, f32)>,
    ) {
        self.current_colormap = colormap;
        let alpha = self.transient_alpha.clamp(0.0, 1.0);
        let (temps_a, temps_b): (&[f32], Option<&[f32]>) =
            match transient_frame.and_then(|idx| sol.transient_frames.get(idx).map(|f| (idx, f))) {
                Some((idx, fa)) => {
                    let next = (alpha > 1e-4)
                        .then(|| sol.transient_frames.get(idx + 1))
                        .flatten()
                        .map(|fb| fb.vertex_temps_k.as_slice())
                        .filter(|b| b.len() == fa.vertex_temps_k.len());
                    (fa.vertex_temps_k.as_slice(), next)
                }
                None => (sol.vertex_temps_k.as_slice(), None),
            };
        let n_vals = match field_mode {
            FieldMode3D::Temperature => temps_a.len(),
            FieldMode3D::HeatFlux => sol.vertex_flux_w_m2.len(),
            FieldMode3D::ThermalStress => sol.vertex_stress_mpa.len(),
            FieldMode3D::DeltaT => 0,
        };
        let scalar_at = |i: usize| -> Option<f32> {
            let v = match field_mode {
                FieldMode3D::Temperature => {
                    let a = *temps_a.get(i)?;
                    let k = match temps_b.and_then(|b| b.get(i)) {
                        Some(&b) => a + (b - a) * alpha,
                        None => a,
                    };
                    k - 273.15
                }
                FieldMode3D::HeatFlux => *sol.vertex_flux_w_m2.get(i)?,
                FieldMode3D::ThermalStress => *sol.vertex_stress_mpa.get(i)?,
                FieldMode3D::DeltaT => return None,
            };
            v.is_finite().then_some(v)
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
            // NaN-safe min/max (fluid/void samples are skipped)
            (0..n_vals)
                .filter_map(scalar_at)
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v), hi.max(v))
                })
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

        let mut out = std::mem::take(&mut self.vert_scratch);
        out.clear();
        out.extend(mesh.positions.iter().enumerate().map(|(i, &pos)| {
            let nrm = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let val = scalar_at(i).unwrap_or(lo);
            let norm = ((val - lo) / span).clamp(0.0, 1.0);
            ThermalVertex {
                pos,
                normal: nrm,
                color: colormap.sample(norm),
                scalar_norm: norm,
            }
        }));
        self.vert_scratch = out;
    }

    /// Fast path for colormap / field-mode / transient-frame changes: rewrites only the colors of the
    /// already-uploaded mesh (no index, wireframe, grid or streamtube rebuild). Returns `false` when
    /// the GPU geometry does not match and a full [`Self::upload_solution_with_mesh_ex`] is required.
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
        if !self.recolor_ok || field_mode == FieldMode3D::DeltaT {
            return false;
        }
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        if mesh.positions.len() != self.mesh_vertex_count || self.vertex_buf.is_none() {
            return false;
        }
        self.build_colored_vertices(
            sol,
            mesh,
            colormap,
            field_mode,
            transient_frame,
            manual_range,
        );
        if let Some(vbuf) = &self.vertex_buf {
            queue.write_buffer(vbuf, 0, bytemuck::cast_slice(&self.vert_scratch));
        }
        true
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
        let _ = &self.bind_layout;
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        self.scene_bounds = (sol.grid_min, sol.grid_max);

        self.build_colored_vertices(
            sol,
            mesh,
            colormap,
            field_mode,
            transient_frame,
            manual_range,
        );
        let verts = &self.vert_scratch;

        let flat_indices: Vec<u32> = mesh.indices.iter().flatten().copied().collect();
        self.index_count = flat_indices.len() as u32;
        if !verts.is_empty() && !flat_indices.is_empty() {
            self.vertex_buf = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo mesh vbuf"),
                    contents: bytemuck::cast_slice(verts),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
            );
            self.index_buf = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo mesh ibuf"),
                    contents: bytemuck::cast_slice(&flat_indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            );
        } else {
            self.vertex_buf = None;
            self.index_buf = None;
        }
        self.mesh_vertex_count = verts.len();
        self.recolor_ok = !verts.is_empty() && !flat_indices.is_empty();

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
        self.wireframe_line_buf = if !wf_lines.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo wireframe lines"),
                    contents: bytemuck::cast_slice(&wf_lines),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        };

        // Reference floor grid + XYZ axis triad
        let mn = Vec3::from_array(sol.grid_min);
        let mx = Vec3::from_array(sol.grid_max);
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
        self.grid_line_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo grid lines"),
                contents: bytemuck::cast_slice(&grid_lines),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );

        self.flow_ext = ext;
        let style = self.flow_style;
        self.rebuild_flow_geometry(device, sol, style);
    }

    /// Rebuilds 3D heat-flux & CFD streamtube GPU buffers + cached advection curves instantaneously
    /// when flow density, thickness or color controls change (zero 3D solver re-run required).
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

        let thickness = style.thickness.clamp(0.45, 2.20);
        let keep_frac = style.keep_frac();
        let by_mag = style.color_by_magnitude;

        // 1. Delicate 3D Shaded Heat-Flux Streamtubes + Cached Curves for Particle Advection
        let mut flux_verts: Vec<FlowVertex> = Vec::new();
        let mut flux_indices: Vec<u32> = Vec::new();
        self.cached_flux_curves.clear();
        self.flux_mag_max = None;
        let base_flux_r = (ext * 0.0026 * thickness).max(0.00010);
        if !sol.flux_streamlines.is_empty() {
            let max_q = sol
                .flux_streamlines
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.flux_w_m2))
                .filter(|q| q.is_finite())
                .fold(1.0_f32, f32::max);
            self.flux_mag_max = Some(max_q);
            let t_lo = sol.t_min_k as f32;
            let t_span = (sol.t_max_k - sol.t_min_k).abs().max(1.0) as f32;
            // Heat-flux seeds are already Poisson-ordered, so taking the top `want` preserves uniform 3D spacing!
            let want = ((sol.flux_streamlines.len() as f32 * keep_frac).round() as usize).clamp(
                4.min(sol.flux_streamlines.len()),
                sol.flux_streamlines.len(),
            );
            let max_nodes = (FLOW_NODE_BUDGET / want.max(1)).clamp(40, 260);

            for (sl_idx, sl) in sol.flux_streamlines.iter().take(want).enumerate() {
                let raw: Vec<StreamNode> = sl
                    .points
                    .iter()
                    .map(|pt| {
                        let tf = ((pt.temp_k - t_lo) / t_span).clamp(0.0, 1.0);
                        let qf = (pt.flux_w_m2 / max_q).clamp(0.0, 1.0).sqrt();
                        let color = if by_mag {
                            let c = flux_mag_color(qf);
                            [c[0], c[1], c[2], 0.92]
                        } else {
                            heat_flux_color(tf, qf)
                        };
                        StreamNode {
                            pos: Vec3::from_array(pt.pos),
                            radius: base_flux_r * (0.64 + 0.54 * qf),
                            color,
                            arc_norm: pt.arc_norm,
                            mag: qf,
                        }
                    })
                    .collect();
                let phase_off = (sl_idx as f32 * 0.618_034).fract();
                if let Some(curve) = extrude_flow_curve(
                    raw,
                    1.0 + phase_off * 0.48,
                    phase_off,
                    ext,
                    [0.24, 0.56],
                    max_nodes,
                    &mut flux_verts,
                    &mut flux_indices,
                ) {
                    self.cached_flux_curves.push(curve);
                }
            }
        } else {
            let max_q = sol
                .flux_vectors
                .iter()
                .map(|(_, q)| Vec3::from_array(*q).length())
                .filter(|q| q.is_finite())
                .fold(1.0_f32, f32::max);
            self.flux_mag_max = (!sol.flux_vectors.is_empty()).then_some(max_q);
            let arrow_scale = ext * 0.14;
            for (idx, &(orig, q)) in sol.flux_vectors.iter().enumerate() {
                let qv = Vec3::from_array(q);
                let qf = (qv.length() / max_q).clamp(0.0, 1.0).sqrt();
                let len = (0.35 + 0.65 * qf) * arrow_scale;
                if let Some(dir) = qv.try_normalize() {
                    let p0 = Vec3::from_array(orig);
                    let p1 = p0 + dir * len;
                    let col = |tf: f32| {
                        if by_mag {
                            let c = flux_mag_color(qf);
                            [c[0], c[1], c[2], 0.92]
                        } else {
                            heat_flux_color(tf, qf)
                        }
                    };
                    let nodes = vec![
                        StreamNode {
                            pos: p0,
                            radius: base_flux_r * 0.85,
                            color: col(0.95),
                            arc_norm: 0.0,
                            mag: qf,
                        },
                        StreamNode {
                            pos: p0.lerp(p1, 0.5),
                            radius: base_flux_r * 1.0,
                            color: col(0.55),
                            arc_norm: 0.5,
                            mag: qf,
                        },
                        StreamNode {
                            pos: p1,
                            radius: base_flux_r * 0.75,
                            color: col(0.15),
                            arc_norm: 1.0,
                            mag: qf,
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
        (self.flux_tube_vbuf, self.flux_tube_ibuf) = upload_flow_buffers(
            device,
            "kthermo flux streamtube",
            &flux_verts,
            &flux_indices,
        );

        // 2. Delicate 3D Shaded CFD Fluid Streamtubes + Cached Curves for Particle Advection
        let mut cfd_verts: Vec<FlowVertex> = Vec::new();
        let mut cfd_indices: Vec<u32> = Vec::new();
        self.cached_cfd_curves.clear();
        self.cfd_speed_range = None;
        self.cfd3d_active = false;
        let base_cfd_r = (ext * 0.0025 * thickness).max(0.00010);
        if let Some(ref cfd) = sol.cfd_result {
            let max_u = cfd.max_velocity_m_s.max(0.1) as f32;
            // Color by speed over the actual [min, max] range so channel acceleration stands out
            let (c_lo, c_hi) = speed_color_range(
                cfd.streamlines
                    .iter()
                    .flat_map(|s| s.points.iter().map(|p| p.speed_m_s)),
                max_u,
            );
            self.cfd_speed_range = Some((c_lo, c_hi));
            let t_in = cfd.t_inlet_k as f32;
            let dt_span = (cfd.t_outlet_k - cfd.t_inlet_k).abs().max(0.5) as f32;

            if !cfd.streamlines.is_empty() {
                let selected = select_evenly_spaced(cfd.streamlines.len(), keep_frac, 6);
                let max_nodes = (FLOW_NODE_BUDGET / selected.len().max(1)).clamp(40, 260);
                for (out_idx, sl_idx) in selected.into_iter().enumerate() {
                    let sl = &cfd.streamlines[sl_idx];
                    let raw: Vec<StreamNode> = sl
                        .points
                        .iter()
                        .map(|pt| {
                            let tf = ((pt.t_fluid_k - t_in) / dt_span).clamp(0.0, 1.0);
                            let uf = (pt.speed_m_s / max_u).clamp(0.0, 1.0);
                            let color = if by_mag {
                                let c = flow_speed_color((pt.speed_m_s - c_lo) / (c_hi - c_lo));
                                [c[0], c[1], c[2], 0.90]
                            } else {
                                cfd_fluid_color(tf, uf)
                            };
                            StreamNode {
                                pos: Vec3::from_array(pt.pos),
                                radius: base_cfd_r * (0.70 + 0.48 * uf),
                                color,
                                arc_norm: pt.arc_norm,
                                mag: uf,
                            }
                        })
                        .collect();
                    let phase_off = (out_idx as f32 * 0.618_034).fract();
                    if let Some(curve) = extrude_flow_curve(
                        raw,
                        phase_off * 0.48,
                        phase_off,
                        ext,
                        [0.35, 0.85],
                        max_nodes,
                        &mut cfd_verts,
                        &mut cfd_indices,
                    ) {
                        self.cached_cfd_curves.push(curve);
                    }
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
                        let col = if by_mag {
                            let c = flow_speed_color((speed - c_lo) / (c_hi - c_lo));
                            [c[0], c[1], c[2], 0.90]
                        } else {
                            cfd_fluid_color(tf, uf)
                        };
                        let nodes = vec![
                            StreamNode {
                                pos: p0,
                                radius: base_cfd_r * 0.8,
                                color: [col[0], col[1], col[2], 0.72],
                                arc_norm: 0.0,
                                mag: uf,
                            },
                            StreamNode {
                                pos: p1,
                                radius: base_cfd_r * 0.95,
                                color: col,
                                arc_norm: 1.0,
                                mag: uf,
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
        (self.cfd_tube_vbuf, self.cfd_tube_ibuf) =
            upload_flow_buffers(device, "kthermo cfd streamtube", &cfd_verts, &cfd_indices);
    }

    /// Rebuilds (or clears with `show = false`) the temperature cross-section cap drawn on the clip
    /// plane: a native-resolution lattice of trilinearly sampled solid temperatures colored through
    /// the LUT, so isotherm contours continue across the cut face. Call after the mesh colors so
    /// `scalar_range` matches the legend.
    pub fn rebuild_slice_cap(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        axis: SliceAxis,
        frac: f32,
        show: bool,
    ) {
        self.cap_vbuf = None;
        self.cap_ibuf = None;
        self.cap_icount = 0;
        let a = match axis {
            SliceAxis::X => 0usize,
            SliceAxis::Y => 1,
            SliceAxis::Z => 2,
            SliceAxis::None => return,
        };
        if !show || frac >= 0.999 || sol.grid_temps_k.is_empty() {
            return;
        }
        let (mn, mx) = (sol.grid_min, sol.grid_max);
        let (b, c) = match a {
            0 => (1usize, 2usize),
            1 => (0, 2),
            _ => (0, 1),
        };
        let ext = (mx[a] - mn[a]).abs().max(1e-6);
        // Same plane as the shader clip test, nudged inside so it is never discarded
        let w = mn[a] + frac.clamp(0.02, 1.0) * (mx[a] - mn[a]) - ext * 2e-4;
        let nb = ((mx[b] - mn[b]) / sol.cell_size[b].max(1e-9)).round() as usize;
        let nc = ((mx[c] - mn[c]) / sol.cell_size[c].max(1e-9)).round() as usize;
        // Super-sample 2x (capped) so contours on the cut face look smooth
        let nb = (nb * 2).clamp(2, 320);
        let nc = (nc * 2).clamp(2, 320);
        let (lo, hi) = self.scalar_range;
        let span = (hi - lo).max(1e-4);
        let mut normal = [0.0_f32; 3];
        normal[a] = 1.0;

        let mut verts: Vec<ThermalVertex> = Vec::with_capacity((nb + 1) * (nc + 1));
        let mut valid: Vec<bool> = Vec::with_capacity((nb + 1) * (nc + 1));
        for jc in 0..=nc {
            for ib in 0..=nb {
                let mut p = [0.0_f32; 3];
                p[a] = w;
                p[b] = mn[b] + (ib as f32 / nb as f32) * (mx[b] - mn[b]);
                p[c] = mn[c] + (jc as f32 / nc as f32) * (mx[c] - mn[c]);
                // Only inside solid cells (nearest cell must be solid) so air gaps between fins
                // stay open; temperature itself is trilinearly interpolated for smooth contours.
                let solid = {
                    let mut g = 0usize;
                    let mut stride = 1usize;
                    let mut inside = true;
                    for k in 0..3 {
                        let n = sol.dims[k];
                        let f = ((p[k] - mn[k]) / sol.cell_size[k].max(1e-12)).floor();
                        if !(f >= 0.0 && (f as usize) < n) {
                            inside = false;
                            break;
                        }
                        g += f as usize * stride;
                        stride *= n;
                    }
                    inside && sol.grid_temps_k.get(g).is_some_and(|t| t.is_finite())
                };
                let t = solid
                    .then(|| kthermo_core::solver3d::sample_solution_at_point(sol, p))
                    .flatten()
                    .map(|k| k as f32 - 273.15)
                    .filter(|t| t.is_finite());
                valid.push(t.is_some());
                let norm = ((t.unwrap_or(lo) - lo) / span).clamp(0.0, 1.0);
                verts.push(ThermalVertex {
                    pos: p,
                    normal,
                    color: self.current_colormap.sample(norm),
                    scalar_norm: norm,
                });
            }
        }
        let row = nb + 1;
        let mut indices: Vec<u32> = Vec::with_capacity(nb * nc * 6);
        for jc in 0..nc {
            for ib in 0..nb {
                let i00 = jc * row + ib;
                let i10 = i00 + 1;
                let i01 = i00 + row;
                let i11 = i01 + 1;
                if valid[i00] && valid[i10] && valid[i01] && valid[i11] {
                    indices.extend_from_slice(&[
                        i00 as u32, i10 as u32, i11 as u32, i00 as u32, i11 as u32, i01 as u32,
                    ]);
                }
            }
        }
        if indices.is_empty() {
            return;
        }
        self.cap_icount = indices.len() as u32;
        self.cap_vbuf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo slice cap vbuf"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
        self.cap_ibuf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo slice cap ibuf"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
    }

    /// Rebuilds the movable vector-glyph slice plane: a regular lattice of 3D arrows sampled from
    /// the heat-flux field (`-k grad T`, solids only) or the 3D Navier-Stokes velocity field, sized
    /// by `sqrt(|v| / max)` and colored by magnitude, plus a thin plane outline.
    pub fn rebuild_glyph_slice(
        &mut self,
        device: &wgpu::Device,
        sol: &ThermalSolution3D,
        cfd3d: Option<&kthermo_core::cfd3d::Cfd3DSolution>,
        settings: GlyphSliceSettings,
    ) {
        self.glyph_vbuf = None;
        self.glyph_ibuf = None;
        self.glyph_icount = 0;
        self.glyph_line_buf = None;
        self.glyph_line_count = 0;
        self.glyph_legend = None;
        if !settings.enabled {
            return;
        }
        // Grid geometry + vector data of the selected field (velocity cells are valid where the
        // fluid moves; heat-flux cells where the solid temperature is defined)
        type GridGeom = ([usize; 3], [f32; 3], [f32; 3]);
        let (geom, field, use_velocity): (GridGeom, &[[f32; 3]], bool) =
            match (settings.field, cfd3d) {
                (GlyphField::Velocity, Some(c)) if !c.velocity_m_s.is_empty() => (
                    (c.dims, c.grid_min, c.cell_size),
                    c.velocity_m_s.as_slice(),
                    true,
                ),
                (GlyphField::HeatFlux, _) if !sol.grid_flux_w_m2.is_empty() => (
                    (sol.dims, sol.grid_min, sol.cell_size),
                    sol.grid_flux_w_m2.as_slice(),
                    false,
                ),
                _ => return,
            };
        let (dims, gmin, cell) = geom;
        let is_valid = |g: usize| -> bool {
            if use_velocity {
                field
                    .get(g)
                    .is_some_and(|v| v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0)
            } else {
                sol.grid_temps_k.get(g).is_some_and(|t| t.is_finite())
            }
        };
        let [nx, ny, nz] = dims;
        if nx < 2 || ny < 2 || nz < 2 || field.len() < nx * ny * nz {
            return;
        }
        let gmax = [
            gmin[0] + nx as f32 * cell[0],
            gmin[1] + ny as f32 * cell[1],
            gmin[2] + nz as f32 * cell[2],
        ];
        let a = match settings.axis {
            SliceAxis::X => 0usize,
            SliceAxis::Y => 1,
            SliceAxis::Z | SliceAxis::None => 2,
        };
        let (b, c) = match a {
            0 => (1usize, 2usize),
            1 => (0, 2),
            _ => (0, 1),
        };
        // Trilinear vector sampling over valid cells only
        let sample = |p: [f32; 3]| -> Option<[f32; 3]> {
            let f = [
                (p[0] - gmin[0]) / cell[0] - 0.5,
                (p[1] - gmin[1]) / cell[1] - 0.5,
                (p[2] - gmin[2]) / cell[2] - 0.5,
            ];
            let n = [nx, ny, nz];
            let mut i0 = [0usize; 3];
            let mut t = [0.0_f32; 3];
            for k in 0..3 {
                let fk = f[k].clamp(0.0, (n[k] - 1) as f32);
                i0[k] = (fk.floor() as usize).min(n[k] - 2);
                t[k] = fk - i0[k] as f32;
            }
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let g = (i0[0] + dx) + (i0[1] + dy) * nx + (i0[2] + dz) * nx * ny;
                        if !is_valid(g) {
                            continue;
                        }
                        let w = (if dx == 1 { t[0] } else { 1.0 - t[0] })
                            * (if dy == 1 { t[1] } else { 1.0 - t[1] })
                            * (if dz == 1 { t[2] } else { 1.0 - t[2] });
                        let v = field[g];
                        acc[0] += v[0] * w;
                        acc[1] += v[1] * w;
                        acc[2] += v[2] * w;
                        wsum += w;
                    }
                }
            }
            (wsum > 0.30).then(|| [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum])
        };

        let len_b = (gmax[b] - gmin[b]).max(1e-6);
        let len_c = (gmax[c] - gmin[c]).max(1e-6);
        let res = settings.resolution.clamp(8, 56) as usize;
        let (nb, nc) = if len_b >= len_c {
            (
                res,
                ((res as f32 * len_c / len_b).round() as usize).clamp(2, res),
            )
        } else {
            (
                ((res as f32 * len_b / len_c).round() as usize).clamp(2, res),
                res,
            )
        };
        let spacing = (len_b / nb as f32).min(len_c / nc as f32);
        let w = gmin[a] + settings.frac.clamp(0.0, 1.0) * (gmax[a] - gmin[a]);

        let mut samples: Vec<(Vec3, Vec3)> = Vec::with_capacity(nb * nc);
        let mut max_m = 0.0_f32;
        for jc in 0..nc {
            for ib in 0..nb {
                let mut p = [0.0_f32; 3];
                p[a] = w;
                p[b] = gmin[b] + (ib as f32 + 0.5) / nb as f32 * len_b;
                p[c] = gmin[c] + (jc as f32 + 0.5) / nc as f32 * len_c;
                if let Some(v) = sample(p) {
                    let vv = Vec3::from_array(v);
                    let m = vv.length();
                    if m.is_finite() && m > 0.0 {
                        max_m = max_m.max(m);
                        samples.push((Vec3::from_array(p), vv));
                    }
                }
            }
        }

        // Plane outline (always drawn so the user sees where the plane is)
        let corner = |fb: f32, fc: f32| {
            let mut p = [0.0_f32; 3];
            p[a] = w;
            p[b] = gmin[b] + fb * len_b;
            p[c] = gmin[c] + fc * len_c;
            LineVertex {
                pos: p,
                color: [0.78, 0.86, 1.0, 0.42],
            }
        };
        let cs = [
            corner(0.0, 0.0),
            corner(1.0, 0.0),
            corner(1.0, 1.0),
            corner(0.0, 1.0),
        ];
        let outline = [cs[0], cs[1], cs[1], cs[2], cs[2], cs[3], cs[3], cs[0]];
        self.glyph_line_count = outline.len() as u32;
        self.glyph_line_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo glyph plane outline"),
                contents: bytemuck::cast_slice(&outline),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );

        if samples.is_empty() || max_m <= 0.0 {
            return;
        }
        self.glyph_legend = Some((settings.field, max_m));
        let scale = settings.scale.clamp(0.4, 2.5);
        let mut verts: Vec<FlowVertex> = Vec::with_capacity(samples.len() * 40);
        let mut indices: Vec<u32> = Vec::with_capacity(samples.len() * 140);
        for (p, v) in samples {
            let m = v.length();
            let f = (m / max_m).clamp(0.0, 1.0);
            if f < 0.01 {
                continue;
            }
            let Some(dir) = v.try_normalize() else {
                continue;
            };
            let fs = f.sqrt();
            let len = spacing * 0.92 * scale * (0.25 + 0.75 * fs);
            let r = spacing * 0.055 * scale.sqrt() * (0.65 + 0.35 * fs);
            let rgb = match settings.field {
                GlyphField::HeatFlux => flux_mag_color(fs),
                GlyphField::Velocity => flow_speed_color(f),
            };
            let col = [rgb[0], rgb[1], rgb[2], 0.96];
            let p0 = p - dir * (len * 0.5);
            let p1 = p + dir * (len * 0.5);
            let nodes = [
                StreamNode {
                    pos: p0,
                    radius: r,
                    color: col,
                    arc_norm: 0.0,
                    mag: f,
                },
                StreamNode {
                    pos: p0.lerp(p1, 0.5),
                    radius: r,
                    color: col,
                    arc_norm: 0.5,
                    mag: f,
                },
                StreamNode {
                    pos: p1,
                    radius: r,
                    color: col,
                    arc_norm: 1.0,
                    mag: f,
                },
            ];
            append_streamtube(&nodes, 2.0, &[0.80], &mut verts, &mut indices);
        }
        self.glyph_icount = indices.len() as u32;
        (self.glyph_vbuf, self.glyph_ibuf) =
            upload_flow_buffers(device, "kthermo glyph slice", &verts, &indices);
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
                // Negative = use vertex color (no LUT); `-s - 1` keeps isotherm param `s`
                scalar_norm: -1.5,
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
    ) {
        self.recolor_ok = false;
        let mesh = &sol.combined_mesh;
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
                    // Diverging ΔT palette ≠ LUT colormap: encode as vertex-color scalar
                    scalar_norm: -norm - 1.0,
                }
            })
            .collect();
        let flat: Vec<u32> = mesh.indices.iter().flatten().copied().collect();
        self.index_count = flat.len() as u32;
        if !verts.is_empty() && !flat.is_empty() {
            self.vertex_buf = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo ab diff vbuf"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            );
            self.index_buf = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo ab diff ibuf"),
                    contents: bytemuck::cast_slice(&flat),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            );
        }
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
        let base_r = (ext * 0.0025 * thickness).max(0.00010);
        let max_u = cfd3d.max_speed_m_s.max(0.05) as f32;
        let (c_lo, c_hi) = speed_color_range(
            cfd3d
                .streamlines
                .iter()
                .flat_map(|s| s.points.iter().map(|p| p.speed_m_s)),
            max_u,
        );
        self.cfd_speed_range = Some((c_lo, c_hi));
        self.cfd3d_active = true;
        let mut t_lo = f32::INFINITY;
        let mut t_hi = f32::NEG_INFINITY;
        for sl in &cfd3d.streamlines {
            for pt in &sl.points {
                t_lo = t_lo.min(pt.t_fluid_k);
                t_hi = t_hi.max(pt.t_fluid_k);
            }
        }
        let dt_span = (t_hi - t_lo).abs().max(1.0);
        let selected = select_evenly_spaced(cfd3d.streamlines.len(), style.keep_frac(), 6);
        let max_nodes = (FLOW_NODE_BUDGET / selected.len().max(1)).clamp(40, 260);

        for (out_idx, sl_idx) in selected.into_iter().enumerate() {
            let sl = &cfd3d.streamlines[sl_idx];
            let raw: Vec<StreamNode> = sl
                .points
                .iter()
                .map(|pt| {
                    let tf = ((pt.t_fluid_k - t_lo) / dt_span).clamp(0.0, 1.0);
                    let uf = (pt.speed_m_s / max_u).clamp(0.0, 1.0);
                    let color = if style.color_by_magnitude {
                        let c = flow_speed_color((pt.speed_m_s - c_lo) / (c_hi - c_lo));
                        [c[0], c[1], c[2], 0.90]
                    } else {
                        cfd_fluid_color(tf, uf)
                    };
                    StreamNode {
                        pos: Vec3::from_array(pt.pos),
                        radius: base_r * (0.72 + 0.48 * uf),
                        color,
                        arc_norm: pt.arc_norm,
                        mag: uf,
                    }
                })
                .collect();
            let phase_off = (out_idx as f32 * 0.618_034).fract();
            if let Some(curve) = extrude_flow_curve(
                raw,
                phase_off * 0.48,
                phase_off,
                ext,
                [0.30, 0.70],
                max_nodes,
                &mut cfd_verts,
                &mut cfd_indices,
            ) {
                self.cached_cfd_curves.push(curve);
            }
        }

        self.cfd_tube_icount = cfd_indices.len() as u32;
        (self.cfd_tube_vbuf, self.cfd_tube_ibuf) =
            upload_flow_buffers(device, "kthermo 3d ns cfd", &cfd_verts, &cfd_indices);
    }

    /// Uploads a 3D SIMP Topology Optimization organic mesh for live 3D inspection in the viewport.
    pub fn upload_topology_preview(
        &mut self,
        device: &wgpu::Device,
        topo: &kthermo_core::topology_opt::TopologyOptResult,
        colormap: ColormapKind,
    ) {
        let m = &topo.extracted_mesh;
        if m.positions.is_empty() || m.indices.is_empty() {
            return;
        }
        self.recolor_ok = false;
        self.current_colormap = colormap;
        let (mn, mx) = m.bounds();
        self.scene_bounds = (mn, mx);
        let z_span = (mx[2] - mn[2]).max(1e-4);
        let t_lo = topo.temps_c.iter().copied().fold(f32::INFINITY, f32::min);
        let t_hi = topo
            .temps_c
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(t_lo + 1.0);
        self.scalar_range = (t_lo, t_hi);

        let verts: Vec<ThermalVertex> = m
            .positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| {
                // Bottom heat source = hot (1.0) -> Top cold sink perimeter = cool (0.0)
                let norm = (1.0 - (pos[2] - mn[2]) / z_span).clamp(0.0, 1.0);
                ThermalVertex {
                    pos,
                    normal: m.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]),
                    color: colormap.sample(norm),
                    scalar_norm: norm,
                }
            })
            .collect();
        let flat: Vec<u32> = m.indices.iter().flatten().copied().collect();
        self.index_count = flat.len() as u32;
        self.vertex_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo topo vbuf"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
        self.index_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kthermo topo ibuf"),
                contents: bytemuck::cast_slice(&flat),
                usage: wgpu::BufferUsages::INDEX,
            }),
        );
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
                self.isotherm_bands.clamp(4.0, 64.0),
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
        self.ensure_lut(queue);

        // Build & upload real-time advected 3D luminous particles + curved comet trails
        let fwd = (camera.target - eye).normalize_or_zero();
        let cam_right = fwd.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
        let cam_up = cam_right.cross(fwd).try_normalize().unwrap_or(Vec3::Z);
        let mut flux_pcount = 0u32;
        let mut cfd_pcount = 0u32;

        if flow_style.show_particles {
            let mut scratch = self.particle_scratch.borrow_mut();
            if show_flux_arrows && !self.cached_flux_curves.is_empty() {
                emit_advected_particles(
                    &mut scratch,
                    &self.cached_flux_curves,
                    eye,
                    cam_right,
                    cam_up,
                    self.flow_ext,
                    flow_anim_time,
                    flow_style,
                    true,
                );
                if !scratch.is_empty() {
                    flux_pcount = scratch.len() as u32;
                    queue.write_buffer(&self.flux_particle_vbuf, 0, bytemuck::cast_slice(&scratch));
                }
            }
            if show_cfd_arrows && !self.cached_cfd_curves.is_empty() {
                emit_advected_particles(
                    &mut scratch,
                    &self.cached_cfd_curves,
                    eye,
                    cam_right,
                    cam_up,
                    self.flow_ext,
                    flow_anim_time,
                    flow_style,
                    false,
                );
                if !scratch.is_empty() {
                    cfd_pcount = scratch.len() as u32;
                    queue.write_buffer(&self.cfd_particle_vbuf, 0, bytemuck::cast_slice(&scratch));
                }
            }
        }

        let (color_view, resolve_target) = match target.msaa_view.as_ref() {
            Some(msaa) => (msaa, Some(&target.render_view)),
            None => (&target.render_view, None),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("kthermo 3d pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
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
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, &self.bind_group, &[]);

        pass.set_pipeline(&self.bg_pipeline);
        pass.draw(0..3, 0..1);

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

        // Temperature cross-section cap on the clip plane (LUT colors + isotherm contours)
        if clip_enabled > 0.5 {
            if let (Some(cvb), Some(cib)) = (&self.cap_vbuf, &self.cap_ibuf) {
                if self.cap_icount > 0 {
                    pass.set_pipeline(if xray_mode {
                        &self.xray_mesh_pipeline
                    } else {
                        &self.mesh_pipeline
                    });
                    pass.set_vertex_buffer(0, cvb.slice(..));
                    pass.set_index_buffer(cib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..self.cap_icount, 0, 0..1);
                }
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

        // Vector-glyph slice plane (static arrows, never clipped) + plane outline
        if let (Some(gvb), Some(gib)) = (&self.glyph_vbuf, &self.glyph_ibuf) {
            if self.glyph_icount > 0 {
                pass.set_pipeline(&self.flow_pipeline);
                pass.set_vertex_buffer(0, gvb.slice(..));
                pass.set_index_buffer(gib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.glyph_icount, 0, 0..1);
            }
        }
        if let Some(lb) = &self.glyph_line_buf {
            if self.glyph_line_count > 0 {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, lb.slice(..));
                pass.draw(0..self.glyph_line_count, 0..1);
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

/// `(min, max)` speed range for the speed colormap (falls back to `0..max_u`).
fn speed_color_range(speeds: impl Iterator<Item = f32>, max_u: f32) -> (f32, f32) {
    let (lo, hi) = speeds
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
    if lo.is_finite() && hi.is_finite() && hi > lo + 1e-3 {
        (lo, hi)
    } else {
        (0.0, max_u.max(1e-3))
    }
}

/// Uploads streamtube vertex / index buffers (or clears them when empty).
fn upload_flow_buffers(
    device: &wgpu::Device,
    label: &str,
    verts: &[FlowVertex],
    indices: &[u32],
) -> (Option<wgpu::Buffer>, Option<wgpu::Buffer>) {
    if indices.is_empty() || verts.is_empty() {
        return (None, None);
    }
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    (Some(vb), Some(ib))
}

/// Smooths (Chaikin), LOD-resamples and extrudes one streamline into tube geometry and returns the
/// cached curve (with time-of-flight parameterization) used for particle advection.
#[allow(clippy::too_many_arguments)]
fn extrude_flow_curve(
    raw: Vec<StreamNode>,
    phase_pack: f32,
    phase_off: f32,
    ext: f32,
    station_thresholds: [f32; 2],
    max_nodes: usize,
    verts: &mut Vec<FlowVertex>,
    indices: &mut Vec<u32>,
) -> Option<CachedFlowCurve> {
    if raw.len() < 2 {
        return None;
    }
    let mag_mean = raw.iter().map(|n| n.mag).sum::<f32>() / raw.len() as f32;
    let smooth = resample_nodes(chaikin_smooth_nodes(&raw, 3), max_nodes);
    let total_len = polyline_length(&smooth);
    let stations: &[f32] = if total_len < ext * station_thresholds[0] {
        &[0.54]
    } else if total_len < ext * station_thresholds[1] {
        &[0.33, 0.72]
    } else {
        &[0.18, 0.50, 0.83]
    };
    append_streamtube(&smooth, phase_pack, stations, verts, indices);
    let time_norm = time_of_flight(&smooth);
    Some(CachedFlowCurve {
        nodes: smooth,
        time_norm,
        total_len,
        speed_scale: 0.70 + 0.78 * mag_mean,
        phase_offset: phase_off,
    })
}

fn lerp_stream_node(a: &StreamNode, b: &StreamNode, w: f32) -> StreamNode {
    StreamNode {
        pos: a.pos.lerp(b.pos, w),
        radius: a.radius + (b.radius - a.radius) * w,
        color: [
            a.color[0] + (b.color[0] - a.color[0]) * w,
            a.color[1] + (b.color[1] - a.color[1]) * w,
            a.color[2] + (b.color[2] - a.color[2]) * w,
            a.color[3] + (b.color[3] - a.color[3]) * w,
        ],
        arc_norm: a.arc_norm + (b.arc_norm - a.arc_norm) * w,
        mag: a.mag + (b.mag - a.mag) * w,
    }
}

/// Level-of-detail: resamples a polyline to at most `max_nodes` nodes at uniform arc-length spacing.
fn resample_nodes(nodes: Vec<StreamNode>, max_nodes: usize) -> Vec<StreamNode> {
    let n = nodes.len();
    if n <= max_nodes || max_nodes < 2 {
        return nodes;
    }
    let mut cum = Vec::with_capacity(n);
    cum.push(0.0_f32);
    for w in nodes.windows(2) {
        let last = *cum.last().unwrap_or(&0.0);
        cum.push(last + (w[1].pos - w[0].pos).length());
    }
    let total = *cum.last().unwrap_or(&0.0);
    if !total.is_finite() || total <= 1e-9 {
        return nodes;
    }
    let mut out = Vec::with_capacity(max_nodes);
    let mut seg = 0usize;
    for k in 0..max_nodes {
        let target = total * k as f32 / (max_nodes - 1) as f32;
        while seg + 2 < n && cum[seg + 1] < target {
            seg += 1;
        }
        let span = (cum[seg + 1] - cum[seg]).max(1e-12);
        let w = ((target - cum[seg]) / span).clamp(0.0, 1.0);
        out.push(lerp_stream_node(&nodes[seg], &nodes[seg + 1], w));
    }
    out
}

/// Normalized cumulative time-of-flight `int ds / |u|` per node (`|u|` = relative magnitude,
/// floored so particles never stall completely in stagnant pockets).
fn time_of_flight(nodes: &[StreamNode]) -> Vec<f32> {
    let mut t = Vec::with_capacity(nodes.len());
    t.push(0.0_f32);
    for w in nodes.windows(2) {
        let len = (w[1].pos - w[0].pos).length();
        let v = (0.5 * (w[0].mag + w[1].mag)).max(0.12);
        let last = *t.last().unwrap_or(&0.0);
        t.push(last + len / v);
    }
    let total = *t.last().unwrap_or(&0.0);
    if total.is_finite() && total > 1e-12 {
        for v in &mut t {
            *v /= total;
        }
    } else {
        // Degenerate curve: fall back to arc-length parameterization
        for (v, n) in t.iter_mut().zip(nodes) {
            *v = n.arc_norm;
        }
    }
    t
}

/// Maps a normalized time-of-flight `tau` to the normalized arc length along `curve`.
fn curve_arc_at_time(curve: &CachedFlowCurve, tau: f32) -> f32 {
    let t = &curve.time_norm;
    let n = t.len().min(curve.nodes.len());
    if n < 2 {
        return tau.clamp(0.0, 1.0);
    }
    let tau = tau.clamp(0.0, 1.0);
    let hi_idx = t[..n].partition_point(|&v| v <= tau).clamp(1, n - 1);
    let lo_idx = hi_idx - 1;
    let span = (t[hi_idx] - t[lo_idx]).max(1e-9);
    let w = ((tau - t[lo_idx]) / span).clamp(0.0, 1.0);
    let a = curve.nodes[lo_idx].arc_norm;
    let b = curve.nodes[hi_idx].arc_norm;
    a + (b - a) * w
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

/// Generates camera-facing optical pearl orbs + curved 8-segment fading comet wake ribbons
/// advecting along cached 3D streamlines. Particles follow the time-of-flight parameterization, so
/// they speed up through narrow fin channels and slow down in stagnant regions; their wakes
/// stretch with local speed. Writes into `out` (cleared first, capacity reused across frames).
#[allow(clippy::too_many_arguments)]
fn emit_advected_particles(
    out: &mut Vec<ParticleVertex>,
    curves: &[CachedFlowCurve],
    eye: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    ext: f32,
    anim_time: f32,
    style: FlowVizSettings,
    is_flux: bool,
) {
    out.clear();
    let thickness = style.thickness.clamp(0.45, 2.20);
    let orb_r = (ext * 0.0074 * (0.55 + 0.45 * thickness)).max(0.00030);
    let tail_half_w = orb_r * 0.46;
    let base_advect_rate = if is_flux { 0.24 } else { 0.34 };
    let density_boost = (0.70 + 0.30 * style.density.clamp(0.35, FLOW_DENSITY_MAX)).clamp(0.8, 1.6);
    const TAIL_SEGS: usize = 8;

    let push_quad = |out: &mut Vec<ParticleVertex>, v: [ParticleVertex; 4]| {
        out.extend_from_slice(&[v[0], v[1], v[2], v[0], v[2], v[3]]);
    };

    for curve in curves {
        if curve.nodes.len() < 2 {
            continue;
        }
        let base_n: f32 = if curve.total_len < ext * 0.28 {
            2.0
        } else if curve.total_len < ext * 0.72 {
            3.0
        } else {
            4.0
        };
        let n_particles = ((base_n * density_boost).round() as usize).clamp(2, 7);
        // Wake length in time-of-flight units: long, fading comet tails
        let tail_tau = (if is_flux { 0.12 } else { 0.10 } * (0.80 + 0.30 * curve.speed_scale))
            .clamp(0.06, 0.20);

        for p_idx in 0..n_particles {
            if out.len() + 6 + TAIL_SEGS * 6 > MAX_PARTICLE_VERTS {
                return;
            }
            let spacing = p_idx as f32 / n_particles as f32;
            let tau_head =
                (curve.phase_offset + spacing + anim_time * base_advect_rate * curve.speed_scale)
                    .rem_euclid(1.0);
            // Smooth materialize/dissolve fade at streamline entry & exit
            let edge_fade =
                (tau_head / 0.07).clamp(0.0, 1.0) * ((1.0 - tau_head) / 0.09).clamp(0.0, 1.0);
            if edge_fade < 0.04 {
                continue;
            }
            let u_head = curve_arc_at_time(curve, tau_head);

            // 1. Silky curved comet wake ribbon hugging the 3D curve behind the head
            let tau_tail = (tau_head - tail_tau).max(0.0);
            if tau_head > tau_tail + 0.004 {
                let mut prev: Option<(Vec3, Vec3, [f32; 4], f32)> = None;
                for s_i in 0..=TAIL_SEGS {
                    let frac = s_i as f32 / TAIL_SEGS as f32;
                    let u_s = curve_arc_at_time(curve, tau_tail + (tau_head - tau_tail) * frac);
                    let (pos, tan, mut col) = sample_curve_at(&curve.nodes, u_s);
                    col[3] *= edge_fade;
                    let view_dir = (eye - pos).normalize_or_zero();
                    let side = view_dir.cross(tan).try_normalize().unwrap_or(cam_right);
                    let hw = tail_half_w * (0.15 + 0.85 * frac);
                    let pl = pos - side * hw;
                    let pr = pos + side * hw;
                    if let Some((prev_l, prev_r, prev_col, prev_t)) = prev {
                        let v = |p: Vec3, c: [f32; 4], u: [f32; 2]| ParticleVertex {
                            pos: p.to_array(),
                            color: c,
                            uv: u,
                            kind: 1.0,
                        };
                        push_quad(
                            out,
                            [
                                v(prev_l, prev_col, [prev_t, -1.0]),
                                v(prev_r, prev_col, [prev_t, 1.0]),
                                v(pr, col, [frac, 1.0]),
                                v(pl, col, [frac, -1.0]),
                            ],
                        );
                    }
                    prev = Some((pl, pr, col, frac));
                }
            }

            // 2. Radiant camera-facing optical bokeh pearl orb at the head
            let (head_pos, _, mut head_col) = sample_curve_at(&curve.nodes, u_head);
            head_col[3] = (head_col[3] * edge_fade).clamp(0.0, 1.0);
            let rx = cam_right * orb_r;
            let uy = cam_up * orb_r;
            let v = |p: Vec3, u: [f32; 2]| ParticleVertex {
                pos: p.to_array(),
                color: head_col,
                uv: u,
                kind: 0.0,
            };
            push_quad(
                out,
                [
                    v(head_pos - rx - uy, [-1.0, -1.0]),
                    v(head_pos + rx - uy, [1.0, -1.0]),
                    v(head_pos + rx + uy, [1.0, 1.0]),
                    v(head_pos - rx + uy, [-1.0, 1.0]),
                ],
            );
        }
    }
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
    /// Relative local magnitude `0..=1` (speed / heat flux) driving particle time-of-flight.
    mag: f32,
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
    let lerp_node = lerp_stream_node;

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

/// Legend color for a linear heat-flux scale (streamlines / glyphs map `sqrt(|q| / max)`).
pub fn flux_mag_legend_color(frac: f32) -> [f32; 3] {
    flux_mag_color(frac.clamp(0.0, 1.0).sqrt())
}

#[cfg(test)]
mod flow_tests {
    use super::*;

    fn node(x: f32, mag: f32) -> StreamNode {
        StreamNode {
            pos: Vec3::new(x, 0.0, 0.0),
            radius: 1.0,
            color: [1.0; 4],
            arc_norm: x,
            mag,
        }
    }

    #[test]
    fn lod_resample_caps_nodes_and_keeps_endpoints() {
        let nodes: Vec<StreamNode> = (0..=500).map(|i| node(i as f32 / 500.0, 0.5)).collect();
        let out = resample_nodes(nodes, 64);
        assert_eq!(out.len(), 64);
        assert!(out[0].pos.x.abs() < 1e-6);
        assert!((out[63].pos.x - 1.0).abs() < 1e-5);
        assert!(out.windows(2).all(|w| w[1].pos.x > w[0].pos.x));
        // Short curves are untouched
        assert_eq!(
            resample_nodes(vec![node(0.0, 1.0), node(1.0, 1.0)], 64).len(),
            2
        );
    }

    #[test]
    fn time_of_flight_slows_particles_in_slow_segments() {
        // First half slow (mag 0.2), second half fast (mag 1.0)
        let nodes: Vec<StreamNode> = (0..=10)
            .map(|i| node(i as f32 / 10.0, if i <= 5 { 0.2 } else { 1.0 }))
            .collect();
        let t = time_of_flight(&nodes);
        assert!((t[0]).abs() < 1e-6 && (t[10] - 1.0).abs() < 1e-6);
        assert!(t.windows(2).all(|w| w[1] >= w[0]));
        // The slow half consumes most of the travel time
        assert!(t[5] > 0.75, "slow half should take most time, got {}", t[5]);
        let curve = CachedFlowCurve {
            nodes: nodes.clone(),
            time_norm: t,
            total_len: 1.0,
            speed_scale: 1.0,
            phase_offset: 0.0,
        };
        // Half the time-of-flight is still inside the slow first half of the arc
        assert!(curve_arc_at_time(&curve, 0.5) < 0.5);
        assert!((curve_arc_at_time(&curve, 1.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn speed_color_range_falls_back_for_flat_fields() {
        assert_eq!(
            speed_color_range([1.0, 3.0, 2.0].into_iter(), 5.0),
            (1.0, 3.0)
        );
        assert_eq!(speed_color_range([2.0, 2.0].into_iter(), 5.0), (0.0, 5.0));
        assert_eq!(speed_color_range(std::iter::empty(), 4.0), (0.0, 4.0));
    }
}
