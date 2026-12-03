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

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GlobalsUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    /// `xyz` = clip plane normal, `w` = max signed coord (`dot(pos, xyz) > w` discards when `params.x > 0.5`)
    clip_plane: [f32; 4],
    /// `x` = clip_enabled, `y` = isotherms_enabled, `z` = num_isotherm_bands, `w` = ambient_boost
    params: [f32; 4],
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
            });
        }
    }
    best_hit
}

const SHADER_WGSL: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    clip_plane: vec4<f32>,
    params: vec4<f32>,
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
"#;

pub struct ThermalRenderer3D {
    mesh_pipeline: wgpu::RenderPipeline,
    xray_mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buf: Option<wgpu::Buffer>,
    index_buf: Option<wgpu::Buffer>,
    index_count: u32,
    wireframe_line_buf: Option<wgpu::Buffer>,
    wireframe_line_count: u32,
    grid_line_buf: Option<wgpu::Buffer>,
    grid_line_count: u32,
    flux_line_buf: Option<wgpu::Buffer>,
    flux_line_count: u32,
    cfd_line_buf: Option<wgpu::Buffer>,
    cfd_line_count: u32,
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

        let _ = &bind_layout;
        Self {
            mesh_pipeline,
            xray_mesh_pipeline,
            line_pipeline,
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
            flux_line_buf: None,
            flux_line_count: 0,
            cfd_line_buf: None,
            cfd_line_count: 0,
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
        let _ = &self.bind_layout;
        let mesh = override_mesh.unwrap_or(&sol.combined_mesh);
        self.scene_bounds = (sol.grid_min, sol.grid_max);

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
            let val = scalars.get(i).copied().unwrap_or(lo);
            let norm = ((val - lo) / span).clamp(0.0, 1.0);
            let col = colormap.sample(norm);
            verts.push(ThermalVertex {
                pos,
                normal: nrm,
                color: col,
                scalar_norm: norm,
            });
        }

        let flat_indices: Vec<u32> = mesh.indices.iter().flatten().copied().collect();
        self.index_count = flat_indices.len() as u32;
        if !verts.is_empty() && !flat_indices.is_empty() {
            self.vertex_buf = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo mesh vbuf"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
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

        // Heat-flux vector arrows
        let max_q = sol
            .flux_vectors
            .iter()
            .map(|(_, q)| Vec3::from_array(*q).length())
            .fold(1.0_f32, f32::max);
        let arrow_scale = ext * 0.16;
        let mut flux_lines = Vec::with_capacity(sol.flux_vectors.len() * 2);
        for &(orig, q) in &sol.flux_vectors {
            let qv = Vec3::from_array(q);
            let len = (qv.length() / max_q).sqrt() * arrow_scale;
            if let Some(dir) = qv.try_normalize() {
                let p0 = Vec3::from_array(orig);
                let p1 = p0 + dir * len;
                flux_lines.push(LineVertex {
                    pos: p0.to_array(),
                    color: [0.20, 0.92, 1.0, 0.85],
                });
                flux_lines.push(LineVertex {
                    pos: p1.to_array(),
                    color: [1.0, 0.95, 0.35, 0.98],
                });
            }
        }
        self.flux_line_count = flux_lines.len() as u32;
        self.flux_line_buf = if !flux_lines.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo flux arrows"),
                    contents: bytemuck::cast_slice(&flux_lines),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        };

        // 3D CFD channel velocity streamline arrows (cool cyan inlet -> warm amber/orange outlet)
        let mut cfd_lines = Vec::new();
        if let Some(ref cfd) = sol.cfd_result {
            let max_u = cfd.max_velocity_m_s.max(0.1) as f32;
            let t_in = cfd.t_inlet_k as f32;
            let dt_span = (cfd.t_outlet_k - cfd.t_inlet_k).abs().max(0.5) as f32;
            let cfd_scale = ext * 0.20;
            for arrow in &cfd.flow_arrows {
                let vel = Vec3::from_array(arrow.velocity_m_s);
                let speed = vel.length();
                if let Some(dir) = vel.try_normalize() {
                    let len = (0.35 + 0.65 * (speed / max_u).clamp(0.0, 1.0)) * cfd_scale;
                    let p0 = Vec3::from_array(arrow.origin) - dir * (0.4 * len);
                    let p1 = p0 + dir * len;
                    let tf = ((arrow.t_fluid_k - t_in) / dt_span).clamp(0.0, 1.0);
                    // Cool cyan [0.15, 0.85, 1.0] -> warm orange [1.0, 0.55, 0.12]
                    let c_tail = [0.12 + 0.82 * tf, 0.78 - 0.28 * tf, 0.98 - 0.82 * tf, 0.72];
                    let c_head = [0.22 + 0.78 * tf, 0.92 - 0.32 * tf, 1.00 - 0.86 * tf, 0.96];
                    cfd_lines.push(LineVertex {
                        pos: p0.to_array(),
                        color: c_tail,
                    });
                    cfd_lines.push(LineVertex {
                        pos: p1.to_array(),
                        color: c_head,
                    });
                    // Crisp V-arrowhead barbs
                    let side = dir.cross(Vec3::Z).try_normalize().unwrap_or(Vec3::X);
                    let back = p1 - dir * (len * 0.28);
                    for sgn in [-1.0_f32, 1.0_f32] {
                        let barb = back + side * (sgn * len * 0.16);
                        cfd_lines.push(LineVertex {
                            pos: p1.to_array(),
                            color: c_head,
                        });
                        cfd_lines.push(LineVertex {
                            pos: barb.to_array(),
                            color: c_head,
                        });
                    }
                }
            }
        }
        self.cfd_line_count = cfd_lines.len() as u32;
        self.cfd_line_buf = if !cfd_lines.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kthermo cfd velocity arrows"),
                    contents: bytemuck::cast_slice(&cfd_lines),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        };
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
        self.render_ex(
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
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&globals));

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

        if show_wireframe {
            if let Some(wbuf) = &self.wireframe_line_buf {
                if self.wireframe_line_count > 0 {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_vertex_buffer(0, wbuf.slice(..));
                    pass.draw(0..self.wireframe_line_count, 0..1);
                }
            }
        }

        if show_flux_arrows {
            if let Some(fbuf) = &self.flux_line_buf {
                if self.flux_line_count > 0 {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_vertex_buffer(0, fbuf.slice(..));
                    pass.draw(0..self.flux_line_count, 0..1);
                }
            }
        }

        if show_cfd_arrows {
            if let Some(cbuf) = &self.cfd_line_buf {
                if self.cfd_line_count > 0 {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_vertex_buffer(0, cbuf.slice(..));
                    pass.draw(0..self.cfd_line_count, 0..1);
                }
            }
        }
    }
}
