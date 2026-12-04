//! Shared cross-platform `wgpu` + `egui` + `winit` shell for KThermo (Windows, macOS, Linux, Android)
//! plus headless full-UI offscreen showcase renderer for automated visual verification & CI!

pub mod android_bridge;
pub mod gpu_solver;
pub mod i18n;
pub mod plots;
pub mod prefs;
pub mod renderer3d;
pub mod theme;
pub mod ui;
pub mod ui_commercial;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

use kthermo_core::cycles::CycleConfig;
use kthermo_core::mesh3d::ThermalScene3D;
use kthermo_kreate::encode_base64;
use kthermo_kreate::local_bridge::{
    kthermo_bridge_info_path, start_local_bridge, KThermoBridgeServer,
};

use crate::i18n::WorkspaceTab;
use crate::renderer3d::{FieldMode3D, OffscreenViewport, ThermalRenderer3D};
use crate::ui::{draw_app_ui, install_korean_fonts_and_theme, AppState};
use crate::ui_commercial::CommercialSubTab;

/// Registers platform HTTPS GET and URL opener hooks (used by Android JNI).
pub fn register_android_updater_hooks(
    http_get: impl Fn(&str) -> Result<String, String> + Send + Sync + 'static,
    open_url: impl Fn(&str) -> Result<(), String> + Send + Sync + 'static,
) {
    kthermo_core::updater::register_http_get_hook(http_get);
    kthermo_core::updater::register_open_url_hook(open_url);
}

struct GpuSurfaceState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: String,
    config: wgpu::SurfaceConfiguration,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    thermal_renderer: ThermalRenderer3D,
    offscreen_vp: OffscreenViewport,
}

/// Synchronizes standard 3D meshes plus Commercial CAE overlays (A/B ΔT Diff, 3D Isosurface,
/// 3D Navier-Stokes CFD streamlines, 3D SIMP Topology mesh, and WGSL GPU Compute benchmark).
fn sync_gpu_scene_and_commercial(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    adapter_info: &str,
    thermal_renderer: &mut ThermalRenderer3D,
    state: &mut AppState,
) {
    if state.cae.gpu_bench_requested {
        state.cae.gpu_bench_requested = false;
        let [nx, ny, nz] = state.cae.gpu_bench_dims;
        let iters = state.cae.gpu_bench_iters;
        match crate::gpu_solver::run_gpu_thermal_compute(
            device,
            queue,
            nx,
            ny,
            nz,
            iters,
            adapter_info.to_string(),
        ) {
            Ok(bench) => {
                state.status_toast = format!(
                    "WGSL GPU Compute 완료: {}×{}×{} ({:.1} ms, {:.1} MCells/s)",
                    nx, ny, nz, bench.elapsed_ms, bench.throughput_mcells_per_s
                );
                state.cae.gpu_bench_result = Some(bench);
            }
            Err(e) => {
                state.status_toast = format!("GPU Compute 오류: {e}");
            }
        }
    }

    if state.cae.topo_dirty_gpu {
        state.cae.topo_dirty_gpu = false;
        if state.cae.topo_preview_active {
            if let Some(ref topo) = state.cae.topo_result {
                thermal_renderer.upload_topology_preview(device, topo, state.colormap);
                state.mesh_dirty_gpu = false;
            }
        } else {
            state.mesh_dirty_gpu = true;
        }
    }

    thermal_renderer.transient_alpha = state.transient_alpha;
    thermal_renderer.isotherm_bands = state.isotherm_bands as f32;

    // Fast path: colormap / field-mode / transient-frame / legend-range changes only rewrite the
    // vertex colors of the already-uploaded mesh (no index, wireframe or streamtube rebuild).
    if state.color_dirty_gpu && !state.mesh_dirty_gpu {
        let recolored = !state.cae.topo_preview_active
            && state.field_mode != FieldMode3D::DeltaT
            && state.solution_3d.as_ref().is_some_and(|sol| {
                let manual_range = state
                    .lock_color_range
                    .then_some((state.manual_color_min, state.manual_color_max));
                thermal_renderer.recolor_solution(
                    queue,
                    sol,
                    state.cached_display_mesh.as_ref(),
                    state.colormap,
                    state.field_mode,
                    state.transient_frame_idx,
                    manual_range,
                )
            });
        if !recolored {
            state.mesh_dirty_gpu = true;
        }
    }
    state.color_dirty_gpu = false;

    // ΔT mode requires a saved baseline; fall back to temperature instead of showing a stale mesh.
    if state.field_mode == FieldMode3D::DeltaT && state.cae.baseline_solution.is_none() {
        state.field_mode = FieldMode3D::Temperature;
        state.mesh_dirty_gpu = true;
    }

    if state.mesh_dirty_gpu {
        if state.cae.topo_preview_active {
            if let Some(ref topo) = state.cae.topo_result {
                thermal_renderer.upload_topology_preview(device, topo, state.colormap);
            }
        } else if state.field_mode == FieldMode3D::DeltaT {
            if let (Some(ref sol), Some(ref base)) =
                (&state.solution_3d, &state.cae.baseline_solution)
            {
                let diff =
                    kthermo_core::post3d::compute_ab_diff(base, sol, &state.cae.baseline_label);
                thermal_renderer.upload_ab_diff_overlay(device, sol, &diff);
                state.cae.ab_diff = Some(diff);
            }
        } else if let Some(ref sol) = state.solution_3d {
            let needs_custom = state.warpage_scale > 0.5
                || state.explode_factor > 1e-3
                || state.hidden_bodies.iter().any(|&h| h);
            let display_mesh = if needs_custom {
                let (m, um) = kthermo_core::solver3d::build_display_mesh(
                    &state.scene_3d,
                    sol,
                    state.warpage_scale,
                    state.explode_factor,
                    &state.hidden_bodies,
                );
                state.last_warpage_um = um;
                Some(m)
            } else {
                None
            };
            let manual_range = state
                .lock_color_range
                .then_some((state.manual_color_min, state.manual_color_max));
            thermal_renderer.upload_solution_with_mesh_ex(
                device,
                sol,
                display_mesh.as_ref(),
                state.colormap,
                state.field_mode,
                state.transient_frame_idx,
                manual_range,
            );
            state.cached_display_mesh = display_mesh;
            if state.cae.show_isosurface {
                state.cae.iso_dirty_gpu = true;
            }
        }
        state.mesh_dirty_gpu = false;
        state.flow_dirty_gpu = false;
    } else if state.flow_dirty_gpu {
        if let Some(ref sol) = state.solution_3d {
            let keep_cfd3d = thermal_renderer.cfd3d_active;
            thermal_renderer.rebuild_flow_geometry(device, sol, state.flow_style);
            // Style changes must not swap 3D Navier-Stokes streamlines back to channel CFD
            if keep_cfd3d && state.cae.cfd3d_result.is_some() {
                state.cae.cfd3d_dirty_gpu = true;
            }
        }
        state.flow_dirty_gpu = false;
    }

    if state.cae.iso_dirty_gpu {
        state.cae.iso_dirty_gpu = false;
        if state.cae.show_isosurface {
            if let Some(ref sol) = state.solution_3d {
                let iso =
                    kthermo_core::post3d::extract_isosurface(sol, state.cae.iso_temp_c + 273.15);
                thermal_renderer.upload_isosurface(device, Some(&iso), [0.35, 0.90, 1.0]);
            }
        } else {
            thermal_renderer.upload_isosurface(device, None, [0.35, 0.90, 1.0]);
        }
    }

    if state.cae.cfd3d_dirty_gpu {
        state.cae.cfd3d_dirty_gpu = false;
        if let Some(ref cfd3d) = state.cae.cfd3d_result {
            thermal_renderer.upload_cfd_3d_streamlines(device, cfd3d, state.flow_style);
        }
    }

    // Temperature cross-section cap on the clip plane (isotherms continue across the cut face).
    // Rebuilt only when the slice, solution or legend range changes.
    if let Some(ref sol) = state.solution_3d {
        let last_frame = sol.transient_frames.len().checked_sub(1);
        let show_cap = state.tab == WorkspaceTab::Thermal3D
            && state.field_mode == FieldMode3D::Temperature
            && !state.cae.topo_preview_active
            && state.slice_axis != crate::renderer3d::SliceAxis::None
            && (state.transient_frame_idx.is_none()
                || (state.transient_frame_idx == last_frame && state.transient_alpha == 0.0));
        let (lo, hi) = thermal_renderer.scalar_range;
        let key = [
            Arc::as_ptr(sol) as usize as u64,
            state.slice_axis as u64,
            state.slice_frac.to_bits() as u64,
            lo.to_bits() as u64,
            hi.to_bits() as u64,
            show_cap as u64,
            state.field_mode as u64,
        ];
        if state.slice_cap_key != Some(key) {
            state.slice_cap_key = Some(key);
            thermal_renderer.rebuild_slice_cap(
                device,
                sol,
                state.slice_axis,
                state.slice_frac,
                show_cap,
            );
        }

        // Movable vector-glyph slice plane
        let g = state.glyph_slice;
        let cfd3d = state.cae.cfd3d_result.as_ref();
        let gkey = [
            Arc::as_ptr(sol) as usize as u64,
            cfd3d.map_or(0, |c| c as *const _ as usize as u64),
            g.enabled as u64 | ((g.field as u64) << 1) | ((g.axis as u64) << 3),
            g.frac.to_bits() as u64,
            g.resolution as u64,
            g.scale.to_bits() as u64,
            (state.tab == WorkspaceTab::Thermal3D) as u64,
            cfd3d.map_or(0, |c| c.streamlines.len() as u64),
        ];
        if state.glyph_key != Some(gkey) {
            state.glyph_key = Some(gkey);
            let mut gs = g;
            gs.enabled &= state.tab == WorkspaceTab::Thermal3D;
            thermal_renderer.rebuild_glyph_slice(device, sol, cfd3d, gs);
        }
    }
    state.flow_legend = crate::ui::FlowLegendInfo {
        flux_max: thermal_renderer.flux_mag_max,
        cfd_range: thermal_renderer.cfd_speed_range,
        glyph: thermal_renderer.glyph_legend,
    };
}

pub struct KThermoApp {
    egui_ctx: egui::Context,
    state: AppState,
    gpu: Option<GpuSurfaceState>,
    bridge: Option<KThermoBridgeServer>,
    fonts_installed: bool,
    /// Earliest time a deferred (throttled) redraw is due — lets the event loop sleep while idle
    /// instead of spinning at the display refresh rate.
    next_redraw_at: Option<Instant>,
}

/// Redraw cadence while only a background job / update download is running (progress text only).
const BACKGROUND_JOB_REDRAW: Duration = Duration::from_millis(80);

impl Default for KThermoApp {
    fn default() -> Self {
        Self::new()
    }
}

impl KThermoApp {
    pub fn new() -> Self {
        Self {
            egui_ctx: egui::Context::default(),
            state: AppState::default(),
            gpu: None,
            bridge: None,
            fonts_installed: false,
            next_redraw_at: None,
        }
    }

    fn serve_mcp_bridge(&mut self) {
        let Some(bridge) = self.bridge.as_ref() else {
            return;
        };
        let pending = bridge.pending();
        if pending.is_empty() {
            return;
        }
        for req in pending {
            let reply = match req.method.as_str() {
                "set_scene_3d" => {
                    match serde_json::from_value::<ThermalScene3D>(req.params.clone()) {
                        Ok(sc) => {
                            self.state.scene_3d = sc;
                            let (mn, mx) = self.state.scene_3d.bounds();
                            self.state.camera.fit_bounds(mn, mx);
                            self.state.run_3d_solver();
                            self.state.tab = WorkspaceTab::Thermal3D;
                            Ok(json!({ "updated": true }))
                        }
                        Err(e) => Err(format!("invalid scene json: {e}")),
                    }
                }
                "set_cycle" => match serde_json::from_value::<CycleConfig>(req.params.clone()) {
                    Ok(cfg) => {
                        self.state.cycle_cfg = cfg;
                        self.state.run_cycle_solver();
                        self.state.tab = WorkspaceTab::Cycles;
                        Ok(json!({ "updated": true }))
                    }
                    Err(e) => Err(format!("invalid cycle json: {e}")),
                },
                "capture_viewport" => self.capture_live_viewport(&req.params),
                other => Err(format!("unknown GUI bridge method: {other}")),
            };
            req.answer(reply);
        }
        if let Some(ref g) = self.gpu {
            g.window.request_redraw();
        }
    }

    fn capture_live_viewport(&mut self, params: &Value) -> Result<Value, String> {
        let Some(ref mut g) = self.gpu else {
            return Err("GPU surface is not active".into());
        };
        sync_gpu_scene_and_commercial(
            &g.device,
            &g.queue,
            &g.adapter_info,
            &mut g.thermal_renderer,
            &mut self.state,
        );
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mcp capture enc"),
            });
        g.thermal_renderer.render_ex(
            &g.queue,
            &mut enc,
            &g.offscreen_vp,
            &self.state.camera,
            self.state.slice_axis,
            self.state.slice_frac,
            self.state.show_isotherms,
            self.state.show_flux_arrows,
            self.state.show_cfd_arrows,
            self.state.show_wireframe,
            self.state.xray_mode,
        );
        g.queue.submit(Some(enc.finish()));

        let png = g
            .offscreen_vp
            .capture_png_bytes(&g.device, &g.queue)
            .map_err(|e| e.to_string())?;
        let mut saved_path = None;
        if let Some(path_str) = params.get("path").and_then(Value::as_str) {
            std::fs::write(path_str, &png).map_err(|e| e.to_string())?;
            saved_path = Some(path_str.to_string());
        }
        let (tmin, tmax) = self
            .state
            .solution_3d
            .as_ref()
            .map(|s| (s.t_min_k - 273.15, s.t_max_k - 273.15))
            .unwrap_or((25.0, 75.0));

        Ok(json!({
            "png_base64": encode_base64(&png),
            "width": g.offscreen_vp.width,
            "height": g.offscreen_vp.height,
            "t_min_celsius": tmin,
            "t_max_celsius": tmax,
            "saved_path": saved_path
        }))
    }

    fn redraw(&mut self) {
        self.next_redraw_at = None;
        self.serve_mcp_bridge();
        if let Some(picked) = crate::android_bridge::take_picked_file() {
            self.state.load_mesh_file(&picked);
        }
        let job_active = self.state.poll_async_job();
        let update_active = self.state.poll_update_events();
        let animating = self.state.tick_transient_animation();
        let flow_anim = self.state.tick_flow_animation();
        self.state.tick_kreate_live_watch();

        if self.state.restart_requested {
            self.state.restart_requested = false;
            match kthermo_core::updater::relaunch_current_executable() {
                Ok(()) => std::process::exit(0),
                Err(e) => {
                    self.state.status_toast =
                        format!("자동 재시작 실패 (수동으로 다시 실행해 주세요): {e}");
                }
            }
        }

        let Some(ref mut g) = self.gpu else {
            return;
        };
        if g.config.width == 0 || g.config.height == 0 {
            return;
        }

        sync_gpu_scene_and_commercial(
            &g.device,
            &g.queue,
            &g.adapter_info,
            &mut g.thermal_renderer,
            &mut self.state,
        );

        let frame = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                g.surface.configure(&g.device, &g.config);
                return;
            }
            _ => return,
        };
        let surface_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let raw_input = g.egui_state.take_egui_input(&g.window);
        let scalar_range = g.thermal_renderer.scalar_range;
        let vp_tex_id = g.offscreen_vp.egui_tex_id;
        let mut wanted_vp_px = None;

        let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            wanted_vp_px = draw_app_ui(ui, &mut self.state, vp_tex_id, scalar_range);
        });

        g.egui_state
            .handle_platform_output(&g.window, full_output.platform_output);

        if let Some((vw, vh)) = wanted_vp_px {
            g.offscreen_vp
                .ensure_size(&g.device, &mut g.egui_renderer, vw, vh);
        }
        sync_gpu_scene_and_commercial(
            &g.device,
            &g.queue,
            &g.adapter_info,
            &mut g.thermal_renderer,
            &mut self.state,
        );

        let mut encoder = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kthermo frame encoder"),
            });

        if self.state.tab == WorkspaceTab::Thermal3D {
            g.thermal_renderer.render_ex_flow(
                &g.queue,
                &mut encoder,
                &g.offscreen_vp,
                &self.state.camera,
                self.state.slice_axis,
                self.state.slice_frac,
                self.state.show_isotherms,
                self.state.show_flux_arrows,
                self.state.show_cfd_arrows,
                self.state.show_wireframe,
                self.state.xray_mode,
                self.state.flow_anim_time,
                self.state.flow_style,
            );
        }

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            g.egui_renderer
                .update_texture(&g.device, &g.queue, *id, delta);
        }

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [g.config.width, g.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let extra =
            g.egui_renderer
                .update_buffers(&g.device, &g.queue, &mut encoder, &paint_jobs, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kthermo egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            g.egui_renderer
                .render(&mut pass.forget_lifetime(), &paint_jobs, &screen);
        }

        for id in &full_output.textures_delta.free {
            g.egui_renderer.free_texture(id);
        }

        g.queue
            .submit(extra.into_iter().chain(Some(encoder.finish())));
        frame.present();

        if let Some(report_path) = self.state.pending_html_report_path.take() {
            if let Some(ref sol) = self.state.solution_3d {
                let png_b64 = g
                    .offscreen_vp
                    .capture_png_bytes(&g.device, &g.queue)
                    .ok()
                    .map(|bytes| encode_base64(&bytes));
                match kthermo_core::report::export_thermal_html_report(
                    &report_path,
                    &self.state.scene_3d,
                    sol,
                    png_b64.as_deref(),
                ) {
                    Ok(()) => {
                        self.state.status_toast = format!(
                            "HTML 엔지니어링 보고서 저장 완료: {}",
                            report_path.display()
                        );
                    }
                    Err(e) => {
                        self.state.status_toast = format!("HTML 보고서 저장 오류: {e}");
                    }
                }
            }
        }

        // Event-driven repaint scheduling: continuous only while something is visibly animating;
        // throttled while background work reports progress; otherwise sleep until input arrives.
        let egui_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|v| v.repaint_delay)
            .unwrap_or(Duration::MAX);
        let continuous = animating
            || flow_anim
            || self.state.is_playback_animating()
            || self.state.restart_requested
            || egui_delay.is_zero();
        if continuous {
            g.window.request_redraw();
        } else {
            let background = job_active
                || update_active
                || self.state.active_job.is_some()
                || self.state.update_rx.is_some();
            let mut wake: Option<Duration> = background.then_some(BACKGROUND_JOB_REDRAW);
            if egui_delay < Duration::from_secs(3600) {
                wake = Some(wake.map_or(egui_delay, |w| w.min(egui_delay)));
            }
            if let Some(d) = self.state.kreate_watch_next_poll_in() {
                wake = Some(wake.map_or(d, |w| w.min(d)));
            }
            if let Some(d) = wake {
                let at = Instant::now() + d;
                self.next_redraw_at = Some(self.next_redraw_at.map_or(at, |prev| prev.min(at)));
            }
        }
    }
}

impl ApplicationHandler for KThermoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        kthermo_core::updater::cleanup_old_backups_near_current_exe();
        self.state.maybe_start_startup_update_check();
        let attrs = Window::default_attributes()
            .with_title("KThermo — 열역학 & 3D 열전달 시뮬레이터 (Kreate + MCP)")
            .with_inner_size(winit::dpi::LogicalSize::new(1380.0, 860.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));

        let desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(window.clone())
            .expect("create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no compatible GPU adapter found");
        let adapter_info = adapter.get_info().name;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kthermo device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .expect("request wgpu device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: Vec::new(),
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        if !self.fonts_installed {
            install_korean_fonts_and_theme(&self.egui_ctx);
            self.fonts_installed = true;
        }

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        let mut egui_renderer =
            egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let mut thermal_renderer = ThermalRenderer3D::new(&device);
        if let Some(ref sol) = self.state.solution_3d {
            thermal_renderer.upload_solution(
                &device,
                sol,
                self.state.colormap,
                self.state.field_mode,
                self.state.transient_frame_idx,
            );
            self.state.mesh_dirty_gpu = false;
        }
        let offscreen_vp = OffscreenViewport::new(&device, Some(&mut egui_renderer), 900, 720);

        if self.bridge.is_none() {
            if let Some(info_path) = kthermo_bridge_info_path() {
                let win_wake = window.clone();
                if let Ok(b) = start_local_bridge(&info_path, move || {
                    win_wake.request_redraw();
                }) {
                    self.state.local_bridge_port = Some(b.port);
                    self.bridge = Some(b);
                }
            }
        }

        self.gpu = Some(GpuSurfaceState {
            window,
            surface,
            device,
            queue,
            adapter_info,
            config,
            egui_state,
            egui_renderer,
            thermal_renderer,
            offscreen_vp,
        });
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match self.next_redraw_at {
            Some(at) if Instant::now() >= at => {
                self.next_redraw_at = None;
                if let Some(ref g) = self.gpu {
                    g.window.request_redraw();
                }
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            Some(at) => event_loop.set_control_flow(ControlFlow::WaitUntil(at)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android drops its NativeWindow on suspend; release GPU surface cleanly.
        self.gpu = None;
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(ref mut g) = self.gpu {
            let resp = g.egui_state.on_window_event(&g.window, &event);
            if resp.repaint {
                g.window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(PhysicalSize { width, height }) => {
                if let Some(ref mut g) = self.gpu {
                    if width > 0 && height > 0 {
                        g.config.width = width;
                        g.config.height = height;
                        g.surface.configure(&g.device, &g.config);
                        g.window.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
            }
            _ => {}
        }
    }
}

pub fn run_event_loop(event_loop: EventLoop<()>) -> anyhow::Result<()> {
    let mut app = KThermoApp::new();
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// Renders headless full-UI & 3D thermal showcase PNG images using `wgpu` (works on Vulkan/Lavapipe, Metal, DX12)
/// so CI and headless environments can verify the exact visual output without a window server!
pub fn render_headless_showcase(out_dir: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    let adapter_info = adapter.get_info().name;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("kthermo headless device"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))?;

    let width = 1440u32;
    let height = 900u32;
    let ctx = egui::Context::default();
    install_korean_fonts_and_theme(&ctx);
    let mut state = AppState::default();

    let mut egui_renderer = egui_wgpu::Renderer::new(
        &device,
        OffscreenViewport::RENDER_FORMAT,
        egui_wgpu::RendererOptions::default(),
    );
    let mut thermal_renderer = ThermalRenderer3D::new(&device);
    if let Some(ref sol) = state.solution_3d {
        thermal_renderer.upload_solution(
            &device,
            sol,
            state.colormap,
            state.field_mode,
            state.transient_frame_idx,
        );
        state.mesh_dirty_gpu = false;
    }
    let mut vp_3d = OffscreenViewport::new(&device, Some(&mut egui_renderer), 980, 780);
    let ui_canvas = OffscreenViewport::new(&device, None, width, height);

    for (idx, (tab, filename)) in [
        (WorkspaceTab::Thermal3D, "kthermo_ui_3d.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_cfd_transient.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_flow_flux.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_jet_blade.png"),
        (WorkspaceTab::Cycles, "kthermo_ui_jet_cycle.png"),
        (WorkspaceTab::Cycles, "kthermo_ui_cycles.png"),
        (WorkspaceTab::PropsAndHx, "kthermo_ui_psychro_hx.png"),
        (WorkspaceTab::KreateMcp, "kthermo_ui_kreate_mcp.png"),
        (WorkspaceTab::CommercialCae, "kthermo_ui_commercial_opt.png"),
        (WorkspaceTab::CommercialCae, "kthermo_ui_commercial_mp.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_topo_3d.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_updater.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_flow_detail.png"),
        (WorkspaceTab::Thermal3D, "kthermo_ui_transient_slowmo.png"),
    ]
    .into_iter()
    .enumerate()
    {
        state.tab = tab;
        state.update_modal_open = false;
        state.xray_mode = false;
        state.cae.topo_preview_active = false;
        state.cae.show_isosurface = false;
        if idx == 1 {
            // Showcase Conjugate CFD curved 3D streamtubes + Transient 0->60s heating + Contact R
            state.scene_3d.cfd.enabled = true;
            state.scene_3d.cfd.inlet_velocity_m_s = 3.5;
            state.scene_3d.transient_duration_s = 60.0;
            state.scene_3d.transient_dt_s = 3.0;
            state.scene_3d.default_contact_resistance_m2_k_w = 25e-6;
            state.show_cfd_arrows = true;
            state.show_flux_arrows = false;
            state.camera.yaw = -0.66;
            state.camera.pitch = 0.56;
            state.run_3d_solver();
            if let Some(ref sol) = state.solution_3d {
                thermal_renderer.upload_solution(
                    &device,
                    sol,
                    state.colormap,
                    state.field_mode,
                    state.transient_frame_idx,
                );
            }
        } else if idx == 2 {
            // Showcase v0.9.2: Fresnel X-Ray + 3D Heat-Flux Streamtubes + 3D CFD Coolant Streamtubes + Particles!
            state.xray_mode = true;
            state.show_flux_arrows = true;
            state.show_cfd_arrows = true;
            state.camera.yaw = -0.62;
            state.camera.pitch = 0.44;
        } else if idx == 3 {
            // Showcase Jet Engine HPT Turbine Blade (Inconel 718 + YSZ TBC + Internal Bleed-Air Cooling + Heat Flow)
            state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::JetEngineTurbineBlade;
            state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
            state.sync_hidden_bodies_len();
            state.show_cfd_arrows = false;
            state.show_flux_arrows = true;
            state.slice_axis = crate::renderer3d::SliceAxis::None;
            let (mn, mx) = state.scene_3d.bounds();
            state.camera.fit_bounds(mn, mx);
            state.camera.yaw = -0.78;
            state.camera.pitch = 0.42;
            state.run_3d_solver();
            if let Some(ref sol) = state.solution_3d {
                thermal_renderer.upload_solution(
                    &device,
                    sol,
                    state.colormap,
                    state.field_mode,
                    state.transient_frame_idx,
                );
            }
        } else if idx == 4 {
            // Showcase Jet Engine Turbojet Propulsion Cycle (M=0.85 Cruise)
            state.cycle_cfg = CycleConfig::preset(kthermo_core::cycles::CycleKind::Turbojet);
            state.run_cycle_solver();
        } else if idx == 5 {
            // Showcase v0.3.0: Combined-Cycle Gas Turbine (CCGT) + Parametric Sensitivity Sweep
            state.cycle_cfg = CycleConfig::preset(kthermo_core::cycles::CycleKind::CombinedCycle);
            state.run_cycle_solver();
        } else if idx == 8 {
            // Showcase v1.0.0: Commercial CAE Studio — Pareto + Monte Carlo UQ + Tornado + 3D SIMP Topology
            state.cae.sub_tab = CommercialSubTab::OptimizeAndTopo;
            state.cae.pareto_result = Some(kthermo_core::optimize_uq::run_pareto_optimization(
                &state.cae.pareto_cfg,
            ));
            state.cae.uq_result = Some(kthermo_core::optimize_uq::run_monte_carlo_uq(
                &state.cae.uq_cfg,
            ));
            state.cae.topo_result =
                kthermo_core::topology_opt::run_thermal_topology_opt(&state.cae.topo_cfg).ok();
        } else if idx == 9 {
            // Showcase v1.0.0: Commercial CAE Studio — 3D Navier-Stokes CFD + S2S Radiosity + Battery Runaway + PCB/Joule + DELPHI
            state.cae.sub_tab = CommercialSubTab::Multiphysics;
            state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::CpuFinnedHeatsink;
            state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
            state.sync_hidden_bodies_len();
            state.run_3d_solver();
            if let Some(ref sol) = state.solution_3d {
                state.cae.cfd3d_result =
                    kthermo_core::cfd3d::solve_cfd_3d_navier_stokes(sol, &state.cae.cfd3d_cfg).ok();
                state.cae.s2s_result = Some(
                    kthermo_core::radiation_s2s::analyze_scene_s2s_radiation(&state.scene_3d, sol),
                );
                state.cae.delphi_ctm = Some(kthermo_core::industry_physics::extract_delphi_ctm(
                    &state.scene_3d,
                    sol,
                ));
            }
            state.cae.battery_result = Some(
                kthermo_core::industry_physics::simulate_battery_thermal_runaway(
                    &state.cae.battery_cfg,
                ),
            );
            if let Ok(bench) = crate::gpu_solver::run_gpu_thermal_compute(
                &device,
                &queue,
                32,
                32,
                16,
                60,
                adapter_info.clone(),
            ) {
                state.cae.gpu_bench_result = Some(bench);
            }
        } else if idx == 10 {
            // Showcase v1.0.0: 3D SIMP Organic Topology Heatsink Mesh Preview + Commercial 3D Toolbar
            if state.cae.topo_result.is_none() {
                state.cae.topo_result =
                    kthermo_core::topology_opt::run_thermal_topology_opt(&state.cae.topo_cfg).ok();
            }
            state.cae.topo_preview_active = true;
            state.cae.topo_dirty_gpu = true;
            state.show_flux_arrows = false;
            state.show_cfd_arrows = false;
            state.show_wireframe = false;
            if let Some(ref topo) = state.cae.topo_result {
                let (mn, mx) = topo.extracted_mesh.bounds();
                state.camera.fit_bounds(mn, mx);
                state.camera.yaw = -0.68;
                state.camera.pitch = 0.52;
            }
        } else if idx == 12 {
            // Showcase v1.2.0: dense RK4 CFD streamlines colored by speed + cut-face temperature cap
            // with isotherms + heat-flux vector-glyph slice plane
            state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::CpuFinnedHeatsink;
            state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
            state.sync_hidden_bodies_len();
            state.scene_3d.cfd.enabled = true;
            state.scene_3d.cfd.inlet_velocity_m_s = 3.5;
            state.show_cfd_arrows = true;
            state.show_flux_arrows = false;
            state.show_wireframe = false;
            state.slice_axis = crate::renderer3d::SliceAxis::Y;
            state.slice_frac = 0.55;
            state.glyph_slice = crate::renderer3d::GlyphSliceSettings {
                enabled: true,
                field: crate::renderer3d::GlyphField::HeatFlux,
                axis: crate::renderer3d::SliceAxis::Y,
                frac: 0.55,
                resolution: 30,
                scale: 1.1,
            };
            state.isotherm_bands = 18;
            let (mn, mx) = state.scene_3d.bounds();
            state.camera.fit_bounds(mn, mx);
            state.camera.yaw = 2.45;
            state.camera.pitch = 0.46;
            state.run_3d_solver();
            state.mesh_dirty_gpu = true;
        } else if idx == 13 {
            // Showcase v1.2.0: slow-motion transient playback (interpolated between solver frames)
            // with the probe T(t) curve + synced timeline cursor
            state.glyph_slice.enabled = false;
            state.slice_axis = crate::renderer3d::SliceAxis::None;
            state.scene_3d.cfd.enabled = false;
            state.show_cfd_arrows = false;
            state.show_flux_arrows = true;
            state.scene_3d.transient_duration_s = 60.0;
            state.scene_3d.transient_dt_s = 3.0;
            state.camera.yaw = -0.66;
            state.camera.pitch = 0.50;
            state.run_3d_solver();
            state.sidebar_3d_tab = crate::ui::Sidebar3DTab::Analysis;
            state.playback_speed = 0.1;
            if let Some((t0, t1)) = state.transient_span() {
                state.set_transient_time(t0 + (t1 - t0) * 0.37);
            }
            if let Some(sol) = state.solution_3d.clone() {
                state.picked_point = crate::renderer3d::pick_surface_point_ex(
                    &state.camera,
                    980.0 / 780.0,
                    0.52,
                    0.56,
                    &sol,
                    None,
                    state.transient_frame_idx,
                    state.slice_axis,
                    state.slice_frac,
                );
            }
            state.mesh_dirty_gpu = true;
        } else if idx == 11 {
            // Showcase v1.0.0: Auto-Update Center Modal with verified release notes
            state.cae.topo_preview_active = false;
            state.mesh_dirty_gpu = true;
            state.show_flux_arrows = false;
            state.update_modal_open = true;
            state.update_status = crate::ui::UpdateUiStatus::Available;
            let plat = kthermo_core::updater::TargetPlatform::current();
            state.update_check_result = Some(kthermo_core::updater::UpdateCheckResult {
                current_version: kthermo_core::updater::CURRENT_VERSION.to_string(),
                platform: plat,
                latest: kthermo_core::updater::ReleaseInfo {
                    tag_name: "v1.2.1".to_string(),
                    version: kthermo_core::updater::SemVer::parse("1.2.1").unwrap(),
                    name: "KThermo v1.2.1 (Preview)".to_string(),
                    body: "## 주요 변경사항\n- 상용 CAE 스튜디오: 3D Navier-Stokes CFD · S2S 복사 · EV 열폭주 · PCB/Joule · DELPHI\n- NSGA-II 파레토 최적화 · Monte Carlo UQ · 3D SIMP 위상 최적화 · WGSL GPU Compute\n- VTK/FMI 2.0/PDF/FLIR CSV · 5대 플랫폼 자동 업데이트 & 영구 서명 Android APK".to_string(),
                    html_url: "https://github.com/knoxxr/KThermo/releases/tag/v1.2.1".to_string(),
                    published_at: "2026-12-03T16:00:00Z".to_string(),
                    prerelease: false,
                    asset: Some(kthermo_core::updater::ReleaseAsset {
                        name: "kthermo-linux-x86_64.tar.gz".to_string(),
                        download_url: "https://github.com/knoxxr/KThermo/releases/download/v1.2.1/kthermo-linux-x86_64.tar.gz".to_string(),
                        size: 36_200_000,
                        content_type: "application/gzip".to_string(),
                    }),
                    checksum_asset: Some(kthermo_core::updater::ReleaseAsset {
                        name: "SHA256SUMS.txt".to_string(),
                        download_url: "https://github.com/knoxxr/KThermo/releases/download/v1.2.1/SHA256SUMS.txt".to_string(),
                        size: 512,
                        content_type: "text/plain".to_string(),
                    }),
                    manual_asset: None,
                },
                update_available: true,
                skipped: false,
                checked_at_unix: kthermo_core::updater::now_unix_secs(),
            });
        }
        sync_gpu_scene_and_commercial(
            &device,
            &queue,
            &adapter_info,
            &mut thermal_renderer,
            &mut state,
        );
        // Run two passes so egui layout settles exact sizes and textures
        for _ in 0..2 {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width as f32, height as f32),
                )),
                ..Default::default()
            };
            let sr = thermal_renderer.scalar_range;
            let tex_id = vp_3d.egui_tex_id;
            let mut wanted = None;
            let out = ctx.run_ui(raw, |ui| {
                wanted = draw_app_ui(ui, &mut state, tex_id, sr);
            });
            if let Some((vw, vh)) = wanted {
                vp_3d.ensure_size(&device, &mut egui_renderer, vw, vh);
            }
            sync_gpu_scene_and_commercial(
                &device,
                &queue,
                &adapter_info,
                &mut thermal_renderer,
                &mut state,
            );

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless showcase enc"),
            });
            if tab == WorkspaceTab::Thermal3D {
                thermal_renderer.render_ex_flow(
                    &queue,
                    &mut encoder,
                    &vp_3d,
                    &state.camera,
                    state.slice_axis,
                    state.slice_frac,
                    state.show_isotherms,
                    state.show_flux_arrows,
                    state.show_cfd_arrows,
                    state.show_wireframe,
                    state.xray_mode,
                    0.35,
                    state.flow_style,
                );
            }
            for (id, delta) in &out.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
            let jobs = ctx.tessellate(out.shapes, 1.0);
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            let extra = egui_renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("headless egui pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ui_canvas.render_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                egui_renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
            }
            for id in &out.textures_delta.free {
                egui_renderer.free_texture(id);
            }
            queue.submit(extra.into_iter().chain(Some(encoder.finish())));
        }
        let png = ui_canvas.capture_png_bytes(&device, &queue)?;
        std::fs::write(out_dir.join(filename), png)?;
    }

    // --- Mobile Smartphone Portrait Showcase (430×932) ---
    let mob_w = 430u32;
    let mob_h = 932u32;
    let mob_canvas = OffscreenViewport::new(&device, None, mob_w, mob_h);
    state.update_modal_open = false;
    state.mobile_menu_open = false;
    state.mobile_ui_preview = false; // naturally compact at 430px width
    state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::JetEngineTurbineBlade;
    state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
    state.sync_hidden_bodies_len();
    state.show_cfd_arrows = false;
    state.slice_axis = crate::renderer3d::SliceAxis::None;
    state.glyph_slice.enabled = false;
    state.picked_point = None;
    state.playback_speed = crate::ui::DEFAULT_PLAYBACK_SPEED;
    let (mn, mx) = state.scene_3d.bounds();
    state.camera.fit_bounds(mn, mx);
    state.camera.yaw = -0.78;
    state.camera.pitch = 0.42;
    state.run_3d_solver();
    if let Some(ref sol) = state.solution_3d {
        thermal_renderer.upload_solution(
            &device,
            sol,
            state.colormap,
            state.field_mode,
            state.transient_frame_idx,
        );
    }

    for (m_idx, (tab, snap, filename)) in [
        (
            WorkspaceTab::Thermal3D,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_3d.png",
        ),
        (
            WorkspaceTab::Thermal3D,
            crate::ui::MobileSheetSnap::Half,
            "kthermo_ui_mobile_sheet.png",
        ),
        (
            WorkspaceTab::Cycles,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_cycle.png",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        state.tab = tab;
        state.mobile_sheet_snap = snap;
        if m_idx == 0 {
            state.show_flux_arrows = true;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Probe;
            state.picked_point = Some(crate::renderer3d::PickedSurfacePoint {
                pos_m: [0.004, 0.008, 0.032],
                temp_c: 1094.2,
                flux_w_m2: 118_400.0,
                stress_mpa: 242.5,
                tri: [0, 0, 0],
                bary: [1.0, 0.0, 0.0],
            });
        } else {
            state.show_flux_arrows = false;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Orbit;
            state.picked_point = None;
        }
        if m_idx == 2 {
            state.cycle_cfg = CycleConfig::preset(kthermo_core::cycles::CycleKind::Turbojet);
            state.run_cycle_solver();
        }
        for _ in 0..2 {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(mob_w as f32, mob_h as f32),
                )),
                ..Default::default()
            };
            let sr = thermal_renderer.scalar_range;
            let tex_id = vp_3d.egui_tex_id;
            let mut wanted = None;
            let out = ctx.run_ui(raw, |ui| {
                wanted = draw_app_ui(ui, &mut state, tex_id, sr);
            });
            if let Some((vw, vh)) = wanted {
                vp_3d.ensure_size(&device, &mut egui_renderer, vw, vh);
            }
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless mobile enc"),
            });
            if tab == WorkspaceTab::Thermal3D {
                thermal_renderer.render_ex_flow(
                    &queue,
                    &mut encoder,
                    &vp_3d,
                    &state.camera,
                    state.slice_axis,
                    state.slice_frac,
                    state.show_isotherms,
                    state.show_flux_arrows,
                    state.show_cfd_arrows,
                    state.show_wireframe,
                    state.xray_mode,
                    0.35,
                    state.flow_style,
                );
            }
            for (id, delta) in &out.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
            let jobs = ctx.tessellate(out.shapes, 1.0);
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [mob_w, mob_h],
                pixels_per_point: 1.0,
            };
            let extra = egui_renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("headless mobile egui pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &mob_canvas.render_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                egui_renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
            }
            for id in &out.textures_delta.free {
                egui_renderer.free_texture(id);
            }
            queue.submit(extra.into_iter().chain(Some(encoder.finish())));
        }
        let png = mob_canvas.capture_png_bytes(&device, &queue)?;
        std::fs::write(out_dir.join(filename), png)?;
    }

    Ok(())
}
