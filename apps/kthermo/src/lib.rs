//! Shared cross-platform `wgpu` + `egui` + `winit` shell for KThermo (Windows, macOS, Linux, Android)
//! plus headless full-UI offscreen showcase renderer for automated visual verification & CI!

pub mod android_bridge;
pub mod design_advice;
pub mod gpu_solver;
pub mod i18n;
pub mod plots;
pub mod renderer3d;
pub mod smart_controls;
pub mod ui;
pub mod ui_commercial;
pub mod ui_guided;

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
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

/// Registers the native Android in-place APK downloader + PackageInstaller hook (used by Android JNI).
pub fn register_android_install_apk_hook(
    install_apk: impl Fn(&str, Option<&str>) -> Result<(), String> + Send + Sync + 'static,
) {
    kthermo_core::updater::register_install_apk_hook(install_apk);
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
        let iters = state
            .cae
            .gpu_bench_iters
            .max(crate::gpu_solver::sweeps_to_steady_state(nz));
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
                let [nx, ny, nz] = bench.dims;
                state.status_toast = format!(
                    "{}: {nx}×{ny}×{nz} ({:.1} ms, {:.1} MCells/s)",
                    state
                        .lang
                        .pick("WGSL GPU Compute 완료", "WGSL GPU Compute finished"),
                    bench.elapsed_ms,
                    bench.throughput_mcells_per_s
                );
                state.cae.gpu_bench_result = Some(bench);
            }
            Err(e) => {
                state.status_toast = format!(
                    "{}: {e}",
                    state.lang.pick("GPU Compute 오류", "GPU Compute error")
                );
            }
        }
    }

    if state.cae.topo_dirty_gpu {
        state.cae.topo_dirty_gpu = false;
        state.mesh_dirty_gpu = true;
    }

    let manual_range = state
        .lock_color_range
        .then_some((state.manual_color_min, state.manual_color_max));
    // Playback and colour changes keep the geometry, so only the vertex colours are rewritten.
    if state.recolor_dirty_gpu && !state.mesh_dirty_gpu {
        let recolored = !state.cae.topo_preview_active
            && state.field_mode != FieldMode3D::DeltaT
            && state.solution_3d.as_ref().is_some_and(|sol| {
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
        state.mesh_dirty_gpu = !recolored;
    }
    state.recolor_dirty_gpu = false;

    if state.mesh_dirty_gpu {
        if state.field_mode == FieldMode3D::DeltaT && state.cae.baseline_solution.is_none() {
            // Without a baseline there is no difference to show.
            state.field_mode = FieldMode3D::Temperature;
        }
        let topo = state
            .cae
            .topo_preview_active
            .then_some(state.cae.topo_result.as_ref())
            .flatten();
        if let Some(topo) = topo {
            thermal_renderer.upload_topology_preview(device, topo, state.colormap);
        } else if let Some(ref sol) = state.solution_3d {
            let needs_custom = state.warpage_scale > 0.5
                || state.explode_factor > 1e-3
                || state.hidden_bodies.iter().any(|&h| h);
            let display_mesh = needs_custom.then(|| {
                let (m, um) = kthermo_core::solver3d::build_display_mesh(
                    &state.scene_3d,
                    sol,
                    state.warpage_scale,
                    state.explode_factor,
                    &state.hidden_bodies,
                );
                state.last_warpage_um = um;
                m
            });
            match state.cae.baseline_solution {
                Some(ref base) if state.field_mode == FieldMode3D::DeltaT => {
                    let diff =
                        kthermo_core::post3d::compute_ab_diff(base, sol, &state.cae.baseline_label);
                    thermal_renderer.upload_ab_diff_overlay(
                        device,
                        sol,
                        &diff,
                        display_mesh.as_ref(),
                    );
                    state.cae.ab_diff = Some(diff);
                }
                _ => thermal_renderer.upload_solution_with_mesh_ex(
                    device,
                    sol,
                    display_mesh.as_ref(),
                    state.colormap,
                    state.field_mode,
                    state.transient_frame_idx,
                    manual_range,
                ),
            }
            state.cached_display_mesh = display_mesh;
            state.cae.iso_dirty_gpu |= state.cae.show_isosurface;
            // The upload rebuilt the channel-flow tubes; put the 3D Navier-Stokes ones back.
            state.cae.cfd3d_dirty_gpu |= state.cae.cfd3d_result.is_some();
        } else {
            state.cached_display_mesh = None;
            thermal_renderer.upload_unsolved_scene(device, &state.scene_3d, &state.hidden_bodies);
        }
        if thermal_renderer.mesh_too_large {
            state.status_toast = state
                .lang
                .pick(
                    "모델이 GPU 버퍼 한도를 넘어 3D로 표시할 수 없습니다 (해석 결과는 유효합니다)",
                    "The model exceeds the GPU buffer limit and cannot be drawn (results are valid)",
                )
                .into();
        }
        state.mesh_dirty_gpu = false;
        state.flow_dirty_gpu = false;
    } else if state.flow_dirty_gpu {
        if let Some(ref sol) = state.solution_3d {
            thermal_renderer.rebuild_flow_geometry(device, sol, state.flow_style);
            state.cae.cfd3d_dirty_gpu |= state.cae.cfd3d_result.is_some();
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
}

/// How often finished background work is collected while something is running.
const JOB_POLL: Duration = Duration::from_millis(100);
/// Retry delay when the window system has no frame for us.
const FRAME_RETRY: Duration = Duration::from_millis(100);

pub struct KThermoApp {
    egui_ctx: egui::Context,
    state: AppState,
    gpu: Option<GpuSurfaceState>,
    bridge: Option<KThermoBridgeServer>,
    /// Wakes the event loop from the bridge thread, whichever window currently exists.
    wake: Option<EventLoopProxy<()>>,
    /// Next time background work has to be looked at.
    next_tick: Option<Instant>,
    /// Next time egui asked to be repainted without input.
    next_repaint: Option<Instant>,
    /// Why the application cannot continue; returned from [`run_event_loop`].
    fatal: Option<String>,
}

impl Default for KThermoApp {
    fn default() -> Self {
        Self::new()
    }
}

impl KThermoApp {
    pub fn new() -> Self {
        let mut state = AppState::default();
        state.autosave_enabled = true;
        state.has_autosave = kthermo_core::project::autosave_path().exists();
        state.recent_projects = kthermo_core::project::load_recent_projects();
        Self {
            egui_ctx: egui::Context::default(),
            state,
            gpu: None,
            bridge: None,
            wake: None,
            next_tick: None,
            next_repaint: None,
            fatal: None,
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
                            self.state.replace_scene(sc, None);
                            self.state.tab = WorkspaceTab::Thermal3D;
                            if self.state.run_3d_solver() {
                                Ok(json!({ "updated": true }))
                            } else {
                                Err(self.state.status_toast.clone())
                            }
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
        // `null` when there is no solution: a made-up range would look like a result.
        let sol = self.state.solution_3d.as_ref();
        let tmin = sol.map(|s| s.t_min_k - 273.15);
        let tmax = sol.map(|s| s.t_max_k - 273.15);

        Ok(json!({
            "png_base64": encode_base64(&png),
            "width": g.offscreen_vp.width,
            "height": g.offscreen_vp.height,
            "t_min_celsius": tmin,
            "t_max_celsius": tmax,
            "saved_path": saved_path
        }))
    }

    /// Collects finished background work. Runs on a timer, so results arrive even while the
    /// window is hidden and nothing is being drawn. Returns `true` when the screen is out of date.
    fn tick_background(&mut self) -> bool {
        self.serve_mcp_bridge();
        let mut changed = crate::android_bridge::take_insets_changed();
        if let Some(picked) = crate::android_bridge::take_picked_file() {
            self.state.load_mesh_file(&picked);
            changed = true;
        }
        changed |= self.state.poll_async_job();
        changed |= self.state.poll_update_events();
        let previewing = self.state.preview_running();
        changed |= previewing && !self.state.poll_preview();
        changed |= self.state.fix_advice_running() && {
            self.state.poll_fix_advice();
            true
        };
        changed |= self.state.tick_kreate_live_watch();
        let autosave_due = self.state.tick_autosave();

        let mut next: Option<Duration> = autosave_due;
        let mut within = |d: Duration| next = Some(next.map_or(d, |n| n.min(d)));
        if self.state.active_job.is_some()
            || self.state.update_rx.is_some()
            || self.state.fix_advice_running()
            || self.state.kreate_collab_link.is_some()
        {
            within(JOB_POLL);
        }
        if self.state.preview_running() {
            within(Duration::from_millis(15));
        }
        if self.state.kreate_auto_watch {
            within(Duration::from_millis(500));
        }
        self.next_tick = next.map(|d| Instant::now() + d);
        changed
    }

    fn redraw(&mut self) {
        self.tick_background();
        let animating = self.state.tick_transient_animation();
        let flow_anim = self.state.tick_flow_animation();

        if self.state.restart_requested {
            self.state.restart_requested = false;
            self.state.flush_autosave();
            match kthermo_core::updater::relaunch_current_executable() {
                Ok(()) => std::process::exit(0),
                Err(e) => {
                    self.state.status_toast = format!(
                        "{}: {e}",
                        self.state.lang.pick(
                            "자동 재시작 실패 (수동으로 다시 실행해 주세요)",
                            "Automatic restart failed (please start the app again)"
                        )
                    );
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
                g.window.request_redraw();
                return;
            }
            // No frame right now (hidden window, busy compositor): try again later instead of
            // waiting for an input event that may never come.
            _ => {
                self.next_repaint = Some(Instant::now() + FRAME_RETRY);
                return;
            }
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
        let repaint_after = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);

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
                        self.state.last_exported_path = Some(report_path.clone());
                        self.state.status_toast = format!(
                            "{}: {}",
                            self.state
                                .lang
                                .pick("HTML 엔지니어링 보고서 저장 완료", "HTML report saved"),
                            report_path.display()
                        );
                    }
                    Err(e) => {
                        self.state.status_toast = format!(
                            "{}: {e}",
                            self.state
                                .lang
                                .pick("HTML 보고서 저장 오류", "Cannot save HTML report")
                        );
                    }
                }
            }
        }

        // Only real animation asks for the next frame at once; everything else is woken by its
        // timer in `about_to_wait`, so an idle window costs nothing.
        let animate = animating || flow_anim || self.state.transient_playing;
        if animate || repaint_after.is_zero() || self.state.restart_requested {
            g.window.request_redraw();
            self.next_repaint = None;
        } else {
            self.next_repaint = Instant::now().checked_add(repaint_after);
        }
        // Clicks handled in this frame may have started background work.
        self.next_tick = Some(match self.next_tick {
            Some(t) => t.min(Instant::now() + JOB_POLL),
            None => Instant::now() + JOB_POLL,
        });
    }

    /// Creates the window, surface, device and renderers.
    fn create_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<GpuSurfaceState, String> {
        let attrs = Window::default_attributes()
            .with_title("KThermo — 열역학 & 3D 열전달 시뮬레이터 (Kreate + MCP)")
            .with_inner_size(winit::dpi::LogicalSize::new(1380.0, 860.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("create window: {e}"))?,
        );

        let desc = wgpu::InstanceDescriptor::new_without_display_handle().with_env();
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create surface: {e}"))?;

        // Prefer the fast GPU, but a software adapter still beats not starting.
        let request = |fallback| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: fallback,
            }))
        };
        let adapter = request(false)
            .or_else(|_| request(true))
            .map_err(|e| format!("no compatible GPU adapter: {e}"))?;
        let adapter_info = adapter.get_info().name;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kthermo device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("open GPU device ({adapter_info}): {e}"))?;

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| format!("{adapter_info} cannot present to this window"))?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: Vec::new(),
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        self.reset_egui_context();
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
        let thermal_renderer = ThermalRenderer3D::new(&device);
        self.state.mark_gpu_dirty();
        let offscreen_vp = OffscreenViewport::new(&device, Some(&mut egui_renderer), 900, 720);

        Ok(GpuSurfaceState {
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
        })
    }

    /// Starts a fresh egui context that keeps widget memory.
    ///
    /// egui uploads the font atlas once and then only sends changes. After Android destroyed the
    /// surface the new renderer has no atlas, so continuing with the old context would draw text
    /// from a texture that does not exist.
    fn reset_egui_context(&mut self) {
        let ctx = egui::Context::default();
        let memory = self.egui_ctx.memory(|m| m.clone());
        ctx.memory_mut(|m| *m = memory);
        install_korean_fonts_and_theme(&ctx);
        ctx.set_zoom_factor(self.state.ui_scale);
        self.egui_ctx = ctx;
    }

    fn start_bridge(&mut self) {
        if self.bridge.is_some() {
            return;
        }
        let (Some(info_path), Some(wake)) = (kthermo_bridge_info_path(), self.wake.clone()) else {
            return;
        };
        // Not every platform's proxy can be shared between threads as it is.
        let wake = std::sync::Mutex::new(wake);
        if let Ok(b) = start_local_bridge(&info_path, move || {
            if let Ok(w) = wake.lock() {
                let _ = w.send_event(());
            }
        }) {
            self.state.local_bridge_port = Some(b.port);
            self.bridge = Some(b);
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, reason: String) {
        #[cfg(not(target_os = "android"))]
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("KThermo")
            .set_description(format!(
                "그래픽 장치를 시작할 수 없습니다 (Vulkan/Metal/DX12 드라이버를 확인하세요).\n\
                 Cannot start the graphics device (check the Vulkan/Metal/DX12 driver).\n\n{reason}"
            ))
            .show();
        self.fatal = Some(reason);
        event_loop.exit();
    }
}

impl ApplicationHandler for KThermoApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        kthermo_core::updater::cleanup_old_backups_near_current_exe();
        self.state.maybe_start_startup_update_check();
        match self.create_gpu(event_loop) {
            Ok(gpu) => {
                gpu.window.request_redraw();
                self.gpu = Some(gpu);
                self.start_bridge();
            }
            Err(e) => self.fail(event_loop, e),
        }
    }

    /// The bridge thread received a request.
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, _event: ()) {
        if self.tick_background() {
            if let Some(ref g) = self.gpu {
                g.window.request_redraw();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let mut redraw = false;
        if self.next_tick.is_some_and(|t| t <= now) {
            redraw |= self.tick_background();
        }
        if self.next_repaint.is_some_and(|t| t <= now) {
            self.next_repaint = None;
            redraw = true;
        }
        if redraw {
            if let Some(ref g) = self.gpu {
                g.window.request_redraw();
            }
        }
        let wake = match (self.next_tick, self.next_repaint) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        event_loop.set_control_flow(wake.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.state.flush_autosave();
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android drops its NativeWindow on suspend and may kill the process without another
        // callback: release the GPU surface and save unsaved work now.
        self.gpu = None;
        self.state.active_touches.clear();
        self.state.flush_autosave();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(ref mut g) = self.gpu {
            let resp = g.egui_state.on_window_event(&g.window, &event);
            if needs_redraw(&event, resp.repaint) {
                g.window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => self.state.active_touches.clear(),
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

/// egui asks for a repaint after every event it does not handle itself, `RedrawRequested` included.
/// Obeying that would make every frame request the next one and never let the window idle.
fn needs_redraw(event: &WindowEvent, egui_wants_repaint: bool) -> bool {
    egui_wants_repaint && !matches!(event, WindowEvent::RedrawRequested)
}

pub fn run_event_loop(event_loop: EventLoop<()>) -> anyhow::Result<()> {
    let mut app = KThermoApp::new();
    app.wake = Some(event_loop.create_proxy());
    let java_wake = event_loop.create_proxy();
    crate::android_bridge::set_waker(move || {
        let _ = java_wake.send_event(());
    });
    event_loop.run_app(&mut app)?;
    match app.fatal {
        Some(e) => Err(anyhow::anyhow!(e)),
        None => Ok(()),
    }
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
    ]
    .into_iter()
    .enumerate()
    {
        state.tab = tab;
        state.update_modal_open = false;
        state.home_launcher_open = false;
        state.cad_import_wizard = None;
        state.active_help_topic = None;
        state.assistant_open = false;
        state.xray_mode = false;
        state.cae.topo_preview_active = false;
        state.cae.show_isosurface = false;
        state.selected_body_3d = None;
        if idx == 1 {
            // Showcase Conjugate CFD + White-Box Boundary Setup + Goal Auto-Tune + SmartParam + Live ΔT Badge
            state.sidebar_3d_tab = crate::ui::Sidebar3DTab::Boundary;
            state.prev_t_max_c = Some(89.5);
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
            // Showcase Fresnel X-Ray + 3D Streamtubes + In-Canvas 3D Part Direct-Manipulation Popover!
            state.xray_mode = true;
            state.show_flux_arrows = true;
            state.show_cfd_arrows = true;
            state.camera.yaw = -0.62;
            state.camera.pitch = 0.44;
            if let Some(first_body) = state.scene_3d.bodies.first() {
                state.selected_body_3d = Some(crate::renderer3d::PickedBodyFace {
                    body_idx: 0,
                    body_name: first_body.name.clone(),
                    face_side: kthermo_core::mesh3d::FaceSide::PosZ,
                    pos_m: [0.0, 0.0, 0.012],
                });
            }
        } else if idx == 3 {
            // Showcase Jet Engine HPT Turbine Blade + Step 3 Analysis & Prescriptions
            state.sidebar_3d_tab = crate::ui::Sidebar3DTab::Analysis;
            state.prev_t_max_c = None;
            state.target_temp_goal_c = 1120.0;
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
            state.target_temp_goal_c = 75.0;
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
                crate::gpu_solver::sweeps_to_steady_state(16),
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
                    tag_name: "v1.4.0".to_string(),
                    version: kthermo_core::updater::SemVer::parse("1.4.0").unwrap(),
                    name: "KThermo v1.4.0 (Preview)".to_string(),
                    body: "## 주요 변경사항\n- 비전문가 가이드 워크플로: 작업 시작 홈 런처 · 3단계 CAD 열해석 마법사 · [?] 공학 용어 사전 · 안 A~D 비교 스냅샷\n- 평문 신호등 진단 카드 & 1페이지 핵심 요약 HTML/PDF 보고서 · 오프라인 한/영 자연어 설계 도우미\n- 실생활 4종 프리셋(충전기·LED·노트북·모터제어함) · 실내 면적(m²/평) 기반 HVAC 냉방 산정 · 자동저장 복원".to_string(),
                    html_url: "https://github.com/MinaryHub/KThermo/releases/tag/v1.4.0".to_string(),
                    published_at: "2026-12-21T00:00:00Z".to_string(),
                    prerelease: false,
                    asset: Some(kthermo_core::updater::ReleaseAsset {
                        name: "kthermo-linux-x86_64.tar.gz".to_string(),
                        download_url: "https://github.com/MinaryHub/KThermo/releases/download/v1.4.0/kthermo-linux-x86_64.tar.gz".to_string(),
                        size: 36_800_000,
                        content_type: "application/gzip".to_string(),
                    }),
                    checksum_asset: Some(kthermo_core::updater::ReleaseAsset {
                        name: "SHA256SUMS.txt".to_string(),
                        download_url: "https://github.com/MinaryHub/KThermo/releases/download/v1.4.0/SHA256SUMS.txt".to_string(),
                        size: 653,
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
        // Run three passes so egui layout and resized offscreen viewport textures settle completely
        for _ in 0..3 {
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

    // --- Mobile Smartphone Portrait Showcase (430×932 logical @ 2x Retina = 860×1864 px) ---
    let mob_w_pt = 430u32;
    let mob_h_pt = 932u32;
    let mob_scale = 2.0f32;
    let mob_w_px = (mob_w_pt as f32 * mob_scale) as u32;
    let mob_h_px = (mob_h_pt as f32 * mob_scale) as u32;
    let mob_canvas = OffscreenViewport::new(&device, None, mob_w_px, mob_h_px);
    ctx.set_pixels_per_point(mob_scale);
    state.update_modal_open = false;
    state.update_status = crate::ui::UpdateUiStatus::Idle;
    state.update_check_result = None;
    state.mobile_menu_open = false;
    state.mobile_ui_preview = false; // naturally compact at 430pt width
    state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::JetEngineTurbineBlade;
    state.target_temp_goal_c = 1120.0;
    state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
    state.sync_hidden_bodies_len();
    state.xray_mode = false;
    state.show_cfd_arrows = false;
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

    for (m_idx, (tab, snap, filename)) in [
        (
            WorkspaceTab::Thermal3D,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_3d.png",
        ),
        (
            WorkspaceTab::Thermal3D,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_cfd.png",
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
        (
            WorkspaceTab::CommercialCae,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_cae.png",
        ),
        (
            WorkspaceTab::PropsAndHx,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_hx.png",
        ),
        (
            WorkspaceTab::KreateMcp,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_kreate.png",
        ),
        (
            WorkspaceTab::Thermal3D,
            crate::ui::MobileSheetSnap::Collapsed,
            "kthermo_ui_mobile_menu.png",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        state.tab = tab;
        state.mobile_sheet_snap = snap;
        state.mobile_menu_open = m_idx == 7;
        if m_idx == 0 {
            state.xray_mode = false;
            state.show_flux_arrows = true;
            state.show_cfd_arrows = false;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Probe;
            state.picked_point = Some(crate::renderer3d::PickedSurfacePoint {
                pos_m: [0.004, 0.008, 0.032],
                temp_c: 1094.2,
                flux_w_m2: 118_400.0,
                stress_mpa: 242.5,
            });
        } else if m_idx == 1 {
            // Mobile CFD + Fresnel X-Ray + Heat Flux Streamlines on CPU Pin-Fin Heatsink
            state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::CpuFinnedHeatsink;
            state.target_temp_goal_c = 75.0;
            state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
            state.sync_hidden_bodies_len();
            state.scene_3d.cfd.enabled = true;
            state.scene_3d.cfd.inlet_velocity_m_s = 3.5;
            state.xray_mode = true;
            state.show_flux_arrows = true;
            state.show_cfd_arrows = true;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Orbit;
            state.picked_point = None;
            let (mn, mx) = state.scene_3d.bounds();
            state.camera.fit_bounds(mn, mx);
            state.camera.yaw = -0.64;
            state.camera.pitch = 0.48;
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
        } else if m_idx == 2 {
            // Restore Jet Engine Blade for bottom-sheet White-Box & SmartParam workflow showcase
            state.sidebar_3d_tab = crate::ui::Sidebar3DTab::Boundary;
            state.prev_t_max_c = Some(1148.0);
            state.target_temp_goal_c = 1120.0;
            state.active_preset_3d = kthermo_core::mesh3d::ThermalPreset3D::JetEngineTurbineBlade;
            state.scene_3d = ThermalScene3D::from_preset(state.active_preset_3d);
            state.sync_hidden_bodies_len();
            state.xray_mode = false;
            state.show_flux_arrows = false;
            state.show_cfd_arrows = false;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Orbit;
            state.picked_point = None;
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
        } else {
            state.show_flux_arrows = false;
            state.show_cfd_arrows = false;
            state.mobile_touch_tool = crate::ui::MobileTouchTool::Orbit;
            state.picked_point = None;
        }
        if m_idx == 3 {
            state.cycle_cfg = CycleConfig::preset(kthermo_core::cycles::CycleKind::Turbojet);
            state.run_cycle_solver();
        }
        if m_idx == 4 {
            state.cae.sub_tab = CommercialSubTab::OptimizeAndTopo;
        }
        sync_gpu_scene_and_commercial(
            &device,
            &queue,
            &adapter_info,
            &mut thermal_renderer,
            &mut state,
        );
        for _ in 0..3 {
            let mut raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(mob_w_pt as f32, mob_h_pt as f32),
                )),
                ..Default::default()
            };
            raw.viewports.insert(
                egui::ViewportId::ROOT,
                egui::ViewportInfo {
                    native_pixels_per_point: Some(mob_scale),
                    ..Default::default()
                },
            );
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
            let jobs = ctx.tessellate(out.shapes, mob_scale);
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [mob_w_px, mob_h_px],
                pixels_per_point: mob_scale,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_a_frame_does_not_request_the_next_one() {
        assert!(!needs_redraw(&WindowEvent::RedrawRequested, true));
        assert!(needs_redraw(&WindowEvent::Focused(true), true));
        assert!(!needs_redraw(&WindowEvent::Focused(true), false));
    }
}
