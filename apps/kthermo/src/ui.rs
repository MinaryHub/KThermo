//! Complete Dual-Mode (Beginner Guided <-> Expert Detailed), Bilingual (KR/EN),
//! Desktop & Mobile Touch-Responsive UI for KThermo.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use egui::{Color32, RichText, ScrollArea, Sense, Slider, Stroke, Ui, Vec2};
use glam::Vec3;

#[cfg(not(target_os = "android"))]
use kthermo_core::benchmarks::export_vv_certificate_html;
use kthermo_core::benchmarks::{run_vv_benchmarks, BenchmarkSuiteResult};
use kthermo_core::cfd_channel::CfdFlowAxis;
use kthermo_core::cycles::{
    solve_cycle, sweep_cycle_parameter, CycleConfig, CycleKind, CycleResult, CycleSweepParam,
    CycleSweepResult,
};
use kthermo_core::doe::{
    build_doe_template_scenarios, run_doe_matrix, DoeMatrixResult, DoeTemplate,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::doe::{export_doe_csv, export_doe_html};
use kthermo_core::flow_network::{
    default_ev_manifold_branches, solve_parallel_flow_network, ParallelFlowNetworkResult,
};
use kthermo_core::fluids::{
    estimate_convection_h, state_ph, state_ps, state_pt, state_px, state_tx, FluidKind, FluidState,
};
use kthermo_core::hx::{
    optimize_heatsink, solve_heat_exchanger, HeatExchangerResult, HeatExchangerSpec,
    HeatsinkParams, HxFlowArrangement,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::jedec::export_jedec_csv;
use kthermo_core::materials::{SolidMaterial, SolidMaterialId};
#[cfg(not(target_os = "android"))]
use kthermo_core::mesh3d::export_thermal_glb;
use kthermo_core::mesh3d::{
    import_cad_assembly_with_unit, BatteryColdplateSpec, BodyPart, CadLengthUnit, FaceBoundaryKind,
    FaceBoundaryPatch, FaceSide, HeatLoadProfile, ThermalPreset3D, ThermalProbe, ThermalScene3D,
    TriMesh, VolumeShape,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::project::{load_project, save_project};
use kthermo_core::project::{KThermoProject, KreateThermalAssignment, PROJECT_SCHEMA_VERSION};
use kthermo_core::psychrometrics::{psychro_from_tdb_rh, solve_hvac_coil, HvacCoilResult};
#[cfg(not(target_os = "android"))]
use kthermo_core::reliability::export_spice_netlist;
use kthermo_core::reliability::{
    extract_rc_thermal_network, solve_fan_operating_point, FanCurvePreset, FanOperatingPointResult,
    ThermalRcNetwork,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::report::export_thermal_csv;
use kthermo_core::solver3d::{
    closed_loop_heatsink_optimize, run_mesh_convergence_study, sample_line_profile,
    solve_thermal_3d, solve_thermal_3d_with_progress, AuditVerdict, MeshConvergenceStudy,
    ThermalSolution3D,
};
use kthermo_core::updater::{
    check_for_updates, download_and_apply_update, format_bytes, load_settings, now_unix_secs,
    open_url_in_browser, save_settings, TargetPlatform, UpdateApplyReport, UpdateCheckResult,
    UpdateProgress, UpdateSettings, CURRENT_VERSION,
};
use kthermo_core::ColormapKind;
use kthermo_kreate::ai_connect::{locate_sibling_mcp_binary, AiClientApp, ConnectStatus};
use kthermo_kreate::bridge_client::{
    contacts_to_thermal_interfaces, detect_kreate_contacts, discover_kreate, fetch_kreate_snapshot,
    infer_material_from_name, kreate_redo, kreate_undo, pull_bodies_with_assignments,
    push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate, push_heatsink_to_kreate,
    push_hotspot_markers_to_kreate, push_thermal_colors_to_kreate, push_thermal_glb_to_kreate,
    push_warped_glb_to_kreate, KreateContactPair, KreateEndpoint, KreateObjectSummary,
};

use crate::i18n::{CoolingEnvironmentPreset, Lang, UxLevel, WorkspaceTab};
use crate::plots::{
    draw_colorbar_overlay, draw_cycle_diagram, draw_doe_comparison_chart, draw_exergy_bars,
    draw_flow_legend, draw_jedec_derating_chart, draw_line_profile_chart,
    draw_parametric_sweep_chart, draw_psychrometric_chart, draw_transient_curve, DiagramKind,
};
use crate::renderer3d::{
    pick_body_face, pick_surface_point_ex, CameraViewPreset, FieldMode3D, FlowVizSettings,
    GlyphField, GlyphSliceSettings, OrbitCamera, PickedSurfacePoint, SliceAxis, FLOW_DENSITY_MAX,
};
use crate::theme;

/// Legend ranges of the magnitude-colored flow overlays.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowLegendInfo {
    /// Max heat-flux magnitude of the heat-flow streamlines [W/m²].
    pub flux_max: Option<f32>,
    /// `(min, max)` CFD streamline speed [m/s].
    pub cfd_range: Option<(f32, f32)>,
    /// Glyph plane field + max magnitude.
    pub glyph: Option<(GlyphField, f32)>,
}

/// Playback speed presets shared by every animated view (transient field, flow particles, EV
/// runaway). `1×` plays a whole transient run in [`TRANSIENT_PLAYBACK_BASE_S`] seconds.
pub const PLAYBACK_PRESETS: [f32; 6] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
/// Default playback speed: slow enough to follow particles and the heating front comfortably.
pub const DEFAULT_PLAYBACK_SPEED: f32 = 0.5;
/// Real seconds a full transient (or EV runaway) run takes at `1×` playback.
pub const TRANSIENT_PLAYBACK_BASE_S: f64 = 10.0;
use crate::ui_commercial::{
    draw_3d_commercial_toolbar_extras, draw_commercial_cae_tab, draw_picked_face_bc_bar,
    CommercialCaeState,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashPairUi {
    PT,
    PH,
    PS,
    PX,
    TX,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sidebar3DTab {
    Geometry,
    Boundary,
    Analysis,
    Verify,
}

pub enum AsyncJobOutput {
    Thermal3D(Result<Box<ThermalSolution3D>, String>),
    MeshConvergence(Result<MeshConvergenceStudy, String>),
    DoeMatrix(Result<DoeMatrixResult, String>),
    RcNetwork(Result<ThermalRcNetwork, String>),
    VvBenchmarks(Result<BenchmarkSuiteResult, String>),
}

pub struct ActiveAsyncJob {
    pub label_ko: String,
    pub label_en: String,
    pub progress_pct: Arc<AtomicU8>,
    pub stage_text: Arc<Mutex<String>>,
    pub cancel_flag: Arc<AtomicBool>,
    pub rx: mpsc::Receiver<AsyncJobOutput>,
    pub started_at: Instant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateUiStatus {
    Idle,
    Checking,
    UpToDate,
    Available,
    Downloading,
    Installed,
    Error(String),
}

pub enum UpdateUiEvent {
    CheckDone {
        manual: bool,
        result: Result<Box<UpdateCheckResult>, String>,
    },
    InstallDone(Result<UpdateApplyReport, String>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobileSheetSnap {
    Collapsed,
    Half,
    Expanded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobileTouchTool {
    Orbit,
    Probe,
}

pub struct AppState {
    pub lang: Lang,
    pub ux_level: UxLevel,
    pub tab: WorkspaceTab,
    pub sidebar_3d_tab: Sidebar3DTab,
    pub ui_scale: f32,
    pub mobile_drawer_open: bool,
    pub mobile_sheet_snap: MobileSheetSnap,
    pub mobile_menu_open: bool,
    pub mobile_touch_tool: MobileTouchTool,
    pub mobile_ui_preview: bool,

    // --- 3D Thermal FEA/FVM State ---
    pub active_preset_3d: ThermalPreset3D,
    pub heatsink_params: HeatsinkParams,
    pub battery_spec: BatteryColdplateSpec,
    pub cooling_preset: CoolingEnvironmentPreset,
    pub scene_3d: ThermalScene3D,
    /// Shared, immutable 3D solution (`Arc` so per-frame UI access never deep-clones the field).
    pub solution_3d: Option<Arc<ThermalSolution3D>>,
    pub mesh_dirty_gpu: bool,
    /// Colors-only GPU refresh (colormap / field / transient frame / legend range changed) —
    /// served by the renderer's recolor fast path without rebuilding geometry.
    pub color_dirty_gpu: bool,
    pub camera: OrbitCamera,
    pub colormap: ColormapKind,
    pub field_mode: FieldMode3D,
    pub slice_axis: SliceAxis,
    pub slice_frac: f32,
    pub show_isotherms: bool,
    pub show_wireframe: bool,
    pub xray_mode: bool,
    pub explode_factor: f32,
    pub hidden_bodies: Vec<bool>,
    pub lock_color_range: bool,
    pub manual_color_min: f32,
    pub manual_color_max: f32,
    pub cached_display_mesh: Option<TriMesh>,
    pub hover_point: Option<PickedSurfacePoint>,
    pub show_flux_arrows: bool,
    pub show_cfd_arrows: bool,
    pub animate_flow: bool,
    pub flow_style: FlowVizSettings,
    pub flow_dirty_gpu: bool,
    pub flow_anim_time: f32,
    pub last_flow_tick: Option<Instant>,
    pub cae: CommercialCaeState,
    /// Transient frame at or before the playback time (the one probes / picking read).
    pub transient_frame_idx: Option<usize>,
    /// Blend `0..1` from `transient_frame_idx` toward the next frame (smooth slow motion).
    pub transient_alpha: f32,
    /// Continuous simulated playback time [s] on the transient timeline.
    pub transient_time_s: f64,
    pub transient_playing: bool,
    /// Global playback speed multiplier (transient, flow particles, EV runaway).
    pub playback_speed: f32,
    /// Loop playback at the end of the timeline instead of stopping.
    pub playback_loop: bool,
    /// Movable vector-glyph slice plane (heat flux / 3D CFD velocity).
    pub glyph_slice: GlyphSliceSettings,
    /// Isotherm contour bands across the color range.
    pub isotherm_bands: u32,
    /// Key of the last uploaded slice cap / glyph plane (rebuild only when inputs change).
    pub slice_cap_key: Option<[u64; 7]>,
    pub glyph_key: Option<[u64; 8]>,
    /// Legend ranges of the magnitude-colored flow overlays (copied from the renderer each sync).
    pub flow_legend: FlowLegendInfo,
    pub last_anim_instant: Option<Instant>,
    pub pending_html_report_path: Option<PathBuf>,

    // Async background solver & Undo/Redo history (v0.8.0)
    pub active_job: Option<ActiveAsyncJob>,
    pub undo_stack: Vec<ThermalScene3D>,
    pub redo_stack: Vec<ThermalScene3D>,
    /// Scene that produced the current solution (pre-edit snapshot for automatic Undo of inspector edits).
    pub last_solved_scene: Option<ThermalScene3D>,
    /// Debounced re-solve deadline while the user is still dragging a slider / typing a value.
    pub pending_solve_at: Option<Instant>,
    /// Last hover-pick inputs (pointer, camera, frame) so the CPU ray-cast only reruns when they change.
    pub hover_pick_key: Option<[f32; 11]>,
    /// Desktop inspector side panel visibility (toggle: `Ctrl+B`).
    pub show_inspector: bool,
    /// Keyboard shortcut / help overlay (`F1`).
    pub show_shortcuts_help: bool,
    /// Last persisted UI preferences (saved again only when something changes).
    pub saved_prefs: crate::prefs::UiPrefs,
    /// `true` once the persisted UI scale has been applied to the egui context.
    pub prefs_zoom_applied: bool,

    // Face BC builder UI state
    pub new_bc_side: FaceSide,
    pub new_bc_kind_idx: usize,
    pub new_bc_value: f64,
    pub new_bc_body_idx: usize,

    // v0.5.0 / v0.6.0 / v0.7.0 Industrial Production UI state
    pub cad_import_unit: CadLengthUnit,
    pub transient_profile_idx: usize,
    pub line_profile_axis: usize,
    pub new_probe_name: String,
    pub new_probe_mm: [f32; 3],
    pub convergence_study: Option<MeshConvergenceStudy>,
    pub doe_template: DoeTemplate,
    pub doe_result: Option<DoeMatrixResult>,
    pub warpage_scale: f32,
    pub last_warpage_um: f64,
    pub picked_point: Option<PickedSurfacePoint>,
    pub rc_network: Option<ThermalRcNetwork>,
    pub fan_preset: FanCurvePreset,
    pub fan_op: Option<FanOperatingPointResult>,
    pub flow_network: Option<ParallelFlowNetworkResult>,
    pub vv_benchmarks: Option<BenchmarkSuiteResult>,

    // Multi-touch tracking for Android / touchscreens
    pub active_touches: HashMap<u64, egui::Pos2>,
    pub prev_pinch_dist: Option<f32>,
    pub prev_pinch_center: Option<egui::Pos2>,

    // --- Thermodynamic Cycle & Parametric Sweep State ---
    pub cycle_cfg: CycleConfig,
    pub cycle_result: Option<CycleResult>,
    pub diagram_kind: DiagramKind,
    pub sweep_param: CycleSweepParam,
    pub sweep_result: CycleSweepResult,

    // --- EOS Flash, Heat Exchanger & Psychrometrics (HVAC) State ---
    pub eos_fluid: FluidKind,
    pub eos_pair: FlashPairUi,
    pub eos_p_bar: f64,
    pub eos_t_c: f64,
    pub eos_h_kj: f64,
    pub eos_s_kj: f64,
    pub eos_quality: f64,
    pub eos_state: Option<FluidState>,
    pub conv_vel_m_s: f64,
    pub conv_len_m: f64,
    pub conv_pipe: bool,
    pub hx_spec: HeatExchangerSpec,
    pub hx_result: HeatExchangerResult,
    pub psychro_tdb_c: f64,
    pub psychro_rh_pct: f64,
    pub psychro_t_coil_c: f64,
    pub psychro_bf: f64,
    pub psychro_flow_m3_s: f64,
    pub psychro_coil: HvacCoilResult,

    // --- Kreate Co-Design Studio & MCP Hub State ---
    pub kreate_endpoint: Option<KreateEndpoint>,
    pub kreate_objects: Vec<KreateObjectSummary>,
    pub kreate_assignments: BTreeMap<String, KreateThermalAssignment>,
    pub kreate_contacts: Vec<KreateContactPair>,
    pub kreate_auto_watch: bool,
    pub kreate_auto_push_colors: bool,
    pub kreate_last_fingerprint: Option<u64>,
    pub kreate_last_poll: Option<Instant>,
    pub kreate_contact_tim_r_mm2: f64,
    pub local_bridge_port: Option<u16>,
    pub status_toast: String,

    // --- Auto-Updater State (v0.8.2) ---
    pub update_settings: UpdateSettings,
    pub update_modal_open: bool,
    pub update_status: UpdateUiStatus,
    pub update_check_result: Option<UpdateCheckResult>,
    pub update_apply_report: Option<UpdateApplyReport>,
    pub update_progress: Option<UpdateProgress>,
    pub update_rx: Option<mpsc::Receiver<UpdateUiEvent>>,
    pub restart_requested: bool,
}

impl Default for AppState {
    fn default() -> Self {
        let prefs = crate::prefs::load();
        let heatsink_params = HeatsinkParams::default();
        let battery_spec = BatteryColdplateSpec::default();
        let scene_3d = ThermalScene3D::from_heatsink(&heatsink_params);
        let hidden_bodies = vec![false; scene_3d.bodies.len()];
        let solution_3d = solve_thermal_3d(&scene_3d).ok().map(Arc::new);
        let mut camera = OrbitCamera::default();
        let (init_min_c, init_max_c) = if let Some(ref sol) = solution_3d {
            camera.fit_bounds(sol.grid_min, sol.grid_max);
            ((sol.t_min_k - 273.15) as f32, (sol.t_max_k - 273.15) as f32)
        } else {
            (25.0, 85.0)
        };

        let cycle_cfg = CycleConfig::preset(CycleKind::Rankine);
        let cycle_result = solve_cycle(&cycle_cfg).ok();
        let sweep_param = CycleSweepParam::PressureRatio;
        let sweep_result = sweep_cycle_parameter(&cycle_cfg, sweep_param, 11);
        let eos_state = state_pt(FluidKind::Water, 8_000_000.0, 773.15).ok();
        let hx_spec = HeatExchangerSpec::default();
        let hx_result = solve_heat_exchanger(&hx_spec);
        let psychro_in = psychro_from_tdb_rh(305.15, 0.68, 101_325.0); // 32°C, 68% RH summer outdoor air
        let psychro_coil = solve_hvac_coil(&psychro_in, 284.15, 0.15, 1.2); // 11°C coil ADP
        let kreate_endpoint = discover_kreate();
        let snap = kreate_endpoint
            .as_ref()
            .and_then(|ep| fetch_kreate_snapshot(ep).ok());
        let kreate_last_fingerprint = snap.as_ref().map(|s| s.fingerprint);
        let kreate_objects = snap.map(|s| s.objects).unwrap_or_default();

        Self {
            lang: prefs.lang,
            ux_level: prefs.ux_level,
            tab: prefs.tab,
            sidebar_3d_tab: Sidebar3DTab::Geometry,
            ui_scale: prefs.ui_scale,
            mobile_drawer_open: false,
            mobile_sheet_snap: MobileSheetSnap::Collapsed,
            mobile_menu_open: false,
            mobile_touch_tool: MobileTouchTool::Orbit,
            mobile_ui_preview: false,
            active_preset_3d: ThermalPreset3D::CpuFinnedHeatsink,
            heatsink_params,
            battery_spec,
            cooling_preset: CoolingEnvironmentPreset::StandardCoolingFan,
            scene_3d,
            solution_3d,
            mesh_dirty_gpu: true,
            color_dirty_gpu: false,
            camera,
            colormap: prefs.colormap,
            field_mode: FieldMode3D::Temperature,
            slice_axis: SliceAxis::None,
            slice_frac: 0.55,
            show_isotherms: true,
            show_wireframe: false,
            xray_mode: false,
            explode_factor: 0.0,
            hidden_bodies,
            lock_color_range: false,
            manual_color_min: init_min_c,
            manual_color_max: init_max_c,
            cached_display_mesh: None,
            hover_point: None,
            show_flux_arrows: false,
            show_cfd_arrows: true,
            animate_flow: true,
            flow_style: FlowVizSettings::default(),
            flow_dirty_gpu: false,
            flow_anim_time: 0.35,
            last_flow_tick: None,
            cae: CommercialCaeState::default(),
            transient_frame_idx: None,
            transient_alpha: 0.0,
            transient_time_s: 0.0,
            transient_playing: false,
            playback_speed: prefs.playback_speed,
            playback_loop: prefs.playback_loop,
            glyph_slice: GlyphSliceSettings::default(),
            isotherm_bands: 14,
            slice_cap_key: None,
            glyph_key: None,
            flow_legend: FlowLegendInfo::default(),
            last_anim_instant: None,
            pending_html_report_path: None,
            active_job: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_solved_scene: None,
            pending_solve_at: None,
            hover_pick_key: None,
            show_inspector: prefs.show_inspector,
            show_shortcuts_help: false,
            saved_prefs: prefs.clone(),
            prefs_zoom_applied: false,
            new_bc_side: FaceSide::PosZ,
            new_bc_kind_idx: 0,
            new_bc_value: 5_000.0,
            new_bc_body_idx: 0,
            cad_import_unit: CadLengthUnit::AutoDetect,
            transient_profile_idx: 0,
            line_profile_axis: 0,
            new_probe_name: "TC_User".into(),
            new_probe_mm: [0.0, 0.0, 5.0],
            convergence_study: None,
            doe_template: DoeTemplate::MaterialVsAirflow,
            doe_result: None,
            warpage_scale: 0.0,
            last_warpage_um: 0.0,
            picked_point: None,
            rc_network: None,
            fan_preset: FanCurvePreset::Server80mmHighStatic,
            fan_op: None,
            flow_network: None,
            vv_benchmarks: None,
            active_touches: HashMap::new(),
            prev_pinch_dist: None,
            prev_pinch_center: None,
            cycle_cfg,
            cycle_result,
            diagram_kind: DiagramKind::Ts,
            sweep_param,
            sweep_result,
            eos_fluid: FluidKind::Water,
            eos_pair: FlashPairUi::PT,
            eos_p_bar: 80.0,
            eos_t_c: 500.0,
            eos_h_kj: 3399.0,
            eos_s_kj: 6.72,
            eos_quality: 0.5,
            eos_state,
            conv_vel_m_s: 2.5,
            conv_len_m: 0.08,
            conv_pipe: false,
            hx_spec,
            hx_result,
            psychro_tdb_c: 32.0,
            psychro_rh_pct: 68.0,
            psychro_t_coil_c: 11.0,
            psychro_bf: 0.15,
            psychro_flow_m3_s: 1.2,
            psychro_coil,
            kreate_endpoint,
            kreate_objects,
            kreate_assignments: BTreeMap::new(),
            kreate_contacts: Vec::new(),
            kreate_auto_watch: false,
            kreate_auto_push_colors: true,
            kreate_last_fingerprint,
            kreate_last_poll: None,
            kreate_contact_tim_r_mm2: 25.0,
            local_bridge_port: None,
            status_toast: "준비 완료 — 프리셋을 선택하거나 Kreate와 실시간 연동하세요.".into(),
            update_settings: load_settings(),
            update_modal_open: false,
            update_status: UpdateUiStatus::Idle,
            update_check_result: None,
            update_apply_report: None,
            update_progress: None,
            update_rx: None,
            restart_requested: false,
        }
    }
}

impl AppState {
    pub fn to_project(&self) -> KThermoProject {
        KThermoProject {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: self.scene_3d.title.clone(),
            scene_3d: self.scene_3d.clone(),
            heatsink_params: self.heatsink_params.clone(),
            battery_spec: self.battery_spec.clone(),
            cycle_cfg: self.cycle_cfg.clone(),
            sweep_param: self.sweep_param,
            hx_spec: self.hx_spec.clone(),
            psychro_tdb_c: self.psychro_tdb_c,
            psychro_rh_pct: self.psychro_rh_pct,
            psychro_t_coil_c: self.psychro_t_coil_c,
            psychro_bf: self.psychro_bf,
            psychro_flow_m3_s: self.psychro_flow_m3_s,
            colormap: self.colormap,
            kreate_assignments: self.kreate_assignments.clone(),
        }
    }

    pub fn load_from_project(&mut self, proj: KThermoProject) {
        self.scene_3d = proj.scene_3d;
        self.heatsink_params = proj.heatsink_params;
        self.battery_spec = proj.battery_spec;
        self.cycle_cfg = proj.cycle_cfg;
        self.sweep_param = proj.sweep_param;
        self.hx_spec = proj.hx_spec;
        self.hx_result = solve_heat_exchanger(&self.hx_spec);
        self.psychro_tdb_c = proj.psychro_tdb_c;
        self.psychro_rh_pct = proj.psychro_rh_pct;
        self.psychro_t_coil_c = proj.psychro_t_coil_c;
        self.psychro_bf = proj.psychro_bf;
        self.psychro_flow_m3_s = proj.psychro_flow_m3_s;
        self.recompute_psychrometrics();
        self.colormap = proj.colormap;
        self.kreate_assignments = proj.kreate_assignments;
        let (mn, mx) = self.scene_3d.bounds();
        self.camera.fit_bounds(mn, mx);
        self.run_cycle_solver();
        self.start_3d_solver_async();
    }

    pub fn load_mesh_file(&mut self, path: &std::path::Path) {
        match import_cad_assembly_with_unit(path, self.cad_import_unit) {
            Ok(asm) => {
                let title = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ImportedCAD")
                    .to_string();
                let solid_count = asm.solids.len();
                let mut bodies: Vec<BodyPart> = asm
                    .solids
                    .into_iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        let mat = infer_material_from_name(&s.name)
                            .unwrap_or(SolidMaterialId::Aluminum6063);
                        let is_die = s.name.to_ascii_lowercase().contains("die")
                            || s.name.to_ascii_lowercase().contains("cpu")
                            || s.name.to_ascii_lowercase().contains("chip")
                            || s.name.to_ascii_lowercase().contains("cell");
                        BodyPart {
                            name: s.name,
                            material: mat,
                            mesh: s.mesh,
                            shape: VolumeShape::CustomMesh,
                            heat_power_w: if is_die || (solid_count == 1 && idx == 0) {
                                45.0
                            } else {
                                0.0
                            },
                            fixed_temperature_k: None,
                            custom_material: None,
                            load_profile: HeatLoadProfile::Constant,
                        }
                    })
                    .collect();
                if bodies.iter().all(|b| b.heat_power_w <= 0.0) {
                    if let Some(first) = bodies.first_mut() {
                        first.heat_power_w = 45.0;
                    }
                }
                self.scene_3d = ThermalScene3D {
                    title,
                    bodies,
                    ..ThermalScene3D::default()
                };
                let (mn, mx) = self.scene_3d.bounds();
                self.scene_3d.probes = vec![ThermalProbe {
                    name: "TC1_Center".into(),
                    pos_m: [
                        0.5 * (mn[0] + mx[0]),
                        0.5 * (mn[1] + mx[1]),
                        0.5 * (mn[2] + mx[2]),
                    ],
                }];
                self.convergence_study = None;
                self.doe_result = None;
                self.camera.fit_bounds(mn, mx);
                self.start_3d_solver_async();
                self.status_toast = format!(
                    "{} 불러오기 완료 ({}개 솔리드 | 단위: {}, ×{:.4}, 원본 최대 {:.1})",
                    asm.format.label(),
                    solid_count,
                    asm.applied_unit.label_ko(),
                    asm.scale_factor,
                    asm.raw_max_dim
                );
            }
            Err(e) => self.status_toast = format!("{e}"),
        }
    }

    pub fn recompute_psychrometrics(&mut self) {
        let inlet = psychro_from_tdb_rh(
            self.psychro_tdb_c + 273.15,
            self.psychro_rh_pct * 0.01,
            101_325.0,
        );
        self.psychro_coil = solve_hvac_coil(
            &inlet,
            self.psychro_t_coil_c + 273.15,
            self.psychro_bf,
            self.psychro_flow_m3_s,
        );
    }

    /// Advances the luminous flow-pulse & particle-advection clock while CFD or heat-flux flow is visible.
    pub fn tick_flow_animation(&mut self) -> bool {
        let has_cfd_flow = self.show_cfd_arrows
            && self
                .solution_3d
                .as_ref()
                .is_some_and(|s| s.cfd_result.is_some());
        let has_flux_flow = self.show_flux_arrows && self.solution_3d.is_some();
        let has_motion =
            self.animate_flow && (self.flow_style.show_pulses || self.flow_style.show_particles);
        if !has_motion || self.tab != WorkspaceTab::Thermal3D || !(has_cfd_flow || has_flux_flow) {
            self.last_flow_tick = None;
            return false;
        }
        let now = Instant::now();
        let dt = self
            .last_flow_tick
            .map(|prev| now.duration_since(prev).as_secs_f32().clamp(0.0, 0.05))
            .unwrap_or(0.016);
        self.last_flow_tick = Some(now);
        let speed = self.flow_style.speed.clamp(0.25, 2.50) * self.playback_speed.clamp(0.01, 4.0);
        self.flow_anim_time = (self.flow_anim_time + dt * speed).rem_euclid(1000.0);
        true
    }

    /// `(t_start, t_end)` of the current transient timeline (needs at least two frames).
    pub fn transient_span(&self) -> Option<(f64, f64)> {
        let frames = &self.solution_3d.as_ref()?.transient_frames;
        if frames.len() < 2 {
            return None;
        }
        let t0 = frames.first()?.time_s;
        let t1 = frames.last()?.time_s;
        (t0.is_finite() && t1.is_finite() && t1 > t0).then_some((t0, t1))
    }

    /// Seeks the transient timeline to simulated time `t` [s]: picks the bracketing frames and the
    /// blend factor so the GPU recolor interpolates smoothly between solver steps.
    pub fn set_transient_time(&mut self, t: f64) {
        let Some(sol) = self.solution_3d.as_ref() else {
            return;
        };
        let frames = &sol.transient_frames;
        let Some((t0, t1)) = self.transient_span() else {
            return;
        };
        let t = if t.is_finite() { t.clamp(t0, t1) } else { t1 };
        let n = frames.len();
        let hi = frames.partition_point(|f| f.time_s <= t).clamp(1, n - 1);
        let lo = hi - 1;
        let span = (frames[hi].time_s - frames[lo].time_s).max(1e-12);
        let mut alpha = ((t - frames[lo].time_s) / span).clamp(0.0, 1.0) as f32;
        let mut idx = lo;
        if alpha > 0.9999 {
            idx = hi;
            alpha = 0.0;
        }
        self.transient_time_s = t;
        if self.transient_frame_idx != Some(idx) || (self.transient_alpha - alpha).abs() > 1e-6 {
            self.transient_frame_idx = Some(idx);
            self.transient_alpha = alpha;
            self.color_dirty_gpu = true;
        }
    }

    /// Play / pause the transient timeline (restarts from the beginning when at the end).
    pub fn toggle_transient_play(&mut self) {
        let Some((t0, t1)) = self.transient_span() else {
            return;
        };
        self.transient_playing = !self.transient_playing;
        if self.transient_playing && self.transient_time_s >= t1 - 1e-9 {
            self.set_transient_time(t0);
        }
    }

    /// Steps one solver frame forward (`dir > 0`) or backward on the transient timeline, or one
    /// 1/24 s animation tick of the flow particles when no transient run exists. Pauses playback.
    pub fn step_playback(&mut self, dir: i32) {
        if self.tab == WorkspaceTab::CommercialCae {
            self.cae.step_battery_playback(dir);
            return;
        }
        if self.transient_span().is_some() {
            self.transient_playing = false;
            let times: Vec<f64> = self
                .solution_3d
                .as_ref()
                .map(|s| s.transient_frames.iter().map(|f| f.time_s).collect())
                .unwrap_or_default();
            let t = self.transient_time_s;
            let target = if dir > 0 {
                times.iter().copied().find(|&ft| ft > t + 1e-9)
            } else {
                times.iter().rev().copied().find(|&ft| ft < t - 1e-9)
            };
            if let Some(ft) = target {
                self.set_transient_time(ft);
            }
        } else {
            self.animate_flow = false;
            let tick = self.flow_style.speed.clamp(0.25, 2.5) / 24.0;
            self.flow_anim_time =
                (self.flow_anim_time + dir.signum() as f32 * tick).rem_euclid(1000.0);
        }
    }

    /// Moves the global playback speed to the next slower (`dir < 0`) / faster preset.
    pub fn cycle_playback_speed(&mut self, dir: i32) {
        let cur = self.playback_speed;
        let next = if dir > 0 {
            PLAYBACK_PRESETS.iter().copied().find(|&p| p > cur + 1e-4)
        } else {
            PLAYBACK_PRESETS
                .iter()
                .rev()
                .copied()
                .find(|&p| p < cur - 1e-4)
        };
        if let Some(p) = next {
            self.playback_speed = p;
        }
    }

    /// Whether any timeline-driven animation is running (keeps the event loop repainting).
    pub fn is_playback_animating(&self) -> bool {
        self.transient_playing
            || (self.tab == WorkspaceTab::CommercialCae && self.cae.battery_playing)
    }

    pub fn tick_transient_animation(&mut self) -> bool {
        let battery = self.cae.tick_battery_playback(
            self.tab == WorkspaceTab::CommercialCae,
            self.playback_speed,
            self.playback_loop,
        );
        if !self.transient_playing {
            self.last_anim_instant = None;
            return battery;
        }
        let Some((t0, t1)) = self.transient_span() else {
            self.transient_playing = false;
            self.last_anim_instant = None;
            return battery;
        };
        let now = Instant::now();
        let dt = self
            .last_anim_instant
            .map(|prev| now.duration_since(prev).as_secs_f64().min(0.1))
            .unwrap_or(0.0);
        self.last_anim_instant = Some(now);
        // Animation time is decoupled from frame rate and solver step size: simulated seconds
        // advance at `(duration / base) * speed` per real second.
        let dur = t1 - t0;
        let rate = dur / TRANSIENT_PLAYBACK_BASE_S * self.playback_speed.clamp(0.01, 4.0) as f64;
        let mut t = self.transient_time_s.clamp(t0, t1) + dt * rate;
        if t >= t1 {
            if self.playback_loop {
                t = t0 + (t - t1).rem_euclid(dur);
            } else {
                t = t1;
                self.transient_playing = false;
            }
        }
        self.set_transient_time(t);
        true
    }

    pub fn sync_hidden_bodies_len(&mut self) {
        self.hidden_bodies.resize(self.scene_3d.bodies.len(), false);
    }

    pub fn push_undo_snapshot(&mut self) {
        if self.undo_stack.len() >= 25 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(self.scene_3d.clone());
        self.redo_stack.clear();
    }

    pub fn undo_3d(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.scene_3d.clone());
            self.scene_3d = prev;
            self.sync_hidden_bodies_len();
            self.start_3d_solver_async();
            self.status_toast = self
                .lang
                .pick("실행 취소(Undo) 적용", "Undid last 3D scene change")
                .into();
        }
    }

    pub fn redo_3d(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.scene_3d.clone());
            self.scene_3d = next;
            self.sync_hidden_bodies_len();
            self.start_3d_solver_async();
            self.status_toast = self
                .lang
                .pick("다시 실행(Redo) 적용", "Redid 3D scene change")
                .into();
        }
    }

    /// Requests a re-solve after inspector edits. Rapid successive edits (slider drags, typing) are
    /// coalesced into a single background solve once input settles, and the pre-edit scene is pushed
    /// onto the Undo stack exactly once per edit burst.
    pub fn request_solve_debounced(&mut self) {
        if self.pending_solve_at.is_none() {
            if let Some(prev) = self.last_solved_scene.take() {
                if self.undo_stack.len() >= 25 {
                    self.undo_stack.remove(0);
                }
                self.undo_stack.push(prev);
                self.redo_stack.clear();
            }
        }
        self.pending_solve_at = Some(Instant::now() + std::time::Duration::from_millis(280));
    }

    /// Fires a pending debounced solve once its deadline passed and no pointer button is held.
    /// Returns the remaining wait (for repaint scheduling) while still pending.
    pub fn tick_pending_solve(&mut self, pointer_down: bool) -> Option<std::time::Duration> {
        let due = self.pending_solve_at?;
        let now = Instant::now();
        if now >= due && !pointer_down {
            self.pending_solve_at = None;
            self.start_3d_solver_async();
            None
        } else {
            Some(
                due.saturating_duration_since(now)
                    .max(std::time::Duration::from_millis(30)),
            )
        }
    }

    /// Time until the next Kreate live-watch poll is due (`None` when live watch is off).
    pub fn kreate_watch_next_poll_in(&self) -> Option<std::time::Duration> {
        if !self.kreate_auto_watch {
            return None;
        }
        let period = std::time::Duration::from_millis(1500);
        Some(
            self.kreate_last_poll
                .map(|last| period.saturating_sub(last.elapsed()))
                .unwrap_or_default()
                .max(std::time::Duration::from_millis(50)),
        )
    }

    pub fn cancel_active_job(&mut self) {
        if let Some(ref job) = self.active_job {
            job.cancel_flag.store(true, Ordering::Relaxed);
            self.status_toast = self
                .lang
                .pick(
                    "해석 중단 요청 전송됨...",
                    "Cancelling active solver job...",
                )
                .into();
        }
    }

    fn apply_3d_solution(&mut self, sol: ThermalSolution3D) {
        self.transient_alpha = 0.0;
        if sol.transient_frames.len() >= 2 {
            self.transient_frame_idx = Some(sol.transient_frames.len() - 1);
            self.transient_time_s = sol.transient_frames.last().map_or(0.0, |f| f.time_s);
        } else {
            self.transient_frame_idx = None;
            self.transient_time_s = 0.0;
            self.transient_playing = false;
        }
        if !self.lock_color_range {
            self.manual_color_min = (sol.t_min_k - 273.15) as f32;
            self.manual_color_max = (sol.t_max_k - 273.15) as f32;
        }
        self.status_toast = if self.lang == Lang::Ko {
            sol.diagnosis_ko.clone()
        } else {
            sol.diagnosis_en.clone()
        };
        self.solution_3d = Some(Arc::new(sol));
        self.sync_hidden_bodies_len();
        self.mesh_dirty_gpu = true;
    }

    /// Synchronous 3D solve (used for MCP live bridge & headless showcase).
    pub fn run_3d_solver(&mut self) {
        self.pending_solve_at = None;
        self.last_solved_scene = Some(self.scene_3d.clone());
        match solve_thermal_3d(&self.scene_3d) {
            Ok(sol) => self.apply_3d_solution(sol),
            Err(e) => {
                self.status_toast = format!("3D 해석 오류: {e}");
            }
        }
    }

    /// Non-blocking background 3D FVM/CFD/Transient solver with live progress & cancel support.
    pub fn start_3d_solver_async(&mut self) {
        if let Some(ref prev) = self.active_job {
            prev.cancel_flag.store(true, Ordering::Relaxed);
        }
        self.pending_solve_at = None;
        let scene = self.scene_3d.clone();
        self.last_solved_scene = Some(scene.clone());
        let progress_pct = Arc::new(AtomicU8::new(2));
        let stage_text = Arc::new(Mutex::new("3D FVM 솔버 시작 중...".to_string()));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let p_cl = Arc::clone(&progress_pct);
        let s_cl = Arc::clone(&stage_text);
        let c_cl = Arc::clone(&cancel_flag);
        std::thread::spawn(move || {
            let res = solve_thermal_3d_with_progress(&scene, Some(c_cl.as_ref()), &|pct, msg| {
                p_cl.store(pct, Ordering::Relaxed);
                if let Ok(mut guard) = s_cl.lock() {
                    *guard = msg.to_string();
                }
            })
            .map(Box::new)
            .map_err(|e| e.to_string());
            let _ = tx.send(AsyncJobOutput::Thermal3D(res));
        });

        self.active_job = Some(ActiveAsyncJob {
            label_ko: "3D 열해석 실행 중".into(),
            label_en: "Solving 3D Thermal Field".into(),
            progress_pct,
            stage_text,
            cancel_flag,
            rx,
            started_at: Instant::now(),
        });
    }

    pub fn start_mesh_convergence_async(&mut self) {
        if let Some(ref prev) = self.active_job {
            prev.cancel_flag.store(true, Ordering::Relaxed);
        }
        let scene = self.scene_3d.clone();
        let progress_pct = Arc::new(AtomicU8::new(10));
        let stage_text = Arc::new(Mutex::new(
            "ASME V&V 20 격자 수렴성 (20/30/42) 계산 중...".to_string(),
        ));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let p_cl = Arc::clone(&progress_pct);
        std::thread::spawn(move || {
            let res = run_mesh_convergence_study(&scene, &[20, 30, 42]).map_err(|e| e.to_string());
            p_cl.store(100, Ordering::Relaxed);
            let _ = tx.send(AsyncJobOutput::MeshConvergence(res));
        });

        self.active_job = Some(ActiveAsyncJob {
            label_ko: "격자 수렴성 GCI 분석 중".into(),
            label_en: "Running Mesh GCI Study".into(),
            progress_pct,
            stage_text,
            cancel_flag,
            rx,
            started_at: Instant::now(),
        });
    }

    pub fn start_doe_matrix_async(&mut self) {
        if let Some(ref prev) = self.active_job {
            prev.cancel_flag.store(true, Ordering::Relaxed);
        }
        let scene = self.scene_3d.clone();
        let template = self.doe_template;
        let progress_pct = Arc::new(AtomicU8::new(12));
        let stage_text = Arc::new(Mutex::new(
            "병렬 DOE 파레토 매트릭스 실행 중...".to_string(),
        ));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let p_cl = Arc::clone(&progress_pct);
        std::thread::spawn(move || {
            let scenarios = build_doe_template_scenarios(&scene, template);
            let res = run_doe_matrix(&scene, template.label_en(), &scenarios, 22)
                .map_err(|e| e.to_string());
            p_cl.store(100, Ordering::Relaxed);
            let _ = tx.send(AsyncJobOutput::DoeMatrix(res));
        });

        self.active_job = Some(ActiveAsyncJob {
            label_ko: "다중 시나리오 DOE 병렬 해석 중".into(),
            label_en: "Running Parallel DOE Matrix".into(),
            progress_pct,
            stage_text,
            cancel_flag,
            rx,
            started_at: Instant::now(),
        });
    }

    pub fn start_rc_network_async(&mut self) {
        let Some(sol) = self.solution_3d.clone() else {
            return;
        };
        if let Some(ref prev) = self.active_job {
            prev.cancel_flag.store(true, Ordering::Relaxed);
        }
        let scene = self.scene_3d.clone();
        let progress_pct = Arc::new(AtomicU8::new(15));
        let stage_text = Arc::new(Mutex::new(
            "Foster/Cauer 4단 RC 열회로망 & SPICE 추출 중...".to_string(),
        ));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let p_cl = Arc::clone(&progress_pct);
        std::thread::spawn(move || {
            let res = extract_rc_thermal_network(&scene, Some(&sol), 4).map_err(|e| e.to_string());
            p_cl.store(100, Ordering::Relaxed);
            let _ = tx.send(AsyncJobOutput::RcNetwork(res));
        });

        self.active_job = Some(ActiveAsyncJob {
            label_ko: "Foster/Cauer RC 추출 중".into(),
            label_en: "Extracting Foster/Cauer RC".into(),
            progress_pct,
            stage_text,
            cancel_flag,
            rx,
            started_at: Instant::now(),
        });
    }

    pub fn start_vv_benchmarks_async(&mut self) {
        if let Some(ref prev) = self.active_job {
            prev.cancel_flag.store(true, Ordering::Relaxed);
        }
        let progress_pct = Arc::new(AtomicU8::new(15));
        let stage_text = Arc::new(Mutex::new(
            "NAFEMS / 해석해 V&V 4종 벤치마크 검증 중...".to_string(),
        ));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();

        let p_cl = Arc::clone(&progress_pct);
        std::thread::spawn(move || {
            let res = run_vv_benchmarks().map_err(|e| e.to_string());
            p_cl.store(100, Ordering::Relaxed);
            let _ = tx.send(AsyncJobOutput::VvBenchmarks(res));
        });

        self.active_job = Some(ActiveAsyncJob {
            label_ko: "NAFEMS V&V 4종 검증 중".into(),
            label_en: "Running NAFEMS V&V Suite".into(),
            progress_pct,
            stage_text,
            cancel_flag,
            rx,
            started_at: Instant::now(),
        });
    }

    /// Polls any background solver job; returns `true` while a job is running or just finished (so UI redraws).
    pub fn poll_async_job(&mut self) -> bool {
        let Some(ref job) = self.active_job else {
            return false;
        };
        match job.rx.try_recv() {
            Ok(out) => {
                let elapsed = job.started_at.elapsed().as_secs_f32();
                self.active_job = None;
                match out {
                    AsyncJobOutput::Thermal3D(Ok(sol)) => {
                        self.apply_3d_solution(*sol);
                    }
                    AsyncJobOutput::Thermal3D(Err(e)) => {
                        self.status_toast = format!("3D 해석: {e}");
                    }
                    AsyncJobOutput::MeshConvergence(Ok(study)) => {
                        self.status_toast = format!(
                            "[GCI {elapsed:.1}s] {}",
                            self.lang.pick(&study.summary_ko, &study.summary_en)
                        );
                        self.convergence_study = Some(study);
                    }
                    AsyncJobOutput::MeshConvergence(Err(e)) => {
                        self.status_toast = format!("격자 수렴성 오류: {e}");
                    }
                    AsyncJobOutput::DoeMatrix(Ok(res)) => {
                        self.status_toast = format!(
                            "[DOE {elapsed:.1}s] {}",
                            self.lang.pick(&res.summary_ko, &res.summary_en)
                        );
                        self.doe_result = Some(res);
                    }
                    AsyncJobOutput::DoeMatrix(Err(e)) => {
                        self.status_toast = format!("DOE 오류: {e}");
                    }
                    AsyncJobOutput::RcNetwork(Ok(rc)) => {
                        self.status_toast = format!(
                            "[RC {elapsed:.1}s] {}",
                            self.lang.pick(&rc.summary_ko, &rc.summary_en)
                        );
                        self.rc_network = Some(rc);
                    }
                    AsyncJobOutput::RcNetwork(Err(e)) => {
                        self.status_toast = format!("RC 추출 오류: {e}");
                    }
                    AsyncJobOutput::VvBenchmarks(Ok(suite)) => {
                        self.status_toast = format!(
                            "[V&V {elapsed:.1}s] {}",
                            self.lang.pick(&suite.summary_ko, &suite.summary_en)
                        );
                        self.vv_benchmarks = Some(suite);
                    }
                    AsyncJobOutput::VvBenchmarks(Err(e)) => {
                        self.status_toast = format!("V&V 오류: {e}");
                    }
                }
                true
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.active_job = None;
                true
            }
        }
    }

    /// Triggers a silent startup update check if enabled and interval has elapsed.
    pub fn maybe_start_startup_update_check(&mut self) {
        if self.update_settings.should_auto_check(now_unix_secs()) {
            self.start_update_check_async(false);
        }
    }

    /// Starts a background thread to check GitHub Releases for a newer version.
    pub fn start_update_check_async(&mut self, manual: bool) {
        if matches!(
            self.update_status,
            UpdateUiStatus::Checking | UpdateUiStatus::Downloading
        ) {
            return;
        }
        let settings = self.update_settings.clone();
        let (tx, rx) = mpsc::channel();
        self.update_status = UpdateUiStatus::Checking;
        self.update_rx = Some(rx);
        std::thread::spawn(move || {
            let result = check_for_updates(&settings)
                .map(Box::new)
                .map_err(|e| e.to_string());
            let _ = tx.send(UpdateUiEvent::CheckDone { manual, result });
        });
    }

    /// Downloads, verifies SHA-256, and atomically installs the latest desktop update
    /// (or launches the APK download intent on Android).
    pub fn start_update_install_async(&mut self) {
        if matches!(self.update_status, UpdateUiStatus::Downloading) {
            return;
        }
        let Some(ref chk) = self.update_check_result else {
            return;
        };
        let release = chk.latest.clone();
        if !TargetPlatform::current().supports_in_place_update() {
            let url = release
                .asset
                .as_ref()
                .map(|a| a.download_url.as_str())
                .unwrap_or(release.html_url.as_str());
            match open_url_in_browser(url) {
                Ok(()) => {
                    self.status_toast = self
                        .lang
                        .pick(
                            "브라우저에서 Android APK 다운로드를 열었습니다.",
                            "Opened Android APK download in browser.",
                        )
                        .to_string();
                }
                Err(e) => {
                    self.update_status = UpdateUiStatus::Error(e.to_string());
                }
            }
            return;
        }

        let total_bytes = release.asset.as_ref().map(|a| a.size).unwrap_or(0);
        let progress = UpdateProgress::new(total_bytes);
        let p_worker = progress.clone();
        let (tx, rx) = mpsc::channel();
        self.update_status = UpdateUiStatus::Downloading;
        self.update_progress = Some(progress);
        self.update_rx = Some(rx);

        std::thread::spawn(move || {
            let res =
                download_and_apply_update(&release, Some(&p_worker)).map_err(|e| e.to_string());
            let _ = tx.send(UpdateUiEvent::InstallDone(res));
        });
    }

    /// Polls background update check / download tasks. Returns `true` while active or just finished.
    pub fn poll_update_events(&mut self) -> bool {
        let Some(ref rx) = self.update_rx else {
            return false;
        };
        match rx.try_recv() {
            Ok(ev) => {
                self.update_rx = None;
                match ev {
                    UpdateUiEvent::CheckDone { manual, result } => match result {
                        Ok(chk) => {
                            self.update_settings.last_checked_unix = chk.checked_at_unix;
                            let _ = save_settings(&self.update_settings);
                            if chk.update_available {
                                self.update_status = UpdateUiStatus::Available;
                                if !chk.skipped || manual {
                                    self.status_toast = format!(
                                        "{} {} -> {} ({})",
                                        self.lang.pick("새 버전 출시:", "Update available:"),
                                        chk.current_version,
                                        chk.latest.tag_name,
                                        self.lang.pick(
                                            "상단 버전 버튼에서 원클릭 업데이트",
                                            "Click top version pill to update"
                                        )
                                    );
                                }
                            } else {
                                self.update_status = UpdateUiStatus::UpToDate;
                                if manual {
                                    self.status_toast = format!(
                                        "{} (v{})",
                                        self.lang.pick(
                                            "최신 버전을 사용 중입니다",
                                            "You are up to date"
                                        ),
                                        chk.current_version
                                    );
                                }
                            }
                            self.update_check_result = Some(*chk);
                        }
                        Err(e) => {
                            if manual {
                                self.update_status = UpdateUiStatus::Error(e.clone());
                                self.status_toast = format!("업데이트 확인 오류: {e}");
                            } else {
                                // Silent startup failure (e.g. offline) — stay unobtrusive
                                self.update_status = UpdateUiStatus::Idle;
                            }
                        }
                    },
                    UpdateUiEvent::InstallDone(res) => {
                        self.update_progress = None;
                        match res {
                            Ok(report) => {
                                self.status_toast = self
                                    .lang
                                    .pick(&report.summary_ko, &report.summary_en)
                                    .to_string();
                                self.update_apply_report = Some(report);
                                self.update_status = UpdateUiStatus::Installed;
                            }
                            Err(e) => {
                                self.status_toast = format!("업데이트 설치 오류: {e}");
                                self.update_status = UpdateUiStatus::Error(e);
                            }
                        }
                    }
                }
                true
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.update_rx = None;
                self.update_progress = None;
                if matches!(
                    self.update_status,
                    UpdateUiStatus::Checking | UpdateUiStatus::Downloading
                ) {
                    self.update_status = UpdateUiStatus::Idle;
                }
                true
            }
        }
    }

    /// Native "Save project" dialog → `.kthermo` (atomic write via `save_project`).
    #[cfg(not(target_os = "android"))]
    pub fn save_project_dialog(&mut self) {
        let default_name = {
            let t: String = self
                .scene_3d
                .title
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            if t.trim_matches('_').is_empty() {
                "project.kthermo".to_string()
            } else {
                format!("{t}.kthermo")
            }
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("KThermo Project", &["kthermo", "json"])
            .save_file()
        {
            match save_project(&path, &self.to_project()) {
                Ok(()) => {
                    self.status_toast = format!("프로젝트 저장 완료: {}", path.display());
                }
                Err(e) => {
                    self.status_toast = format!("프로젝트 저장 오류: {e}");
                }
            }
        }
    }

    /// Native "Open project" dialog for `.kthermo` / `.json` workspaces.
    #[cfg(not(target_os = "android"))]
    pub fn open_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("KThermo Project", &["kthermo", "json"])
            .pick_file()
        {
            match load_project(&path) {
                Ok(proj) => {
                    let nm = proj.name.clone();
                    self.push_undo_snapshot();
                    self.load_from_project(proj);
                    self.status_toast = format!("프로젝트 불러오기 완료: {nm}");
                }
                Err(e) => {
                    self.status_toast = format!("프로젝트 열기 오류: {e}");
                }
            }
        }
    }

    pub fn handle_dropped_file(&mut self, path: &std::path::Path) {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "step" | "stp" | "iges" | "igs" | "stl" | "obj" => {
                self.push_undo_snapshot();
                self.load_mesh_file(path);
                self.tab = WorkspaceTab::Thermal3D;
                self.sidebar_3d_tab = Sidebar3DTab::Geometry;
            }
            #[cfg(not(target_os = "android"))]
            "kthermo" | "json" => match load_project(path) {
                Ok(proj) => {
                    self.push_undo_snapshot();
                    self.load_from_project(proj);
                    self.status_toast = format!("프로젝트 로드 완료: {}", path.display());
                }
                Err(e) => {
                    self.status_toast = format!("프로젝트 열기 실패: {e}");
                }
            },
            _ => {
                self.status_toast = format!(
                    "지원하지 않는 파일 형식입니다 (.step/.iges/.stl/.obj/.kthermo 지원): {}",
                    path.display()
                );
            }
        }
    }

    pub fn run_cycle_solver(&mut self) {
        match solve_cycle(&self.cycle_cfg) {
            Ok(res) => {
                self.status_toast = if self.lang == Lang::Ko {
                    res.summary_ko.clone()
                } else {
                    res.summary_en.clone()
                };
                self.cycle_result = Some(res);
                self.sweep_result = sweep_cycle_parameter(&self.cycle_cfg, self.sweep_param, 11);
            }
            Err(e) => {
                self.status_toast = format!("사이클 해석 오류: {e}");
            }
        }
    }

    pub fn refresh_kreate(&mut self) {
        self.kreate_endpoint = discover_kreate();
        if let Some(ref ep) = self.kreate_endpoint {
            match fetch_kreate_snapshot(ep) {
                Ok(snap) => {
                    self.kreate_last_fingerprint = Some(snap.fingerprint);
                    for o in &snap.objects {
                        self.kreate_assignments
                            .entry(o.name.clone())
                            .or_insert_with(|| {
                                let low = o.name.to_ascii_lowercase();
                                let q = if low.contains("die")
                                    || low.contains("chip")
                                    || low.contains("heater")
                                {
                                    45.0
                                } else if low.contains("cell") {
                                    if low.contains("hotspot") {
                                        24.0
                                    } else {
                                        10.0
                                    }
                                } else {
                                    0.0
                                };
                                let fixed_c =
                                    if low.contains("coldplate") || low.contains("cold_plate") {
                                        Some(22.0)
                                    } else {
                                        None
                                    };
                                KreateThermalAssignment {
                                    material: infer_material_from_name(&o.name)
                                        .unwrap_or(SolidMaterialId::Aluminum6063),
                                    heat_power_w: q,
                                    fixed_temperature_c: fixed_c,
                                }
                            });
                    }
                    self.status_toast = format!(
                        "Kreate 연결됨 (포트 {}, 메쉬 {}개 감지)",
                        ep.port,
                        snap.objects.len()
                    );
                    self.kreate_objects = snap.objects;
                }
                Err(e) => {
                    self.status_toast = format!("Kreate 조회 실패: {e}");
                }
            }
        } else {
            self.kreate_objects.clear();
            self.kreate_contacts.clear();
            self.status_toast = self
                .lang
                .pick(
                    "실행 중인 Kreate가 감지되지 않았습니다. Kreate 실행 후 [다시 검색]을 누르거나 .obj/.stl/.glb 파일로 연동하세요.",
                    "No running Kreate detected. Launch Kreate and click Rescan, or exchange .obj/.stl/.glb files.",
                )
                .into();
        }
    }

    pub fn detect_kreate_contacts_now(&mut self, only_selected: bool) {
        self.kreate_endpoint = discover_kreate();
        let Some(ep) = self.kreate_endpoint.clone() else {
            self.status_toast = "Kreate가 실행 중이지 않습니다.".into();
            return;
        };
        match detect_kreate_contacts(&ep, 0.001, only_selected) {
            Ok(pairs) => {
                let n_touch = pairs
                    .iter()
                    .filter(|p| p.contact_kind == "touching")
                    .count();
                let n_cross = pairs.len().saturating_sub(n_touch);
                self.scene_3d.contact_interfaces =
                    contacts_to_thermal_interfaces(&pairs, self.kreate_contact_tim_r_mm2 * 1e-6);
                self.kreate_contacts = pairs;
                self.status_toast = format!(
                    "Kreate 접촉/간섭 자동감지 완료: 접촉쌍 {n_touch}개(TIM R''_c={:.0} mm²·K/W 적용), 간섭 {n_cross}건",
                    self.kreate_contact_tim_r_mm2
                );
            }
            Err(e) => self.status_toast = format!("접촉 감지 실패: {e}"),
        }
    }

    pub fn pull_from_kreate_and_solve(&mut self, only_selected: bool) {
        self.kreate_endpoint = discover_kreate();
        let Some(ep) = self.kreate_endpoint.clone() else {
            self.status_toast = self
                .lang
                .pick(
                    "Kreate가 실행 중이지 않습니다 (~/.config/kreate/bridge.json 없음)",
                    "Kreate is not running (bridge.json not found)",
                )
                .into();
            return;
        };
        if let Ok(snap) = fetch_kreate_snapshot(&ep) {
            self.kreate_last_fingerprint = Some(snap.fingerprint);
            self.kreate_objects = snap.objects;
        }
        match pull_bodies_with_assignments(
            &ep,
            only_selected,
            SolidMaterialId::Aluminum6063,
            &self.kreate_assignments,
        ) {
            Ok(bodies) => {
                let contacts =
                    detect_kreate_contacts(&ep, 0.001, only_selected).unwrap_or_default();
                let ifaces =
                    contacts_to_thermal_interfaces(&contacts, self.kreate_contact_tim_r_mm2 * 1e-6);
                self.kreate_contacts = contacts;
                self.scene_3d.title = "Kreate Live CAD".into();
                self.scene_3d.bodies = bodies;
                self.scene_3d.contact_interfaces = ifaces;
                let (mn, mx) = self.scene_3d.bounds();
                self.camera.fit_bounds(mn, mx);
                self.run_3d_solver();
                if self.kreate_auto_push_colors {
                    if let Some(ref sol) = self.solution_3d {
                        let pairs: Vec<(String, f64)> = sol
                            .body_summaries
                            .iter()
                            .map(|b| (b.name.clone(), b.t_max_k))
                            .collect();
                        let _ = push_thermal_colors_to_kreate(
                            &ep,
                            &pairs,
                            sol.t_min_k,
                            sol.t_max_k,
                            self.colormap,
                        );
                    }
                }
                self.tab = WorkspaceTab::Thermal3D;
            }
            Err(e) => {
                self.status_toast = e;
            }
        }
    }

    /// Live Auto-Sync Watcher: polls Kreate every 1.5s when enabled and automatically re-solves
    /// whenever the user modifies, scales, or moves CAD parts inside Kreate!
    pub fn tick_kreate_live_watch(&mut self) -> bool {
        if !self.kreate_auto_watch {
            return false;
        }
        let now = Instant::now();
        if let Some(last) = self.kreate_last_poll {
            if now.duration_since(last).as_millis() < 1500 {
                return true;
            }
        }
        self.kreate_last_poll = Some(now);
        let ep = match self.kreate_endpoint.clone().or_else(discover_kreate) {
            Some(ep) => {
                self.kreate_endpoint = Some(ep.clone());
                ep
            }
            None => return true,
        };
        if let Ok(snap) = fetch_kreate_snapshot(&ep) {
            let changed = self
                .kreate_last_fingerprint
                .is_some_and(|prev| prev != snap.fingerprint);
            self.kreate_last_fingerprint = Some(snap.fingerprint);
            self.kreate_objects = snap.objects;
            if changed {
                self.pull_from_kreate_and_solve(false);
            }
        }
        true
    }

    pub fn update_eos(&mut self) {
        let p = (self.eos_p_bar * 1e5).max(100.0);
        let t = (self.eos_t_c + 273.15).max(15.0);
        let res = match self.eos_pair {
            FlashPairUi::PT => state_pt(self.eos_fluid, p, t),
            FlashPairUi::PH => state_ph(self.eos_fluid, p, self.eos_h_kj * 1e3),
            FlashPairUi::PS => state_ps(self.eos_fluid, p, self.eos_s_kj * 1e3),
            FlashPairUi::PX => state_px(self.eos_fluid, p, self.eos_quality),
            FlashPairUi::TX => state_tx(self.eos_fluid, t, self.eos_quality),
        };
        match res {
            Ok(st) => self.eos_state = Some(st),
            Err(e) => {
                // Do not silently keep showing the previous (now mismatching) state
                self.eos_state = None;
                self.status_toast = format!(
                    "{} {e}",
                    self.lang.pick("상태량 계산 오류:", "Property flash error:")
                );
            }
        }
    }
}

pub fn install_korean_fonts_and_theme(ctx: &egui::Context) {
    const PRETENDARD: &[u8] = include_bytes!("../../../assets/fonts/Pretendard-Regular.subset.ttf");
    const PLEX_MONO: &[u8] = include_bytes!("../../../assets/fonts/IBMPlexMono-Regular.ttf");

    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "Pretendard".into(),
        std::sync::Arc::new(egui::FontData::from_static(PRETENDARD)),
    );
    fonts.font_data.insert(
        "PlexMono".into(),
        std::sync::Arc::new(egui::FontData::from_static(PLEX_MONO)),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, "Pretendard".into());
    let mono = fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default();
    mono.insert(0, "PlexMono".into());
    mono.insert(1, "Pretendard".into());
    ctx.set_fonts(fonts);

    crate::theme::apply_theme(ctx);
}

pub fn draw_app_ui(
    root_ui: &mut egui::Ui,
    state: &mut AppState,
    viewport_tex: Option<egui::TextureId>,
    scalar_range: (f32, f32),
) -> Option<(u32, u32)> {
    let ctx = root_ui.ctx().clone();
    sync_ui_prefs(&ctx, state);
    let screen_rect = ctx.content_rect();
    let is_mobile =
        screen_rect.width() < 860.0 || cfg!(target_os = "android") || state.mobile_ui_preview;
    let is_portrait = screen_rect.height() >= screen_rect.width();
    let is_compact = is_mobile;
    let insets = crate::android_bridge::safe_area_insets();

    // Adapt touch ergonomics dynamically for mobile vs desktop
    {
        let cur_style = ctx.style_of(egui::Theme::Dark);
        let want_interact_y = if is_mobile { 32.0 } else { 18.0 };
        if (cur_style.spacing.interact_size.y - want_interact_y).abs() > 0.5 {
            let mut style = (*cur_style).clone();
            if is_mobile {
                style.spacing.interact_size = Vec2::new(40.0, 32.0);
                style.spacing.button_padding = Vec2::new(10.0, 7.0);
                style.spacing.item_spacing = Vec2::new(7.0, 7.0);
                style.spacing.slider_rail_height = 8.0;
            } else {
                style.spacing.interact_size = Vec2::new(40.0, 18.0);
                style.spacing.button_padding = Vec2::new(10.0, 5.0);
                style.spacing.item_spacing = Vec2::new(8.0, 6.0);
                style.spacing.slider_rail_height = 6.0;
            }
            ctx.set_style_of(egui::Theme::Dark, style);
        }
    }

    // v0.8.0: OS File Drag-and-Drop (.step/.iges/.stl/.obj/.kthermo)
    let dropped_paths: Vec<PathBuf> = ctx.input(|i| {
        i.raw
            .dropped_files
            .iter()
            .filter_map(|f| f.path.clone())
            .collect()
    });
    for path in dropped_paths {
        state.handle_dropped_file(&path);
    }

    // Global Keyboard Shortcuts (ignored while typing in a text field)
    if !ctx.egui_wants_keyboard_input() {
        handle_global_shortcuts(&ctx, state);
    }

    // Helper closure for the Auto-Update pill label & colors (shared by Mobile & Desktop top bars)
    let update_pill_spec = |state: &AppState| -> (String, Color32, Color32) {
        match &state.update_status {
            UpdateUiStatus::Checking => (
                state.lang.pick("확인중...", "Checking...").to_string(),
                Color32::from_rgb(30, 58, 95),
                theme::INFO,
            ),
            UpdateUiStatus::Available => {
                let tag = state
                    .update_check_result
                    .as_ref()
                    .map(|c| c.latest.tag_name.as_str())
                    .unwrap_or("NEW");
                (
                    format!("▲ {tag}"),
                    Color32::from_rgb(16, 110, 68),
                    Color32::from_rgb(236, 253, 245),
                )
            }
            UpdateUiStatus::Downloading => {
                let pct = state
                    .update_progress
                    .as_ref()
                    .map(|p| p.progress_pct.load(Ordering::Relaxed))
                    .unwrap_or(0);
                (
                    format!("{} {pct}%", state.lang.pick("업데이트", "Updating")),
                    Color32::from_rgb(24, 78, 128),
                    theme::ACCENT_SOFT,
                )
            }
            UpdateUiStatus::Installed => (
                state.lang.pick("● 재시작", "● Restart").to_string(),
                Color32::from_rgb(180, 83, 9),
                Color32::from_rgb(254, 243, 199),
            ),
            UpdateUiStatus::UpToDate | UpdateUiStatus::Idle | UpdateUiStatus::Error(_) => (
                format!("v{CURRENT_VERSION}"),
                Color32::from_rgb(30, 39, 56),
                theme::TEXT_MUTED,
            ),
        }
    };

    // --- Top Bar (Clean single-row Mobile App Bar vs Full Desktop Header) ---
    if is_mobile {
        egui::Panel::top("kthermo_mobile_top_bar")
            .exact_size(48.0 + insets.top)
            .show(root_ui, |ui| {
                if insets.top > 0.5 {
                    ui.add_space(insets.top);
                }
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("🔥 KThermo")
                            .size(16.5)
                            .strong()
                            .color(theme::BRAND),
                    );
                    let mode_lbl = if state.ux_level == UxLevel::Beginner {
                        state.lang.pick("초보", "Easy")
                    } else {
                        state.lang.pick("전문", "Pro")
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(mode_lbl)
                                    .size(11.0)
                                    .strong()
                                    .color(theme::ACCENT_SOFT),
                            )
                            .fill(Color32::from_rgb(28, 44, 68)),
                        )
                        .clicked()
                    {
                        state.ux_level = match state.ux_level {
                            UxLevel::Beginner => UxLevel::Expert,
                            UxLevel::Expert => UxLevel::Beginner,
                        };
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Mobile Quick Menu button
                        let menu_active = state.mobile_menu_open;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(if menu_active {
                                        state.lang.pick("× 닫기", "× Close")
                                    } else {
                                        state.lang.pick("메뉴", "Menu")
                                    })
                                    .size(12.0)
                                    .strong()
                                    .color(Color32::WHITE),
                                )
                                .fill(if menu_active {
                                    theme::ACCENT
                                } else {
                                    Color32::from_rgb(34, 43, 62)
                                }),
                            )
                            .clicked()
                        {
                            state.mobile_menu_open = !state.mobile_menu_open;
                        }

                        // Compact Update / Version Pill
                        let (upd_label, upd_bg, upd_fg) = update_pill_spec(state);
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(upd_label).size(11.0).strong().color(upd_fg),
                                )
                                .fill(upd_bg),
                            )
                            .clicked()
                        {
                            state.mobile_menu_open = false;
                            state.update_modal_open = true;
                            if matches!(state.update_status, UpdateUiStatus::Idle) {
                                state.start_update_check_async(true);
                            }
                        }

                        // Quick Undo button on mobile top bar when history exists
                        if !state.undo_stack.is_empty()
                            && ui
                                .button(RichText::new(state.lang.pick("취소", "Undo")).size(11.5))
                                .clicked()
                        {
                            state.undo_3d();
                        }
                    });
                });
            });
    } else {
        let wide = screen_rect.width() >= 1280.0;
        egui::Panel::top("kthermo_top_bar")
            .exact_size(44.0)
            .frame(
                egui::Frame::NONE
                    .fill(crate::theme::BG_BAR)
                    .stroke(Stroke::new(1.0, crate::theme::BORDER))
                    .inner_margin(egui::Margin::symmetric(10, 0)),
            )
            .show(root_ui, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new("🔥 KThermo")
                            .size(17.0)
                            .strong()
                            .color(crate::theme::BRAND),
                    );
                    ui.add_space(6.0);

                    // Main Workspace Tabs (full labels on wide windows, compact labels otherwise)
                    for (i, t) in [
                        WorkspaceTab::Thermal3D,
                        WorkspaceTab::Cycles,
                        WorkspaceTab::PropsAndHx,
                        WorkspaceTab::CommercialCae,
                        WorkspaceTab::KreateMcp,
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let lbl = if wide {
                            t.label(state.lang)
                        } else {
                            t.short_label(state.lang)
                        };
                        if crate::theme::tab_button(ui, state.tab == t, lbl)
                            .on_hover_text(format!("{}  (Ctrl+{})", t.label(state.lang), i + 1))
                            .clicked()
                        {
                            state.tab = t;
                        }
                    }

                    ui.separator();

                    // Beginner <-> Expert segmented toggle
                    let is_beg = state.ux_level == UxLevel::Beginner;
                    if ui
                        .selectable_label(
                            is_beg,
                            if wide {
                                state.lang.pick("🌱 초보자", "🌱 Beginner")
                            } else {
                                "🌱"
                            },
                        )
                        .on_hover_text(state.lang.pick(
                            "초보자 가이드 모드 — 직관적인 슬라이더와 자동 추천 중심으로 쉽게 조작합니다",
                            "Beginner mode — guided presets, intuitive cooling selectors, plain-language diagnostics",
                        ))
                        .clicked()
                    {
                        state.ux_level = UxLevel::Beginner;
                    }
                    if ui
                        .selectable_label(
                            !is_beg,
                            if wide {
                                state.lang.pick("🔬 전문가", "🔬 Expert")
                            } else {
                                "🔬"
                            },
                        )
                        .on_hover_text(state.lang.pick(
                            "전문가 상세 모드 — 격자 해상도, 비선형 T⁴ 복사, 과도해석(Crank-Nicolson), 부품별 경계조건 및 엑서지 파괴량을 직접 제어합니다",
                            "Expert mode — mesh resolution, T^4 radiation, Crank-Nicolson transient steps, and exergy audit",
                        ))
                        .clicked()
                    {
                        state.ux_level = UxLevel::Expert;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Auto-Update version / status pill
                        let (upd_label, upd_bg, upd_fg) = update_pill_spec(state);
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(upd_label).size(11.0).strong().color(upd_fg),
                                )
                                .fill(upd_bg)
                                .corner_radius(egui::CornerRadius::same(crate::theme::RADIUS_LG))
                                .small(),
                            )
                            .on_hover_text(state.lang.pick(
                                "KThermo 자동 업데이트 확인 및 설정",
                                "Check for KThermo updates & auto-update settings",
                            ))
                            .clicked()
                        {
                            state.update_modal_open = true;
                            if matches!(state.update_status, UpdateUiStatus::Idle) {
                                state.start_update_check_async(true);
                            }
                        }

                        // View / settings menu (language, UI scale, layout, help)
                        ui.menu_button(state.lang.pick("⚙ 보기", "⚙ View"), |ui| {
                            if ui
                                .button(match state.lang {
                                    Lang::Ko => "🌐 English",
                                    Lang::En => "🌐 한국어",
                                })
                                .clicked()
                            {
                                state.lang = match state.lang {
                                    Lang::Ko => Lang::En,
                                    Lang::En => Lang::Ko,
                                };
                                ui.close();
                            }
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label(state.lang.pick("UI 배율", "UI scale"));
                                if ui.small_button("−").clicked() {
                                    state.ui_scale = (state.ui_scale - 0.1).max(0.8);
                                    ctx.set_zoom_factor(state.ui_scale);
                                }
                                ui.monospace(format!("{:.0}%", state.ui_scale * 100.0));
                                if ui.small_button("+").clicked() {
                                    state.ui_scale = (state.ui_scale + 0.1).min(1.6);
                                    ctx.set_zoom_factor(state.ui_scale);
                                }
                                if ui.small_button("100%").clicked() {
                                    state.ui_scale = 1.0;
                                    ctx.set_zoom_factor(1.0);
                                }
                            });
                            ui.separator();
                            if ui
                                .add(
                                    egui::Button::new(
                                        state.lang.pick("◧ 좌측 설정 패널", "◧ Inspector panel"),
                                    )
                                    .selected(state.show_inspector)
                                    .shortcut_text("Ctrl+B"),
                                )
                                .clicked()
                            {
                                state.show_inspector = !state.show_inspector;
                                ui.close();
                            }
                            if ui
                                .button(state.lang.pick(
                                    "📱 모바일 터치 레이아웃 미리보기",
                                    "📱 Mobile touch layout preview",
                                ))
                                .on_hover_text(state.lang.pick(
                                    "하단 탭바·바텀시트·터치 HUD 레이아웃으로 전환 (메뉴에서 데스크톱 복귀)",
                                    "Switch to Bottom Nav / Bottom Sheet / Touch HUD layout",
                                ))
                                .clicked()
                            {
                                state.mobile_ui_preview = true;
                                state.mobile_sheet_snap = MobileSheetSnap::Collapsed;
                                ui.close();
                            }
                            ui.separator();
                            if ui
                                .add(
                                    egui::Button::new(
                                        state.lang.pick("⌨ 단축키 도움말", "⌨ Keyboard shortcuts"),
                                    )
                                    .shortcut_text("F1"),
                                )
                                .clicked()
                            {
                                state.show_shortcuts_help = true;
                                ui.close();
                            }
                        });

                        #[cfg(not(target_os = "android"))]
                        ui.menu_button(state.lang.pick("📁 파일", "📁 File"), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(state.lang.pick("📂 프로젝트 열기…", "📂 Open project…"))
                                        .shortcut_text("Ctrl+O"),
                                )
                                .clicked()
                            {
                                ui.close();
                                state.open_project_dialog();
                            }
                            if ui
                                .add(
                                    egui::Button::new(state.lang.pick("💾 프로젝트 저장…", "💾 Save project…"))
                                        .shortcut_text("Ctrl+S"),
                                )
                                .on_hover_text(state.lang.pick(
                                    "현재 3D 열해석·사이클·습공기·Kreate 부품 설정 전체를 .kthermo 프로젝트 파일로 저장",
                                    "Save the whole workspace to a .kthermo project file",
                                ))
                                .clicked()
                            {
                                ui.close();
                                state.save_project_dialog();
                            }
                            ui.separator();
                            if ui
                                .button(state.lang.pick(
                                    "📐 CAD 가져오기 (STEP/IGES/STL/OBJ)…",
                                    "📐 Import CAD (STEP/IGES/STL/OBJ)…",
                                ))
                                .clicked()
                            {
                                ui.close();
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("CAD", &["step", "stp", "iges", "igs", "stl", "obj"])
                                    .pick_file()
                                {
                                    state.handle_dropped_file(&path);
                                }
                            }
                        });

                        // Undo / Redo
                        if ui
                            .add_enabled(
                                !state.redo_stack.is_empty(),
                                egui::Button::new(state.lang.pick("재실행", "Redo")).small(),
                            )
                            .on_hover_text(state.lang.pick("다시 실행 (Ctrl+Y)", "Redo (Ctrl+Y)"))
                            .clicked()
                        {
                            state.redo_3d();
                        }
                        if ui
                            .add_enabled(
                                !state.undo_stack.is_empty(),
                                egui::Button::new(state.lang.pick("취소", "Undo")).small(),
                            )
                            .on_hover_text(state.lang.pick("실행 취소 (Ctrl+Z)", "Undo (Ctrl+Z)"))
                            .clicked()
                        {
                            state.undo_3d();
                        }

                        let kreate_col = if state.kreate_endpoint.is_some() {
                            crate::theme::SUCCESS
                        } else {
                            crate::theme::TEXT_MUTED
                        };
                        let kreate_txt = if let Some(ref ep) = state.kreate_endpoint {
                            format!("● Kreate :{}", ep.port)
                        } else {
                            state
                                .lang
                                .pick("○ Kreate 대기", "○ Kreate Idle")
                                .to_string()
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(kreate_txt).size(11.5).color(kreate_col),
                                )
                                .small(),
                            )
                            .on_hover_text(state.lang.pick(
                                "실행 중인 Kreate 3D CAD 재검색 후 연동 탭으로 이동",
                                "Rescan running Kreate CAD and open the link tab",
                            ))
                            .clicked()
                        {
                            state.refresh_kreate();
                            state.tab = WorkspaceTab::KreateMcp;
                        }
                    });
                });
            });
    }

    // --- Bottom Bar: Native 4-Tab Mobile Navigation Bar vs Desktop Status Bar ---
    if is_mobile {
        egui::Panel::bottom("kthermo_mobile_nav")
            .exact_size(58.0 + insets.bottom)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(15, 20, 31))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(36, 46, 66)))
                    .inner_margin(egui::Margin {
                        left: 6,
                        right: 6,
                        top: 5,
                        bottom: 5 + insets.bottom.round() as i8,
                    }),
            )
            .show(root_ui, |ui| {
                ui.columns(5, |cols| {
                    let tabs = [
                        (WorkspaceTab::Thermal3D, "3D"),
                        (WorkspaceTab::Cycles, "T-s"),
                        (WorkspaceTab::PropsAndHx, "HX"),
                        (WorkspaceTab::CommercialCae, "CAE"),
                        (WorkspaceTab::KreateMcp, "CAD"),
                    ];
                    for (i, (t, badge)) in tabs.into_iter().enumerate() {
                        let selected = state.tab == t;
                        cols[i].vertical_centered(|ui| {
                            let bg = if selected {
                                Color32::from_rgb(28, 72, 126)
                            } else {
                                Color32::TRANSPARENT
                            };
                            let fg = if selected {
                                Color32::WHITE
                            } else {
                                theme::TEXT_MUTED
                            };
                            let accent = if selected {
                                theme::ACCENT_BRIGHT
                            } else {
                                theme::TEXT_FAINT
                            };
                            let btn = egui::Button::new(
                                RichText::new(format!("{}\n{}", badge, t.short_label(state.lang)))
                                    .size(10.5)
                                    .strong()
                                    .color(fg),
                            )
                            .fill(bg)
                            .stroke(if selected {
                                Stroke::new(1.0, accent)
                            } else {
                                Stroke::NONE
                            })
                            .corner_radius(8.0)
                            .min_size(Vec2::new(ui.available_width() - 3.0, 44.0));
                            if ui.add(btn).clicked() {
                                state.tab = t;
                                state.mobile_menu_open = false;
                            }
                        });
                    }
                });
            });
    } else {
        egui::Panel::bottom("kthermo_status_bar")
            .exact_size(26.0)
            .frame(
                egui::Frame::NONE
                    .fill(crate::theme::BG_BAR)
                    .stroke(Stroke::new(1.0, crate::theme::BORDER))
                    .inner_margin(egui::Margin::symmetric(10, 0)),
            )
            .show(root_ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let col = crate::theme::status_color(&state.status_toast);
                    ui.label(RichText::new("●").size(10.0).color(col));
                    // Right-aligned live telemetry first so the status text gets the remaining width
                    let right_w = 430.0_f32.min(ui.available_width() * 0.55);
                    let text_w = (ui.available_width() - right_w).max(80.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(text_w, 20.0),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&state.status_toast).size(12.0).color(col),
                                )
                                .truncate(),
                            );
                        },
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(state.lang.pick("⌨ 단축키 F1", "⌨ Shortcuts F1"))
                                        .size(11.0)
                                        .color(crate::theme::TEXT_MUTED),
                                )
                                .frame(false),
                            )
                            .clicked()
                        {
                            state.show_shortcuts_help = !state.show_shortcuts_help;
                        }
                        if let Some(port) = state.local_bridge_port {
                            ui.label(
                                RichText::new(format!("MCP :{port}"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(96, 185, 255)),
                            )
                            .on_hover_text(state.lang.pick(
                                "AI 에이전트용 로컬 MCP Live GUI 브리지 포트",
                                "Local MCP Live-GUI bridge port for AI agents",
                            ));
                            ui.separator();
                        }
                        if let Some(ref job) = state.active_job {
                            let pct = job.progress_pct.load(Ordering::Relaxed);
                            ui.add(
                                egui::ProgressBar::new(pct as f32 / 100.0)
                                    .desired_width(110.0)
                                    .desired_height(12.0)
                                    .fill(crate::theme::ACCENT)
                                    .text(RichText::new(format!("{pct}%")).size(10.0)),
                            );
                            ui.label(
                                RichText::new(state.lang.pick(&job.label_ko, &job.label_en))
                                    .size(11.0)
                                    .color(crate::theme::INFO),
                            );
                        } else if let Some(ref sol) = state.solution_3d {
                            ui.label(
                                RichText::new(format!(
                                    "{}×{}×{} · Tmax {:.1}°C · PCG {}",
                                    sol.dims[0],
                                    sol.dims[1],
                                    sol.dims[2],
                                    sol.t_max_k - 273.15,
                                    sol.linear_iterations
                                ))
                                .size(11.0)
                                .monospace()
                                .color(crate::theme::TEXT_MUTED),
                            )
                            .on_hover_text(state.lang.pick(
                                "3D 격자 해상도 · 최고 온도 · 선형 솔버 반복 횟수",
                                "3D grid resolution · peak temperature · linear solver iterations",
                            ));
                        }
                    });
                });
            });
    }

    let mut desired_viewport_px = None;

    match state.tab {
        WorkspaceTab::Thermal3D => {
            desired_viewport_px = draw_thermal_3d_tab(
                root_ui,
                state,
                viewport_tex,
                scalar_range,
                is_mobile,
                is_portrait,
            );
        }
        WorkspaceTab::Cycles => {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_cycles_tab(ui, state, is_compact);
            });
        }
        WorkspaceTab::PropsAndHx => {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_props_and_hx_tab(ui, state, is_compact);
            });
        }
        WorkspaceTab::CommercialCae => {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_commercial_cae_tab(ui, state);
            });
        }
        WorkspaceTab::KreateMcp => {
            egui::CentralPanel::default().show(root_ui, |ui| {
                draw_kreate_mcp_tab(ui, state);
            });
        }
    }

    // Mobile Quick Settings Menu Sheet (foreground overlay)
    if is_mobile && state.mobile_menu_open {
        draw_mobile_quick_menu(&ctx, state, insets.top);
    }

    // Visual Drag-and-Drop hover banner
    if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
        egui::Area::new(egui::Id::new("dnd_overlay"))
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(15, 23, 42, 235))
                    .stroke(Stroke::new(2.0, theme::ACCENT_BRIGHT))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::symmetric(24, 16))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(state.lang.pick(
                                "📂 여기에 파일을 놓아 불러오기 (.step / .iges / .stl / .obj / .kthermo)",
                                "📂 Drop file to import (.step / .iges / .stl / .obj / .kthermo)",
                            ))
                            .size(15.0)
                            .strong()
                            .color(theme::ACCENT_SOFT),
                        );
                    });
            });
    }

    if state.update_modal_open {
        draw_update_modal(&ctx, state);
    }

    if state.show_shortcuts_help {
        draw_shortcuts_help(&ctx, state);
    }

    // Debounced inspector re-solve (fires once the slider is released / typing pauses)
    let pointer_down = ctx.input(|i| i.pointer.any_down());
    if let Some(wait) = state.tick_pending_solve(pointer_down) {
        ctx.request_repaint_after(wait);
    }

    desired_viewport_px
}

/// Applies the persisted UI scale once, keeps `ui_scale` in sync with egui's own Ctrl +/- zoom,
/// and saves preferences whenever one of them changes.
fn sync_ui_prefs(ctx: &egui::Context, state: &mut AppState) {
    if !state.prefs_zoom_applied {
        state.prefs_zoom_applied = true;
        if (state.ui_scale - 1.0).abs() > 0.01 {
            ctx.set_zoom_factor(state.ui_scale);
        }
    } else {
        let z = ctx.zoom_factor();
        if z.is_finite() && (z - state.ui_scale).abs() > 0.005 {
            state.ui_scale = z.clamp(0.5, 3.0);
        }
    }
    let current = crate::prefs::UiPrefs {
        lang: state.lang,
        ux_level: state.ux_level,
        ui_scale: state.ui_scale.clamp(0.8, 1.6),
        colormap: state.colormap,
        show_inspector: state.show_inspector,
        tab: state.tab,
        playback_speed: state.playback_speed,
        playback_loop: state.playback_loop,
    };
    // Persist after the pointer is released (no file write per frame while dragging a slider)
    if current != state.saved_prefs && !ctx.input(|i| i.pointer.any_down()) {
        crate::prefs::save(&current);
        state.saved_prefs = current;
    }
}

/// Keyboard shortcuts shared by every workspace (see the `F1` help overlay for the full list).
fn handle_global_shortcuts(ctx: &egui::Context, state: &mut AppState) {
    use egui::Key;
    struct Keys {
        f1: bool,
        f5: bool,
        esc: bool,
        undo: bool,
        redo: bool,
        save: bool,
        open: bool,
        toggle_inspector: bool,
        tab: Option<WorkspaceTab>,
        view: Option<CameraViewPreset>,
        reset_view: bool,
        space: bool,
        wire: bool,
        xray: bool,
        iso: bool,
        heat: bool,
        slower: bool,
        faster: bool,
        step_back: bool,
        step_fwd: bool,
        loop_toggle: bool,
        home: bool,
        end: bool,
    }
    let k = ctx.input(|i| {
        let cmd = i.modifiers.command || i.modifiers.ctrl;
        let plain = !cmd && !i.modifiers.alt;
        let tab = if cmd {
            [
                (Key::Num1, WorkspaceTab::Thermal3D),
                (Key::Num2, WorkspaceTab::Cycles),
                (Key::Num3, WorkspaceTab::PropsAndHx),
                (Key::Num4, WorkspaceTab::CommercialCae),
                (Key::Num5, WorkspaceTab::KreateMcp),
            ]
            .into_iter()
            .find(|(key, _)| i.key_pressed(*key))
            .map(|(_, t)| t)
        } else {
            None
        };
        let view = if plain {
            [
                (Key::Num1, CameraViewPreset::Iso),
                (Key::Num2, CameraViewPreset::Top),
                (Key::Num3, CameraViewPreset::Front),
                (Key::Num4, CameraViewPreset::Right),
            ]
            .into_iter()
            .find(|(key, _)| i.key_pressed(*key))
            .map(|(_, v)| v)
        } else {
            None
        };
        Keys {
            f1: i.key_pressed(Key::F1),
            f5: i.key_pressed(Key::F5),
            esc: i.key_pressed(Key::Escape),
            undo: cmd && !i.modifiers.shift && i.key_pressed(Key::Z),
            redo: (cmd && i.key_pressed(Key::Y))
                || (cmd && i.modifiers.shift && i.key_pressed(Key::Z)),
            save: cmd && i.key_pressed(Key::S),
            open: cmd && i.key_pressed(Key::O),
            toggle_inspector: cmd && i.key_pressed(Key::B),
            tab,
            view,
            reset_view: plain && i.key_pressed(Key::R),
            space: plain && i.key_pressed(Key::Space),
            wire: plain && i.key_pressed(Key::W),
            xray: plain && i.key_pressed(Key::X),
            iso: plain && i.key_pressed(Key::I),
            heat: plain && i.key_pressed(Key::H),
            slower: plain && i.key_pressed(Key::OpenBracket),
            faster: plain && i.key_pressed(Key::CloseBracket),
            step_back: plain && i.key_pressed(Key::Comma),
            step_fwd: plain && i.key_pressed(Key::Period),
            loop_toggle: plain && i.key_pressed(Key::L),
            home: plain && i.key_pressed(Key::Home),
            end: plain && i.key_pressed(Key::End),
        }
    });

    if k.f1 {
        state.show_shortcuts_help = !state.show_shortcuts_help;
    }
    if k.esc {
        if state.show_shortcuts_help {
            state.show_shortcuts_help = false;
        } else if state.update_modal_open {
            state.update_modal_open = false;
        } else if state.mobile_menu_open {
            state.mobile_menu_open = false;
        } else if state.cae.face_pick_mode {
            state.cae.face_pick_mode = false;
            state.cae.picked_face = None;
        } else {
            state.picked_point = None;
        }
    }
    if let Some(t) = k.tab {
        state.tab = t;
    }
    if k.toggle_inspector {
        state.show_inspector = !state.show_inspector;
    }
    #[cfg(not(target_os = "android"))]
    {
        if k.save {
            state.save_project_dialog();
        }
        if k.open {
            state.open_project_dialog();
        }
    }
    #[cfg(target_os = "android")]
    let _ = (k.save, k.open);

    if k.undo {
        state.undo_3d();
        return;
    }
    if k.redo {
        state.redo_3d();
        return;
    }
    // Playback (transient timeline / flow particles / EV runaway)
    if !matches!(
        state.tab,
        WorkspaceTab::Thermal3D | WorkspaceTab::CommercialCae
    ) {
        return;
    }
    if k.slower {
        state.cycle_playback_speed(-1);
    }
    if k.faster {
        state.cycle_playback_speed(1);
    }
    if k.loop_toggle {
        state.playback_loop = !state.playback_loop;
    }
    if k.step_back {
        state.step_playback(-1);
    }
    if k.step_fwd {
        state.step_playback(1);
    }
    if state.tab == WorkspaceTab::CommercialCae && k.space {
        state.cae.toggle_battery_play();
    }
    if state.tab != WorkspaceTab::Thermal3D {
        return;
    }
    if let Some((t0, t1)) = state.transient_span() {
        if k.home || k.end {
            state.transient_playing = false;
            state.set_transient_time(if k.home { t0 } else { t1 });
        }
    }
    if k.f5 {
        state.start_3d_solver_async();
    }
    if k.reset_view {
        let (mn, mx) = state.scene_3d.bounds();
        state.camera.fit_bounds(mn, mx);
        state.camera.set_preset(CameraViewPreset::Iso);
    }
    if let Some(v) = k.view {
        state.camera.set_preset(v);
    }
    if k.space {
        if state.transient_span().is_some() {
            state.toggle_transient_play();
        } else {
            state.animate_flow = !state.animate_flow;
        }
    }
    if k.wire {
        state.show_wireframe = !state.show_wireframe;
    }
    if k.xray {
        state.xray_mode = !state.xray_mode;
    }
    if k.iso {
        state.show_isotherms = !state.show_isotherms;
    }
    if k.heat {
        state.show_flux_arrows = !state.show_flux_arrows;
    }
}

/// Probe `T(t)` [°C] at a pinned surface point, one value per transient frame.
fn probe_temperature_series(sol: &ThermalSolution3D, p: &PickedSurfacePoint) -> Option<Vec<f64>> {
    if sol.transient_frames.len() < 2 {
        return None;
    }
    sol.transient_frames
        .iter()
        .map(|f| {
            let mut acc = 0.0_f64;
            for (&vi, &w) in p.tri.iter().zip(&p.bary) {
                acc += *f.vertex_temps_k.get(vi as usize)? as f64 * w as f64;
            }
            Some(acc - 273.15)
        })
        .collect()
}

fn speed_label(v: f32) -> String {
    let txt = format!("{v:.2}");
    format!("{}×", txt.trim_end_matches('0').trim_end_matches('.'))
}

/// Speed presets + fine logarithmic slider shared by every animated view.
pub(crate) fn draw_speed_controls(ui: &mut Ui, state: &mut AppState, lang: Lang, compact: bool) {
    ui.label(
        RichText::new(lang.pick("속도", "Speed"))
            .size(11.0)
            .color(theme::TEXT_MUTED),
    )
    .on_hover_text(lang.pick(
        "재생 속도 ([ / ] 키). 1× = 과도 해석 전체를 10초에 재생, 흐름 입자는 기본 속도",
        "Playback speed ([ / ] keys). 1× plays a whole transient run in 10 s",
    ));
    if compact {
        // Narrow panels / phones: one compact dropdown instead of six preset buttons
        egui::ComboBox::from_id_salt(("playback_speed", ui.id()))
            .width(64.0)
            .selected_text(speed_label(state.playback_speed))
            .show_ui(ui, |ui| {
                for p in PLAYBACK_PRESETS {
                    let sel = (state.playback_speed - p).abs() < 1e-4;
                    if ui.selectable_label(sel, speed_label(p)).clicked() {
                        state.playback_speed = p;
                    }
                }
            });
        return;
    }
    for p in PLAYBACK_PRESETS {
        let sel = (state.playback_speed - p).abs() < 1e-4;
        if ui
            .add(egui::Button::new(RichText::new(speed_label(p)).size(11.0)).selected(sel))
            .clicked()
        {
            state.playback_speed = p;
        }
    }
    ui.add(
        egui::Slider::new(&mut state.playback_speed, 0.02..=4.0)
            .logarithmic(true)
            .show_value(false),
    )
    .on_hover_text(lang.pick("미세 속도 조절 (0.02× ~ 4×)", "Fine speed (0.02× – 4×)"));
    ui.label(
        RichText::new(format!("{:.2}×", state.playback_speed))
            .monospace()
            .size(11.0)
            .color(theme::ACCENT_BRIGHT),
    );
}

/// Transport controls (start / step / play / step / loop) + speed + timeline scrubber for the
/// transient field; falls back to flow-particle controls when there is no transient run.
fn draw_playback_controls(ui: &mut Ui, state: &mut AppState, lang: Lang, compact: bool) {
    let span = state.transient_span();
    let flow_visible = state.solution_3d.as_ref().is_some_and(|s| {
        state.show_flux_arrows || (state.show_cfd_arrows && s.cfd_result.is_some())
    }) || (state.show_cfd_arrows && state.cae.cfd3d_result.is_some());
    if span.is_none() && !flow_visible {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if let Some((t0, _)) = span {
            if ui
                .small_button("⏮")
                .on_hover_text(lang.pick("처음으로 (Home)", "Go to start (Home)"))
                .clicked()
            {
                state.transient_playing = false;
                state.set_transient_time(t0);
            }
        }
        if ui
            .small_button("⏪")
            .on_hover_text(lang.pick("한 프레임 뒤로 ( , )", "Step back one frame ( , )"))
            .clicked()
        {
            state.step_playback(-1);
        }
        let playing = if span.is_some() {
            state.transient_playing
        } else {
            state.animate_flow
        };
        let play_lbl = if playing {
            lang.pick("⏸ 일시정지", "⏸ Pause")
        } else {
            lang.pick("▶ 재생", "▶ Play")
        };
        if ui
            .add(egui::Button::new(RichText::new(play_lbl).strong()).selected(playing))
            .on_hover_text(lang.pick("재생 / 일시정지 (Space)", "Play / pause (Space)"))
            .clicked()
        {
            if span.is_some() {
                state.toggle_transient_play();
            } else {
                state.animate_flow = !state.animate_flow;
            }
        }
        if ui
            .small_button("⏩")
            .on_hover_text(lang.pick("한 프레임 앞으로 ( . )", "Step forward one frame ( . )"))
            .clicked()
        {
            state.step_playback(1);
        }
        if span.is_some() {
            if let Some((_, t1)) = span {
                if ui
                    .small_button("⏭")
                    .on_hover_text(lang.pick("끝으로 (End)", "Go to end (End)"))
                    .clicked()
                {
                    state.transient_playing = false;
                    state.set_transient_time(t1);
                }
            }
            ui.add(egui::Button::new(RichText::new("🔁").size(12.0)).selected(state.playback_loop))
                .on_hover_text(lang.pick("반복 재생 (L)", "Loop playback (L)"))
                .clicked()
                .then(|| state.playback_loop = !state.playback_loop);
        }
        ui.separator();
        draw_speed_controls(ui, state, lang, compact);
    });

    if let Some((t0, t1)) = span {
        let mut t = state.transient_time_s.clamp(t0, t1);
        let (tmax_c, q_w) = state
            .solution_3d
            .as_ref()
            .map(|s| {
                let frames = &s.transient_frames;
                let hi = frames
                    .partition_point(|f| f.time_s <= t)
                    .clamp(1, frames.len() - 1);
                let (a, b) = (&frames[hi - 1], &frames[hi]);
                let w = ((t - a.time_s) / (b.time_s - a.time_s).max(1e-9)).clamp(0.0, 1.0);
                (
                    a.t_max_k + (b.t_max_k - a.t_max_k) * w - 273.15,
                    a.heat_in_w + (b.heat_in_w - a.heat_in_w) * w,
                )
            })
            .unwrap_or((f64::NAN, f64::NAN));
        let sim_rate = (t1 - t0) / TRANSIENT_PLAYBACK_BASE_S * state.playback_speed as f64;
        let readout = format!(
            "t = {:.1} / {:.0} s · Tmax {:.1}°C · Q {:.1} W",
            state.transient_time_s, t1, tmax_c, q_w
        );
        let mut scrub = |ui: &mut Ui, width: f32| {
            ui.spacing_mut().slider_width = width;
            if ui
                .add(
                    Slider::new(&mut t, t0..=t1)
                        .show_value(false)
                        .clamping(egui::SliderClamping::Always),
                )
                .on_hover_text(lang.pick(
                    "타임라인 스크럽 (시뮬레이션 시간)",
                    "Scrub the timeline (simulated time)",
                ))
                .changed()
            {
                state.transient_playing = false;
                state.set_transient_time(t);
            }
        };
        let rate_lbl = format!("{} {:.2} s/s", lang.pick("시뮬", "sim"), sim_rate);
        let rate_tip = lang.pick(
            "실제 1초당 진행되는 시뮬레이션 시간",
            "Simulated seconds advanced per real second",
        );
        if compact {
            // Narrow panels: full-width scrubber, readout wrapped underneath (never widens the panel)
            let w = (ui.available_width() - 4.0).max(80.0);
            scrub(ui, w);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(readout)
                        .monospace()
                        .size(10.5)
                        .color(theme::TEXT),
                );
                ui.label(RichText::new(rate_lbl).size(10.5).color(theme::TEXT_MUTED))
                    .on_hover_text(rate_tip);
            });
        } else {
            ui.horizontal(|ui| {
                let w = (ui.available_width() * 0.5).clamp(110.0, 520.0);
                scrub(ui, w);
                ui.label(
                    RichText::new(readout)
                        .monospace()
                        .size(11.0)
                        .color(theme::TEXT),
                );
                ui.label(RichText::new(rate_lbl).size(10.5).color(theme::TEXT_MUTED))
                    .on_hover_text(rate_tip);
            });
        }
    } else if !compact {
        ui.label(
            RichText::new(lang.pick(
                "흐름 애니메이션 — 입자는 실제 국부 속도 비율로 이동합니다 (빠른 채널에서 가속).",
                "Flow animation — particles move with the local speed ratio (faster in narrow channels).",
            ))
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
    }
}

/// Vector-glyph slice plane controls (field, axis, position, density, scale).
fn draw_glyph_slice_controls(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    ui.label(
        RichText::new(lang.pick("벡터 단면", "Vectors"))
            .size(11.0)
            .color(theme::TEXT_MUTED),
    );
    let has_cfd3d = state.cae.cfd3d_result.is_some();
    let g = &mut state.glyph_slice;
    ui.selectable_value(
        &mut g.field,
        GlyphField::HeatFlux,
        lang.pick("열유속", "q″"),
    )
    .on_hover_text(lang.pick(
        "고체 내부 전도 열유속 q″ = -k∇T",
        "Conduction heat flux q″ = -k∇T",
    ));
    ui.add_enabled_ui(has_cfd3d, |ui| {
        ui.selectable_value(&mut g.field, GlyphField::Velocity, lang.pick("유속", "u"))
            .on_hover_text(lang.pick(
                "3D Navier-Stokes 유체 속도 (상용 CAE 탭에서 3D CFD 실행 필요)",
                "3D Navier-Stokes velocity (run 3D CFD in the Commercial CAE tab)",
            ))
            .on_disabled_hover_text(lang.pick(
                "상용 CAE › 멀티피직스에서 3D CFD를 먼저 실행하세요",
                "Run 3D CFD in Commercial CAE › Multiphysics first",
            ));
    });
    if !has_cfd3d && g.field == GlyphField::Velocity {
        g.field = GlyphField::HeatFlux;
    }
    for (ax, lbl) in [
        (SliceAxis::X, "X"),
        (SliceAxis::Y, "Y"),
        (SliceAxis::Z, "Z"),
    ] {
        ui.selectable_value(&mut g.axis, ax, lbl);
    }
    ui.add(
        egui::Slider::new(&mut g.frac, 0.0..=1.0)
            .show_value(false)
            .clamping(egui::SliderClamping::Always),
    )
    .on_hover_text(lang.pick("단면 위치", "Plane position"));
    ui.add(
        egui::DragValue::new(&mut g.resolution)
            .range(8..=56)
            .speed(0.3)
            .prefix(lang.pick("격자 ", "n ")),
    )
    .on_hover_text(lang.pick("화살표 격자 밀도", "Arrow lattice density"));
    ui.add(
        egui::DragValue::new(&mut g.scale)
            .range(0.4..=2.5)
            .speed(0.02)
            .fixed_decimals(1)
            .suffix("×"),
    )
    .on_hover_text(lang.pick("화살표 크기", "Arrow size"));
}

/// Viewport strip under the toolbar: playback controls + CFD telemetry.
fn draw_playback_strip(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    let Some(sol) = state.solution_3d.clone() else {
        return;
    };
    let has_trans = sol.transient_frames.len() >= 2;
    let flow_visible = state.show_flux_arrows
        || (state.show_cfd_arrows
            && (sol.cfd_result.is_some() || state.cae.cfd3d_result.is_some()));
    let has_cfd = sol.cfd_result.is_some();
    if !(has_trans || has_cfd || flow_visible) {
        return;
    }
    egui::Frame::NONE
        .fill(Color32::from_rgb(15, 20, 30))
        .stroke(Stroke::new(1.0, theme::BORDER))
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            draw_playback_controls(ui, state, lang, ui.available_width() < 760.0);
            if let Some(ref cfd) = sol.cfd_result {
                ui.label(
                    RichText::new(format!(
                        "CFD ΔP={:.1} Pa | W_fan={:.3} W | T_out={:.1}°C | h_avg={:.1} W/m²K | Re={:.0}",
                        cfd.pressure_drop_pa,
                        cfd.pumping_power_w,
                        cfd.t_outlet_k - 273.15,
                        cfd.mean_h_w_m2_k,
                        cfd.mean_reynolds
                    ))
                    .size(11.5)
                    .color(theme::INFO),
                );
            }
        });
}

/// `F1` overlay listing every keyboard / mouse shortcut.
fn draw_shortcuts_help(ctx: &egui::Context, state: &mut AppState) {
    let lang = state.lang;
    let mut open = true;
    let rows: &[(&str, &str, &str)] = &[
        ("F1", "단축키 도움말 열기/닫기", "Toggle this shortcut help"),
        (
            "F5",
            "3D 열해석 실행 (백그라운드)",
            "Run 3D thermal solve (background)",
        ),
        (
            "Ctrl+Z / Ctrl+Y",
            "실행 취소 / 다시 실행",
            "Undo / Redo scene change",
        ),
        (
            "Ctrl+S / Ctrl+O",
            "프로젝트 저장 / 열기",
            "Save / Open project",
        ),
        ("Ctrl+1 … Ctrl+5", "작업 탭 전환", "Switch workspace tab"),
        (
            "Ctrl+B",
            "좌측 설정 패널 숨기기/보이기",
            "Hide / show inspector panel",
        ),
        (
            "1 / 2 / 3 / 4",
            "카메라 Iso / Top / Front / Right",
            "Camera Iso / Top / Front / Right",
        ),
        (
            "R · 더블클릭",
            "카메라 맞춤(리셋)",
            "Fit / reset camera (or double-click)",
        ),
        (
            "Space",
            "재생/일시정지 (과도 · 흐름 · 열폭주)",
            "Play / pause (transient · flow · runaway)",
        ),
        (
            "[ / ]",
            "재생 속도 느리게 / 빠르게 (0.05× … 2×)",
            "Playback slower / faster (0.05× … 2×)",
        ),
        (
            ", / .",
            "한 프레임 뒤로 / 앞으로",
            "Step one frame back / forward",
        ),
        (
            "Home / End · L",
            "타임라인 처음 / 끝 · 반복 재생",
            "Timeline start / end · loop",
        ),
        (
            "W / X / I / H",
            "와이어 / X-Ray / 등온선 / 열흐름",
            "Wireframe / X-Ray / Isotherms / Heat flow",
        ),
        (
            "Esc",
            "창 닫기 · 선택 해제",
            "Close dialog · clear selection",
        ),
        (
            "좌클릭 드래그",
            "회전 (클릭: 표면 프로브)",
            "Orbit (click: surface probe)",
        ),
        ("우/휠 드래그", "이동(Pan)", "Pan"),
        ("휠 · 핀치", "확대/축소", "Zoom"),
    ];
    egui::Window::new(lang.pick("⌨ 단축키 & 조작법", "⌨ Shortcuts & Controls"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            egui::Grid::new("shortcut_help_grid")
                .num_columns(2)
                .spacing([18.0, 6.0])
                .striped(true)
                .show(ui, |ui| {
                    for (keys, ko, en) in rows {
                        ui.label(
                            RichText::new(*keys)
                                .monospace()
                                .strong()
                                .color(crate::theme::ACCENT_SOFT),
                        );
                        ui.label(lang.pick(ko, en));
                        ui.end_row();
                    }
                });
            ui.add_space(6.0);
            ui.label(
                RichText::new(lang.pick(
                    "STEP/IGES/STL/OBJ/.kthermo 파일은 창에 드래그앤드롭으로 바로 열 수 있습니다.",
                    "Drop STEP/IGES/STL/OBJ/.kthermo files onto the window to open them.",
                ))
                .size(11.0)
                .color(crate::theme::TEXT_MUTED),
            );
        });
    if !open {
        state.show_shortcuts_help = false;
    }
}

fn draw_mobile_quick_menu(ctx: &egui::Context, state: &mut AppState, top_inset: f32) {
    let lang = state.lang;
    let screen_rect = ctx.content_rect();

    // Tapping outside the menu closes it cleanly
    let mut dismiss = false;
    egui::Area::new(egui::Id::new("mobile_menu_scrim"))
        .fixed_pos(screen_rect.min)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen_rect.size(), Sense::click());
            ui.painter().rect_filled(
                screen_rect,
                0.0,
                Color32::from_rgba_unmultiplied(6, 10, 18, 130),
            );
            if resp.clicked() {
                dismiss = true;
            }
        });

    let menu_w = (screen_rect.width() - 24.0).min(340.0);
    egui::Area::new(egui::Id::new("mobile_quick_menu_card"))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-10.0, 52.0 + top_inset))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgb(17, 23, 36))
                .stroke(Stroke::new(1.2, theme::ACCENT_BRIGHT))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(menu_w);
                    ui.label(
                        RichText::new(lang.pick("모바일 빠른 설정", "Mobile Quick Menu"))
                            .size(14.0)
                            .strong()
                            .color(theme::TEXT),
                    );
                    ui.add_space(4.0);

                    // Beginner / Expert Toggle
                    ui.columns(2, |cols| {
                        let is_beg = state.ux_level == UxLevel::Beginner;
                        if cols[0]
                            .add(
                                egui::Button::new(lang.pick("🌱 초보자", "🌱 Beginner"))
                                    .fill(if is_beg {
                                        theme::ACCENT
                                    } else {
                                        Color32::from_rgb(28, 36, 52)
                                    })
                                    .min_size(Vec2::new(cols[0].available_width() - 4.0, 36.0)),
                            )
                            .clicked()
                        {
                            state.ux_level = UxLevel::Beginner;
                        }
                        if cols[1]
                            .add(
                                egui::Button::new(lang.pick("🔬 전문가", "🔬 Expert"))
                                    .fill(if !is_beg {
                                        theme::ACCENT
                                    } else {
                                        Color32::from_rgb(28, 36, 52)
                                    })
                                    .min_size(Vec2::new(cols[1].available_width() - 4.0, 36.0)),
                            )
                            .clicked()
                        {
                            state.ux_level = UxLevel::Expert;
                        }
                    });

                    ui.add_space(6.0);
                    // Undo / Redo
                    ui.columns(2, |cols| {
                        if cols[0]
                            .add_enabled(
                                !state.undo_stack.is_empty(),
                                egui::Button::new(lang.pick("실행 취소", "Undo"))
                                    .min_size(Vec2::new(cols[0].available_width() - 4.0, 34.0)),
                            )
                            .clicked()
                        {
                            state.undo_3d();
                        }
                        if cols[1]
                            .add_enabled(
                                !state.redo_stack.is_empty(),
                                egui::Button::new(lang.pick("다시 실행", "Redo"))
                                    .min_size(Vec2::new(cols[1].available_width() - 4.0, 34.0)),
                            )
                            .clicked()
                        {
                            state.redo_3d();
                        }
                    });

                    ui.add_space(6.0);
                    // Language & UI Zoom
                    ui.horizontal(|ui| {
                        if ui
                            .button(match state.lang {
                                Lang::Ko => "English (EN)",
                                Lang::En => "한국어 (KR)",
                            })
                            .clicked()
                        {
                            state.lang = match state.lang {
                                Lang::Ko => Lang::En,
                                Lang::En => Lang::Ko,
                            };
                        }
                        ui.separator();
                        if ui.button("A-").clicked() {
                            state.ui_scale = (state.ui_scale - 0.1).max(0.8);
                            ctx.set_zoom_factor(state.ui_scale);
                        }
                        ui.label(
                            RichText::new(format!("{:.0}%", state.ui_scale * 100.0))
                                .size(11.5)
                                .monospace(),
                        );
                        if ui.button("A+").clicked() {
                            state.ui_scale = (state.ui_scale + 0.1).min(1.6);
                            ctx.set_zoom_factor(state.ui_scale);
                        }
                    });

                    ui.separator();

                    // CAD Mesh Open (Android SAF / Desktop File Dialog)
                    #[cfg(target_os = "android")]
                    {
                        if ui
                            .add(
                                egui::Button::new(lang.pick(
                                    "📂 STEP/STL/OBJ CAD 파일 열기 (SAF)",
                                    "📂 Open STEP/STL/OBJ CAD (SAF)",
                                ))
                                .min_size(Vec2::new(menu_w, 36.0)),
                            )
                            .clicked()
                        {
                            if crate::android_bridge::request_open_mesh_file() {
                                state.status_toast = lang
                                    .pick(
                                        "Android 파일 선택기를 열었습니다.",
                                        "Opened Android picker.",
                                    )
                                    .into();
                            }
                            dismiss = true;
                        }
                    }
                    #[cfg(not(target_os = "android"))]
                    {
                        ui.columns(2, |cols| {
                            if cols[0]
                                .add(
                                    egui::Button::new(lang.pick("📂 프로젝트 열기", "📂 Open"))
                                        .min_size(Vec2::new(cols[0].available_width() - 4.0, 34.0)),
                                )
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("KThermo Project", &["kthermo", "json"])
                                    .pick_file()
                                {
                                    if let Ok(proj) = load_project(&path) {
                                        let nm = proj.name.clone();
                                        state.push_undo_snapshot();
                                        state.load_from_project(proj);
                                        state.status_toast =
                                            format!("프로젝트 불러오기 완료: {nm}");
                                    }
                                }
                                dismiss = true;
                            }
                            if cols[1]
                                .add(
                                    egui::Button::new(lang.pick("💾 프로젝트 저장", "💾 Save"))
                                        .min_size(Vec2::new(cols[1].available_width() - 4.0, 34.0)),
                                )
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("project.kthermo")
                                    .add_filter("KThermo Project", &["kthermo", "json"])
                                    .save_file()
                                {
                                    let _ = save_project(&path, &state.to_project());
                                    state.status_toast =
                                        format!("프로젝트 저장 완료: {}", path.display());
                                }
                                dismiss = true;
                            }
                        });
                    }

                    ui.add_space(6.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(
                                    lang.pick("자동 업데이트 센터 열기", "Open Auto-Update Center"),
                                )
                                .color(theme::ACCENT_SOFT),
                            )
                            .fill(Color32::from_rgb(24, 52, 84))
                            .min_size(Vec2::new(menu_w, 36.0)),
                        )
                        .clicked()
                    {
                        state.update_modal_open = true;
                        if matches!(state.update_status, UpdateUiStatus::Idle) {
                            state.start_update_check_async(true);
                        }
                        dismiss = true;
                    }

                    if state.mobile_ui_preview {
                        ui.add_space(6.0);
                        if ui
                            .add(
                                egui::Button::new(
                                    lang.pick("데스크톱 UI로 복귀", "Return to Desktop UI"),
                                )
                                .min_size(Vec2::new(menu_w, 34.0)),
                            )
                            .clicked()
                        {
                            state.mobile_ui_preview = false;
                            dismiss = true;
                        }
                    }

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(&state.status_toast)
                            .size(10.8)
                            .color(theme::TEXT_MUTED),
                    );
                });
        });

    if dismiss {
        state.mobile_menu_open = false;
    }
}

fn draw_update_modal(ctx: &egui::Context, state: &mut AppState) {
    let lang = state.lang;
    let mut open = state.update_modal_open;
    let mut close_after = false;
    let title = lang.pick("KThermo 자동 업데이트 센터", "KThermo Auto-Update Center");

    // Subtle modal backdrop scrim so the Update Center pops cleanly over the 3D viewport
    let screen_rect = ctx.content_rect();
    egui::Area::new(egui::Id::new("kthermo_update_scrim"))
        .fixed_pos(screen_rect.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            ui.allocate_response(screen_rect.size(), Sense::click());
            ui.painter().rect_filled(
                screen_rect,
                0.0,
                Color32::from_rgba_unmultiplied(6, 10, 18, 155),
            );
        });

    let modal_frame = egui::Frame::NONE
        .fill(Color32::from_rgb(16, 22, 35))
        .stroke(Stroke::new(1.5, theme::ACCENT_BRIGHT))
        .corner_radius(10.0)
        .inner_margin(egui::Margin::same(14));

    let modal_w = (screen_rect.width() - 24.0).min(520.0);
    egui::Window::new(title)
        .open(&mut open)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .frame(modal_frame)
        .collapsible(false)
        .resizable(true)
        .default_width(modal_w)
        .max_width(modal_w)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            let platform = TargetPlatform::current();

            // Header version & platform summary card
            egui::Frame::NONE
                .fill(Color32::from_rgb(20, 27, 42))
                .stroke(Stroke::new(1.0, Color32::from_rgb(45, 58, 82)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("KThermo v{CURRENT_VERSION}"))
                                .size(15.0)
                                .strong()
                                .color(theme::TEXT),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(lang.pick(platform.label_ko(), platform.label_en()))
                                .size(12.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (badge_txt, badge_col) = match &state.update_status {
                                UpdateUiStatus::Idle => {
                                    (lang.pick("○ 확인 대기", "○ Ready"), theme::TEXT_MUTED)
                                }
                                UpdateUiStatus::Checking => (
                                    lang.pick("● 확인 중...", "● Checking..."),
                                    theme::ACCENT_BRIGHT,
                                ),
                                UpdateUiStatus::UpToDate => {
                                    (lang.pick("● 최신 버전", "● Up to date"), theme::SUCCESS)
                                }
                                UpdateUiStatus::Available => (
                                    lang.pick("▲ 새 버전 출시", "▲ Update Available"),
                                    Color32::from_rgb(52, 211, 153),
                                ),
                                UpdateUiStatus::Downloading => (
                                    lang.pick("● 업데이트 중", "● Updating"),
                                    theme::ACCENT_BRIGHT,
                                ),
                                UpdateUiStatus::Installed => (
                                    lang.pick("● 설치 완료 (재시작 필요)", "● Installed (Restart)"),
                                    theme::WARNING,
                                ),
                                UpdateUiStatus::Error(_) => {
                                    (lang.pick("▲ 오류 발생", "▲ Error"), theme::DANGER)
                                }
                            };
                            ui.label(
                                RichText::new(badge_txt)
                                    .size(12.0)
                                    .strong()
                                    .color(badge_col),
                            );
                        });
                    });
                });

            ui.add_space(8.0);

            // Live download / installation progress strip
            if let Some(ref prog) = state.update_progress {
                let pct = prog.progress_pct.load(Ordering::Relaxed);
                let dl = prog.bytes_downloaded.load(Ordering::Relaxed);
                let tot = prog.total_bytes.load(Ordering::Relaxed);
                let stage = prog
                    .stage_text
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();

                ui.horizontal(|ui| {
                    ui.label(RichText::new(&stage).size(12.0).color(theme::ACCENT_SOFT));
                    if tot > 0 {
                        ui.label(
                            RichText::new(format!(
                                "({} / {})",
                                format_bytes(dl),
                                format_bytes(tot)
                            ))
                            .size(11.0)
                            .color(theme::TEXT_MUTED),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(
                        egui::ProgressBar::new((pct as f32 / 100.0).clamp(0.0, 1.0))
                            .show_percentage()
                            .desired_width(380.0),
                    );
                    if ui.button(lang.pick("취소", "Cancel")).clicked() {
                        prog.cancel_flag.store(true, Ordering::Relaxed);
                    }
                });
                ui.add_space(8.0);
            }

            // Error box
            if let UpdateUiStatus::Error(ref err) = state.update_status {
                egui::Frame::NONE
                    .fill(Color32::from_rgb(56, 22, 26))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(220, 38, 38)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(err)
                                .size(11.5)
                                .color(Color32::from_rgb(254, 202, 202)),
                        );
                    });
                ui.add_space(8.0);
            }

            // Installed confirmation box
            if let Some(ref rep) = state.update_apply_report {
                egui::Frame::NONE
                    .fill(Color32::from_rgb(18, 46, 36))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(16, 185, 129)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(lang.pick(&rep.summary_ko, &rep.summary_en))
                                .size(12.0)
                                .strong()
                                .color(Color32::from_rgb(167, 243, 208)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "SHA-256: {}...",
                                &rep.sha256_hex[..rep.sha256_hex.len().min(24)]
                            ))
                            .size(10.5)
                            .color(theme::TEXT_MUTED),
                        );
                    });
                ui.add_space(8.0);
            }

            // Release info & notes viewer
            let mut trigger_install = false;
            let mut trigger_skip = false;
            let mut open_release_url: Option<String> = None;

            if let Some(ref chk) = state.update_check_result {
                let rel = &chk.latest;
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{}: {} ({})",
                            lang.pick("최신 릴리즈", "Latest Release"),
                            rel.name,
                            rel.tag_name
                        ))
                        .size(13.0)
                        .strong()
                        .color(Color32::from_rgb(241, 245, 249)),
                    );
                    if rel.prerelease {
                        ui.label(
                            RichText::new("[Pre-release]")
                                .size(11.0)
                                .color(theme::WARNING),
                        );
                    }
                });

                if let Some(ref asset) = rel.asset {
                    let sha_badge = if rel.checksum_asset.is_some() {
                        lang.pick("● SHA-256 검증 지원", "● SHA-256 verified")
                    } else {
                        lang.pick("● 파일 크기 검증", "● Size verified")
                    };
                    ui.label(
                        RichText::new(format!(
                            "{}: {} ({})  |  {}",
                            lang.pick("패키지", "Package"),
                            asset.name,
                            format_bytes(asset.size),
                            sha_badge
                        ))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                    );
                }

                ui.add_space(4.0);
                let notes = if rel.body.trim().is_empty() {
                    lang.pick(
                        "릴리즈 노트가 등록되어 있지 않습니다.",
                        "No release notes provided.",
                    )
                } else {
                    rel.body.as_str()
                };
                egui::Frame::NONE
                    .fill(Color32::from_rgb(15, 21, 34))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(38, 49, 70)))
                    .corner_radius(6.0)
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ScrollArea::vertical().max_height(170.0).show(ui, |ui| {
                            ui.label(
                                RichText::new(notes)
                                    .size(11.5)
                                    .color(Color32::from_rgb(203, 213, 225)),
                            );
                        });
                    });

                ui.add_space(8.0);

                // Action buttons row
                ui.horizontal_wrapped(|ui| {
                    let busy = matches!(
                        state.update_status,
                        UpdateUiStatus::Checking | UpdateUiStatus::Downloading
                    );

                    if state.update_status == UpdateUiStatus::Installed {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(lang.pick("지금 재시작", "Restart Now"))
                                        .strong()
                                        .color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(16, 130, 82)),
                            )
                            .clicked()
                        {
                            state.restart_requested = true;
                        }
                    } else if chk.update_available && rel.asset.is_some() {
                        let btn_text = if platform.supports_in_place_update() {
                            lang.pick("자동 다운로드 및 업데이트", "Download & Install Update")
                        } else {
                            lang.pick("Android APK 다운로드 열기", "Open Android APK Download")
                        };
                        if ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(
                                    RichText::new(btn_text).strong().color(Color32::WHITE),
                                )
                                .fill(Color32::from_rgb(16, 130, 82)),
                            )
                            .clicked()
                        {
                            trigger_install = true;
                        }
                        if ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(lang.pick("이 버전 건너뛰기", "Skip Version")),
                            )
                            .clicked()
                        {
                            trigger_skip = true;
                        }
                    }

                    if !rel.html_url.is_empty()
                        && ui
                            .button(lang.pick("GitHub 릴리즈 열기", "Open Release Page"))
                            .clicked()
                    {
                        open_release_url = Some(rel.html_url.clone());
                    }
                });
            }

            if trigger_install {
                state.start_update_install_async();
            }
            if trigger_skip {
                if let Some(ref mut chk) = state.update_check_result {
                    state.update_settings.skipped_version = Some(chk.latest.tag_name.clone());
                    chk.skipped = true;
                    let _ = save_settings(&state.update_settings);
                    state.status_toast = format!(
                        "{}: {}",
                        lang.pick("건너뛴 버전", "Skipped version"),
                        chk.latest.tag_name
                    );
                }
                close_after = true;
            }
            if let Some(url) = open_release_url {
                if let Err(e) = open_url_in_browser(&url) {
                    state.status_toast = format!("브라우저 열기 실패: {e}");
                }
            }

            ui.separator();

            // Persistent Settings & Manual Check
            let mut settings_changed = false;
            ui.horizontal_wrapped(|ui| {
                if ui
                    .checkbox(
                        &mut state.update_settings.auto_check_on_startup,
                        lang.pick("시작 시 자동 업데이트 확인", "Auto-check on startup"),
                    )
                    .changed()
                {
                    settings_changed = true;
                }
                if ui
                    .checkbox(
                        &mut state.update_settings.include_prereleases,
                        lang.pick("프리릴리즈(베타) 포함", "Include pre-releases"),
                    )
                    .changed()
                {
                    settings_changed = true;
                }
            });
            if settings_changed {
                let _ = save_settings(&state.update_settings);
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let busy = matches!(
                    state.update_status,
                    UpdateUiStatus::Checking | UpdateUiStatus::Downloading
                );
                if ui
                    .add_enabled(
                        !busy,
                        egui::Button::new(lang.pick("지금 업데이트 확인", "Check Now")),
                    )
                    .clicked()
                {
                    state.start_update_check_async(true);
                }
                if state.update_settings.skipped_version.is_some()
                    && ui
                        .small_button(lang.pick("건너뛰기 초기화", "Reset Skipped"))
                        .clicked()
                {
                    state.update_settings.skipped_version = None;
                    let _ = save_settings(&state.update_settings);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("Repo: {}", state.update_settings.repo))
                            .size(10.5)
                            .color(theme::TEXT_FAINT),
                    );
                });
            });
        });

    state.update_modal_open = open && !close_after;
}

fn draw_thermal_3d_tab(
    root_ui: &mut egui::Ui,
    state: &mut AppState,
    viewport_tex: Option<egui::TextureId>,
    scalar_range: (f32, f32),
    is_mobile: bool,
    is_portrait: bool,
) -> Option<(u32, u32)> {
    let ctx = root_ui.ctx().clone();
    let lang = state.lang;

    let draw_inspector_body = |ui: &mut egui::Ui, state: &mut AppState| {
        // v0.8.0 Pinned Live Thermal Verdict + Async Progress/Run Strip
        if let Some(ref job) = state.active_job {
            let pct = job.progress_pct.load(Ordering::Relaxed);
            let stage = job.stage_text.lock().map(|s| s.clone()).unwrap_or_default();
            let elapsed = job.started_at.elapsed().as_secs_f32();
            let mut cancel_clicked = false;
            egui::Frame::NONE
                .fill(Color32::from_rgb(20, 32, 52))
                .stroke(Stroke::new(1.0, theme::ACCENT_BRIGHT))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "● {} ({elapsed:.1}s)",
                                lang.pick(&job.label_ko, &job.label_en)
                            ))
                            .size(11.5)
                            .strong()
                            .color(theme::INFO),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("× 중단", "× Cancel"))
                                            .size(11.0)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(185, 28, 28))
                                    .small(),
                                )
                                .clicked()
                            {
                                cancel_clicked = true;
                            }
                        });
                    });
                    ui.add(
                        egui::ProgressBar::new(pct as f32 / 100.0)
                            .text(format!("{pct}% · {stage}"))
                            .fill(crate::theme::ACCENT),
                    );
                });
            if cancel_clicked {
                state.cancel_active_job();
            }
        } else {
            egui::Frame::NONE
                .fill(Color32::from_rgb(22, 28, 40))
                .stroke(Stroke::new(1.0, Color32::from_rgb(46, 58, 82)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(ref sol) = state.solution_3d {
                            let (badge_col, badge_txt) = match sol.spec_audit.overall {
                                AuditVerdict::Pass => (theme::SUCCESS, "● PASS"),
                                AuditVerdict::Marginal => (theme::WARNING, "▲ MARGINAL"),
                                AuditVerdict::Fail => (theme::DANGER, "× FAIL"),
                            };
                            ui.label(
                                RichText::new(badge_txt)
                                    .size(11.5)
                                    .strong()
                                    .color(badge_col),
                            );
                            let rth_txt = sol
                                .r_theta_ja_k_w
                                .map(|r| format!("{r:.2}"))
                                .unwrap_or_else(|| "-".into());
                            ui.label(
                                RichText::new(format!(
                                    "Tmax {:.1}°C · Rθ {rth_txt}",
                                    sol.t_max_k - 273.15
                                ))
                                .size(11.5)
                                .monospace()
                                .color(theme::TEXT),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("▶ 해석", "▶ Solve"))
                                            .size(11.5)
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(218, 98, 38))
                                    .small(),
                                )
                                .on_hover_text(lang.pick(
                                    "백그라운드 비동기 3D 열해석 실행 (단축키 F5)",
                                    "Run non-blocking 3D thermal solver (F5)",
                                ))
                                .clicked()
                            {
                                state.start_3d_solver_async();
                            }
                        });
                    });
                });
        }

        ui.add_space(4.0);
        // v0.8.0 4-Tab Workflow Navigation Bar
        ui.columns(4, |cols| {
            for (ci, (st_tab, ko, en)) in [
                (Sidebar3DTab::Geometry, "1. 형상", "1. Geom"),
                (Sidebar3DTab::Boundary, "2. 경계", "2. BCs"),
                (Sidebar3DTab::Analysis, "3. 해석", "3. Solve"),
                (Sidebar3DTab::Verify, "4. 검증", "4. V&V"),
            ]
            .into_iter()
            .enumerate()
            {
                let active = state.sidebar_3d_tab == st_tab;
                let btn =
                    egui::Button::new(RichText::new(lang.pick(ko, en)).size(11.5).strong().color(
                        if active {
                            Color32::WHITE
                        } else {
                            Color32::from_rgb(175, 190, 212)
                        },
                    ))
                    .fill(if active {
                        theme::ACCENT
                    } else {
                        Color32::from_rgb(26, 33, 48)
                    });
                if cols[ci]
                    .add_sized([cols[ci].available_width(), 26.0], btn)
                    .clicked()
                {
                    state.sidebar_3d_tab = st_tab;
                }
            }
        });
        ui.add_space(4.0);
        ui.separator();

        let mut need_solve = false;
        ScrollArea::vertical().show(ui, |ui| {
                    if state.sidebar_3d_tab == Sidebar3DTab::Geometry {
                    // Step 1: 1-Click Presets & File / Kreate Import
                    ui.heading(lang.pick("1. 형상 및 시나리오 선택", "1. Geometry & Preset"));
                    egui::ComboBox::from_id_salt("preset_3d_combo")
                        .width(ui.available_width() - 8.0)
                        .selected_text(lang.pick(
                            state.active_preset_3d.label_ko(),
                            state.active_preset_3d.label_en(),
                        ))
                        .show_ui(ui, |ui| {
                            for p in ThermalPreset3D::ALL {
                                if ui
                                    .selectable_value(
                                        &mut state.active_preset_3d,
                                        p,
                                        lang.pick(p.label_ko(), p.label_en()),
                                    )
                                    .changed()
                                {
                                    state.push_undo_snapshot();
                                    state.scene_3d = if p == ThermalPreset3D::CpuFinnedHeatsink {
                                        ThermalScene3D::from_heatsink(&state.heatsink_params)
                                    } else {
                                        ThermalScene3D::from_preset(p)
                                    };
                                    state.sync_hidden_bodies_len();
                                    let (mn, mx) = state.scene_3d.bounds();
                                    state.camera.fit_bounds(mn, mx);
                                    state.convergence_study = None;
                                    state.doe_result = None;
                                    state.start_3d_solver_async();
                                }
                            }
                        });

                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(lang.pick("📥 Kreate에서 가져오기", "📥 Pull from Kreate"))
                            .on_hover_text(lang.pick(
                                "실행 중인 Kreate의 선택된 3D 메쉬를 즉시 가져와 열해석을 수행합니다",
                                "Pulls active 3D mesh live from running Kreate socket",
                            ))
                            .clicked()
                        {
                            state.push_undo_snapshot();
                            state.pull_from_kreate_and_solve(true);
                        }

                        #[cfg(not(target_os = "android"))]
                        if ui
                            .button(lang.pick("📂 STEP/IGES/STL 열기", "📂 Import CAD/Mesh"))
                            .on_hover_text(lang.pick(
                                "ISO 10303 STEP(.step/.stp), IGES(.iges/.igs), STL, OBJ 3D 어셈블리를 직접 불러옵니다",
                                "Imports ISO 10303 STEP (.step/.stp), IGES (.iges/.igs), STL, or OBJ assemblies",
                            ))
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("CAD / 3D Mesh", &["step", "stp", "iges", "igs", "stl", "obj"])
                                .pick_file()
                            {
                                state.load_mesh_file(&path);
                            }
                        }

                        #[cfg(target_os = "android")]
                        if ui
                            .button(lang.pick("📂 STEP/IGES/STL 열기", "📂 Import CAD/Mesh"))
                            .clicked()
                        {
                            if !crate::android_bridge::request_open_mesh_file() {
                                state.status_toast =
                                    "Android 파일 피커를 열 수 없습니다.".into();
                            }
                        }

                        egui::ComboBox::from_id_salt("cad_unit_combo")
                            .width(108.0)
                            .selected_text(lang.pick(
                                state.cad_import_unit.label_ko(),
                                state.cad_import_unit.label_en(),
                            ))
                            .show_ui(ui, |ui| {
                                for u in CadLengthUnit::ALL {
                                    ui.selectable_value(
                                        &mut state.cad_import_unit,
                                        u,
                                        lang.pick(u.label_ko(), u.label_en()),
                                    );
                                }
                            });

                        #[cfg(not(target_os = "android"))]
                        if ui
                            .button(lang.pick("💾 열화상 GLB 저장", "💾 Export GLB"))
                            .on_hover_text(lang.pick(
                                "온도 컬러맵(COLOR_0)이 입혀진 glTF 2.0(.glb) 파일로 저장하여 Kreate에서 바로 열 수 있습니다",
                                "Saves vertex-colored .glb ready to open directly in Kreate",
                            ))
                            .clicked()
                        {
                            if let Some(ref sol) = state.solution_3d {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("thermal_result.glb")
                                    .add_filter("glTF Binary", &["glb"])
                                    .save_file()
                                {
                                    let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
                                    let cols: Vec<[f32; 3]> = sol
                                        .vertex_temps_k
                                        .iter()
                                        .map(|&tk| {
                                            state.colormap.sample((tk - sol.t_min_k as f32) / span)
                                        })
                                        .collect();
                                    match export_thermal_glb(&path, &sol.combined_mesh, &cols) {
                                        Ok(()) => {
                                            state.status_toast =
                                                format!("GLB 내보내기 완료: {}", path.display());
                                        }
                                        Err(e) => state.status_toast = format!("{e}"),
                                    }
                                }
                            }
                        }

                        #[cfg(not(target_os = "android"))]
                        if ui
                            .button(lang.pick("📄 HTML 보고서", "📄 HTML Report"))
                            .on_hover_text(lang.pick(
                                "3D 열화상 스냅샷, SVG 과도/CFD 그래프, 부품 안전성 표가 포함된 엔지니어링 HTML 보고서를 저장합니다",
                                "Exports self-contained HTML engineering report with 3D snapshot & SVG charts",
                            ))
                            .clicked()
                            && state.solution_3d.is_some()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name("kthermo_report.html")
                                .add_filter("HTML Report", &["html"])
                                .save_file()
                            {
                                state.pending_html_report_path = Some(path);
                            }
                        }

                        #[cfg(not(target_os = "android"))]
                        if ui
                            .button(lang.pick("📊 CSV 내보내기", "📊 Export CSV"))
                            .on_hover_text(lang.pick(
                                "부품별 온도·열응력, 과도 T(t) 이력, CFD 유로 프로파일을 Excel 호환 UTF-8 CSV로 저장합니다",
                                "Exports thermal summary, transient T(t), and CFD slice profiles to CSV",
                            ))
                            .clicked()
                        {
                            if let Some(ref sol) = state.solution_3d {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("kthermo_results.csv")
                                    .add_filter("CSV", &["csv"])
                                    .save_file()
                                {
                                    match export_thermal_csv(&path, &state.scene_3d, sol) {
                                        Ok(()) => {
                                            state.status_toast =
                                                format!("CSV 보고서 저장 완료: {}", path.display());
                                        }
                                        Err(e) => state.status_toast = format!("{e}"),
                                    }
                                }
                            }
                        }
                    });

                    // v0.8.0 Per-Body Visibility (Hide/Show) & Quick Summary List in Tab 1 (Geometry)
                    ui.add_space(6.0);
                    ui.separator();
                    state.sync_hidden_bodies_len();
                    ui.horizontal(|ui| {
                        let bodies_hdr = if lang == Lang::Ko {
                            format!("부품 목록 ({}개 · 표시/숨김)", state.scene_3d.bodies.len())
                        } else {
                            format!("Bodies ({} · Show/Hide)", state.scene_3d.bodies.len())
                        };
                        ui.strong(bodies_hdr);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if state.hidden_bodies.iter().any(|&h| h)
                                && ui
                                    .small_button(lang.pick("모두 표시", "Show All"))
                                    .clicked()
                            {
                                state.hidden_bodies.fill(false);
                                state.mesh_dirty_gpu = true;
                            }
                        });
                    });
                    let body_t_max: Vec<Option<f64>> = state
                        .scene_3d
                        .bodies
                        .iter()
                        .map(|b| {
                            state.solution_3d.as_ref().and_then(|sol| {
                                sol.body_summaries
                                    .iter()
                                    .find(|s| s.name == b.name)
                                    .map(|s| s.t_max_k - 273.15)
                            })
                        })
                        .collect();
                    for (bi, body) in state.scene_3d.bodies.iter_mut().enumerate() {
                        let hidden = state.hidden_bodies.get(bi).copied().unwrap_or(false);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let eye_lbl = if hidden { "○" } else { "●" };
                                let eye_col = if hidden {
                                    theme::TEXT_FAINT
                                } else {
                                    theme::ACCENT_BRIGHT
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(eye_lbl).color(eye_col).strong(),
                                        )
                                        .small(),
                                    )
                                    .on_hover_text(lang.pick(
                                        "3D 뷰포트에서 이 부품 표시/숨김 전환 (내부 다이/TIM 확인용)",
                                        "Toggle visibility of this body in 3D viewport",
                                    ))
                                    .clicked()
                                {
                                    if let Some(slot) = state.hidden_bodies.get_mut(bi) {
                                        *slot = !*slot;
                                        state.mesh_dirty_gpu = true;
                                    }
                                }
                                let name_col = if hidden {
                                    Color32::from_rgb(120, 130, 145)
                                } else {
                                    theme::TEXT
                                };
                                ui.label(RichText::new(&body.name).strong().color(name_col));
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if let Some(tc) = body_t_max.get(bi).copied().flatten() {
                                            ui.label(
                                                RichText::new(format!("{tc:.1}°C"))
                                                    .size(11.0)
                                                    .monospace()
                                                    .color(Color32::from_rgb(253, 186, 116)),
                                            );
                                        }
                                        ui.label(
                                            RichText::new(format!("{:?}", body.material))
                                                .size(10.5)
                                                .color(theme::TEXT_MUTED),
                                        );
                                    },
                                );
                            });
                            if body.fixed_temperature_k.is_none()
                                && body.heat_power_w > 0.0
                                && ui
                                    .add(
                                        Slider::new(&mut body.heat_power_w, 0.1..=300.0)
                                            .text("Q [W]"),
                                    )
                                    .changed()
                            {
                                need_solve = true;
                            }
                        });
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(lang.pick(
                            "💡 팁: STEP/IGES/STL/OBJ/프로젝트 파일을 창에 드래그앤드롭하여 바로 열 수 있습니다.",
                            "Tip: Drag & drop STEP/IGES/STL/OBJ/.kthermo files directly onto the window.",
                        ))
                        .size(10.8)
                        .color(theme::TEXT_MUTED),
                    );
                    } // end Sidebar3DTab::Geometry

                    if state.sidebar_3d_tab == Sidebar3DTab::Boundary {
                    // Step 2: Beginner vs Expert Thermal Controls
                    ui.heading(lang.pick(
                        "2. 발열량 · 냉각 환경 설정",
                        "2. Heat Load & Cooling Conditions",
                    ));

                    let mut amb_c = state.scene_3d.t_ambient_k - 273.15;
                    let amb_range = if state.active_preset_3d
                        == ThermalPreset3D::JetEngineTurbineBlade
                        || amb_c > 120.0
                    {
                        -40.0..=1600.0
                    } else {
                        -20.0..=120.0
                    };
                    if ui
                        .add(
                            Slider::new(&mut amb_c, amb_range)
                                .text(lang.pick("주변 유체 온도 [°C]", "Ambient Temp [°C]")),
                        )
                        .changed()
                    {
                        state.scene_3d.t_ambient_k = amb_c + 273.15;
                        state.heatsink_params.t_ambient_k = state.scene_3d.t_ambient_k;
                        need_solve = true;
                    }

                    if state.ux_level == UxLevel::Beginner {
                        // Friendly cooling environment dropdown
                        egui::ComboBox::from_id_salt("beginner_cool_env")
                            .width(ui.available_width() - 8.0)
                            .selected_text(state.cooling_preset.label(lang))
                            .show_ui(ui, |ui| {
                                for cp in CoolingEnvironmentPreset::ALL {
                                    if ui
                                        .selectable_value(&mut state.cooling_preset, cp, cp.label(lang))
                                        .changed()
                                    {
                                        state.scene_3d.h_conv_w_m2_k = cp.effective_h();
                                        need_solve = true;
                                    }
                                }
                            });

                        // Primary heat source slider
                        if let Some(src) = state
                            .scene_3d
                            .bodies
                            .iter_mut()
                            .find(|b| b.heat_power_w > 0.0 && b.fixed_temperature_k.is_none())
                        {
                            let lbl = format!(
                                "{} {} [W]",
                                src.name,
                                lang.pick("발열량", "Heat Load")
                            );
                            if ui
                                .add(Slider::new(&mut src.heat_power_w, 1.0..=250.0).text(lbl))
                                .changed()
                            {
                                state.heatsink_params.heat_load_w = src.heat_power_w;
                                need_solve = true;
                            }
                        }

                        // Parametric Heatsink Quick Designer when CPU Heatsink preset is active
                        if state.active_preset_3d == ThermalPreset3D::CpuFinnedHeatsink {
                            ui.add_space(6.0);
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "🛠 방열판 형상 마법사 (Kreate 연동)",
                                        "🛠 Parametric Heatsink Wizard",
                                    ))
                                    .strong(),
                                );
                                let mut rebuild_hs = false;
                                rebuild_hs |= ui
                                    .add(
                                        Slider::new(&mut state.heatsink_params.fin_count, 3..=28)
                                            .text(lang.pick("방열핀 개수", "Fin Count")),
                                    )
                                    .changed();
                                let mut fh_mm = state.heatsink_params.fin_height_m * 1e3;
                                if ui
                                    .add(
                                        Slider::new(&mut fh_mm, 10.0..=65.0)
                                            .text(lang.pick("핀 높이 [mm]", "Fin Height [mm]")),
                                    )
                                    .changed()
                                {
                                    state.heatsink_params.fin_height_m = fh_mm * 1e-3;
                                    rebuild_hs = true;
                                }
                                ui.horizontal(|ui| {
                                    ui.label(lang.pick("방열판 재질:", "Material:"));
                                    if ui
                                        .selectable_value(
                                            &mut state.heatsink_params.material,
                                            SolidMaterialId::Aluminum6063,
                                            lang.pick("알루미늄 6063", "Aluminum"),
                                        )
                                        .changed()
                                    {
                                        rebuild_hs = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut state.heatsink_params.material,
                                            SolidMaterialId::CopperC10200,
                                            lang.pick("무산소 구리", "Copper"),
                                        )
                                        .changed()
                                    {
                                        rebuild_hs = true;
                                    }
                                });

                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .button(lang.pick(
                                            "⚡ 최적 핀 자동설계",
                                            "⚡ Auto-Optimize Fins",
                                        ))
                                        .clicked()
                                    {
                                        let (opt, _r) = optimize_heatsink(&state.heatsink_params);
                                        state.heatsink_params = opt;
                                        rebuild_hs = true;
                                    }
                                    if ui
                                        .button(lang.pick(
                                            "🔁 3D 폐루프 최적화",
                                            "🔁 3D Closed-Loop Opt",
                                        ))
                                        .on_hover_text(lang.pick(
                                            "실제 3D FVM(+CFD) 반복 해석으로 목표 온도(75°C) 이내 최소 질량 방열판을 탐색하고, Kreate 연결 시 자동 동기화합니다",
                                            "Runs iterative 3D FVM+CFD search targeting <=75°C and syncs to Kreate if live",
                                        ))
                                        .clicked()
                                    {
                                        match closed_loop_heatsink_optimize(
                                            &state.heatsink_params,
                                            348.15,
                                            None,
                                            state.scene_3d.cfd.enabled,
                                        ) {
                                            Ok(opt) => {
                                                state.heatsink_params = opt.best_params;
                                                state.scene_3d = opt.best_scene;
                                                let t_pk = opt.best_solution.t_max_k - 273.15;
                                                let n_it = opt.iterations.len();
                                                state.solution_3d = Some(Arc::new(opt.best_solution));
                                                state.mesh_dirty_gpu = true;
                                                let (mn, mx) = state.scene_3d.bounds();
                                                state.camera.fit_bounds(mn, mx);
                                                let pushed = discover_kreate()
                                                    .and_then(|ep| {
                                                        push_heatsink_to_kreate(
                                                            &ep,
                                                            &state.heatsink_params,
                                                        )
                                                        .ok()
                                                    })
                                                    .is_some();
                                                state.status_toast = format!(
                                                    "3D 폐루프 최적화 완료 ({n_it}회 평가): 핀 {}개, 높이 {:.0}mm, 최고온도 {:.1}°C{}",
                                                    state.heatsink_params.fin_count,
                                                    state.heatsink_params.fin_height_m * 1e3,
                                                    t_pk,
                                                    if pushed { " → Kreate 자동 전송됨!" } else { "" }
                                                );
                                            }
                                            Err(e) => {
                                                state.status_toast = format!("폐루프 최적화 오류: {e}");
                                            }
                                        }
                                    }
                                    if ui
                                        .button(lang.pick(
                                            "🚀 Kreate로 생성",
                                            "🚀 Push to Kreate",
                                        ))
                                        .clicked()
                                    {
                                        if let Some(ep) = discover_kreate() {
                                            match push_heatsink_to_kreate(&ep, &state.heatsink_params) {
                                                Ok(_) => {
                                                    state.status_toast = lang
                                                        .pick(
                                                            "Kreate 뷰포트에 3D 방열판 어셈블리를 생성했습니다!",
                                                            "Created 3D heatsink assembly in Kreate!",
                                                        )
                                                        .into();
                                                }
                                                Err(e) => state.status_toast = e,
                                            }
                                        } else {
                                            state.status_toast = lang
                                                .pick(
                                                    "실행 중인 Kreate가 없습니다. 먼저 Kreate를 실행해주세요.",
                                                    "Kreate is not running. Launch Kreate first.",
                                                )
                                                .into();
                                        }
                                    }
                                });

                                if rebuild_hs {
                                    let keep_h = state.scene_3d.h_conv_w_m2_k;
                                    state.scene_3d =
                                        ThermalScene3D::from_heatsink(&state.heatsink_params);
                                    state.scene_3d.h_conv_w_m2_k = keep_h;
                                    let (mn, mx) = state.scene_3d.bounds();
                                    state.camera.fit_bounds(mn, mx);
                                    need_solve = true;
                                }
                            });
                        }
                    } else {
                        // Expert Mode Controls
                        need_solve |= ui
                            .add(
                                Slider::new(&mut state.scene_3d.h_conv_w_m2_k, 2.0..=3000.0)
                                    .logarithmic(true)
                                    .text(lang.pick("대류계수 h [W/m²·K]", "h_conv [W/m²·K]")),
                            )
                            .changed();
                        need_solve |= ui
                            .add(
                                Slider::new(&mut state.scene_3d.grid_resolution, 16..=104)
                                    .text(lang.pick("FVM 격자 해상도", "Grid Resolution")),
                            )
                            .changed();
                        ui.horizontal(|ui| {
                            need_solve |= ui
                                .checkbox(
                                    &mut state.scene_3d.enable_radiation,
                                    lang.pick("비선형 T⁴ 복사", "T⁴ Radiation"),
                                )
                                .changed();
                            need_solve |= ui
                                .checkbox(
                                    &mut state.scene_3d.insulate_bottom,
                                    lang.pick("하단 단열(-Z)", "Adiabatic -Z"),
                                )
                                .changed();
                        });

                        // Steady vs Transient Crank-Nicolson
                        let mut is_transient = state.scene_3d.transient_duration_s > 0.0;
                        if ui
                            .checkbox(
                                &mut is_transient,
                                lang.pick(
                                    "과도 열해석 (Crank-Nicolson 시간적분)",
                                    "Transient Analysis (Crank-Nicolson)",
                                ),
                            )
                            .changed()
                        {
                            state.scene_3d.transient_duration_s =
                                if is_transient { 60.0 } else { 0.0 };
                            need_solve = true;
                        }
                        if is_transient {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::DragValue::new(&mut state.scene_3d.transient_duration_s)
                                        .range(2.0..=3600.0)
                                        .prefix("t_end="),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut state.scene_3d.transient_dt_s)
                                        .range(0.2..=120.0)
                                        .prefix("dt="),
                                );
                                if ui.button(lang.pick("재계산", "Run")).clicked() {
                                    need_solve = true;
                                }
                            });
                        }

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(lang.pick(
                                "부품별 물성 & 열경계조건",
                                "Per-Body Materials & BCs",
                            ))
                            .strong(),
                        );
                        for (bi, body) in state.scene_3d.bodies.iter_mut().take(8).enumerate() {
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.strong(&body.name);
                                    egui::ComboBox::from_id_salt(("body_mat", bi))
                                        .width(155.0)
                                        .selected_text(format!("{:?}", body.material))
                                        .show_ui(ui, |ui| {
                                            for &m in &SolidMaterialId::PRESETS {
                                                if ui
                                                    .selectable_value(
                                                        &mut body.material,
                                                        m,
                                                        format!("{m:?}"),
                                                    )
                                                    .changed()
                                                {
                                                    body.custom_material = None;
                                                    need_solve = true;
                                                }
                                            }
                                            if ui
                                                .selectable_value(
                                                    &mut body.material,
                                                    SolidMaterialId::Custom,
                                                    lang.pick("Custom (직접 입력)", "Custom"),
                                                )
                                                .changed()
                                            {
                                                if body.custom_material.is_none() {
                                                    body.custom_material = Some(SolidMaterial::preset(
                                                        SolidMaterialId::Aluminum6063,
                                                    ));
                                                }
                                                need_solve = true;
                                            }
                                        });
                                });
                                if body.material == SolidMaterialId::Custom {
                                    let cm = body.custom_material.get_or_insert_with(|| {
                                        SolidMaterial::preset(SolidMaterialId::Aluminum6063)
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut cm.k_300_w_m_k)
                                                    .range(0.02..=2500.0)
                                                    .speed(1.0)
                                                    .prefix("k_xy=")
                                                    .suffix(" W/mK"),
                                            )
                                            .changed()
                                        {
                                            need_solve = true;
                                        }
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut cm.anisotropy_z_ratio)
                                                    .range(0.01..=5.0)
                                                    .speed(0.02)
                                                    .prefix("k_z/k_xy="),
                                            )
                                            .changed()
                                        {
                                            need_solve = true;
                                        }
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut cm.emissivity)
                                                    .range(0.02..=0.99)
                                                    .speed(0.01)
                                                    .prefix("ε="),
                                            )
                                            .changed()
                                        {
                                            need_solve = true;
                                        }
                                        let mut tmax_c = cm.max_service_t_k - 273.15;
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut tmax_c)
                                                    .range(40.0..=1500.0)
                                                    .speed(1.0)
                                                    .prefix("T_lim=")
                                                    .suffix("°C"),
                                            )
                                            .changed()
                                        {
                                            cm.max_service_t_k = tmax_c + 273.15;
                                            need_solve = true;
                                        }
                                    });
                                } else {
                                    let eff = body.effective_material();
                                    if (eff.anisotropy_z_ratio - 1.0).abs() > 0.02 {
                                        ui.label(
                                            RichText::new(format!(
                                                "이방성 k_xy={:.1} / k_z={:.1} W/(m·K)",
                                                eff.k_300_w_m_k,
                                                eff.k_300_w_m_k * eff.anisotropy_z_ratio
                                            ))
                                            .size(10.5)
                                            .color(theme::TEXT_MUTED),
                                        );
                                    }
                                }
                                if let Some(ref mut tf) = body.fixed_temperature_k {
                                    let mut tc = *tf - 273.15;
                                    if ui
                                        .add(
                                            Slider::new(&mut tc, -40.0..=500.0)
                                                .text("Dirichlet T [°C]"),
                                        )
                                        .changed()
                                    {
                                        *tf = tc + 273.15;
                                        need_solve = true;
                                    }
                                } else if ui
                                    .add(
                                        Slider::new(&mut body.heat_power_w, 0.0..=300.0)
                                            .text("Q [W]"),
                                    )
                                    .changed()
                                {
                                    need_solve = true;
                                }
                            });
                        }
                    }

                    // --- v0.2.0 / v0.5.0: Quick Transient Animation & Pulsed/PWM Schedule Toggle ---
                    ui.add_space(4.0);
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        let is_trans = state.scene_3d.transient_duration_s > 1e-4;
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(lang.pick("⏱ 해석 모드:", "⏱ Mode:"));
                            if ui
                                .selectable_label(!is_trans, lang.pick("정상 상태", "Steady"))
                                .clicked()
                                && is_trans
                            {
                                state.scene_3d.transient_duration_s = 0.0;
                                state.transient_playing = false;
                                need_solve = true;
                            }
                            if ui
                                .selectable_label(is_trans, lang.pick("과도 승온 (0→60s)", "Transient (0→60s)"))
                                .clicked()
                                && !is_trans
                            {
                                state.scene_3d.transient_duration_s = 60.0;
                                state.scene_3d.transient_dt_s = 2.0;
                                state.scene_3d.initial_temperature_k = state.scene_3d.t_ambient_k;
                                need_solve = true;
                            }
                        });
                        if state.scene_3d.transient_duration_s > 1e-4 {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(lang.pick("발열 스케줄:", "Load:"));
                                for (idx, lbl) in [
                                    (0usize, lang.pick("일정 발열", "Constant")),
                                    (1, lang.pick("스텝 펄스(0→20s)", "Step (0→20s)")),
                                    (2, lang.pick("주기 PWM(50%)", "PWM (50%)")),
                                ] {
                                    if ui
                                        .selectable_value(&mut state.transient_profile_idx, idx, lbl)
                                        .changed()
                                    {
                                        let prof = match idx {
                                            1 => HeatLoadProfile::StepPulse {
                                                t_on_s: 0.0,
                                                t_off_s: 20.0,
                                                off_fraction: 0.0,
                                            },
                                            2 => HeatLoadProfile::PeriodicPwm {
                                                period_s: 12.0,
                                                duty_cycle: 0.5,
                                                low_fraction: 0.1,
                                            },
                                            _ => HeatLoadProfile::Constant,
                                        };
                                        for b in &mut state.scene_3d.bodies {
                                            if b.heat_power_w > 0.0 {
                                                b.load_profile = prof.clone();
                                            }
                                        }
                                        need_solve = true;
                                    }
                                }
                            });
                        }
                    });

                    // --- v0.2.0: Conjugate 1D/3D Channel CFD & Pressure-Drop Panel ---
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        let mut cfd_on = state.scene_3d.cfd.enabled;
                        if ui
                            .checkbox(
                                &mut cfd_on,
                                RichText::new(lang.pick(
                                    "🌊 간이 CFD 채널 유동·압력강하 연동",
                                    "🌊 Conjugate Channel CFD & ΔP",
                                ))
                                .strong(),
                            )
                            .changed()
                        {
                            state.scene_3d.cfd.enabled = cfd_on;
                            state.scene_3d.cfd.t_inlet_k = state.scene_3d.t_ambient_k;
                            if cfd_on {
                                state.show_cfd_arrows = true;
                            }
                            need_solve = true;
                        }
                        if state.scene_3d.cfd.enabled {
                            ui.horizontal(|ui| {
                                ui.label(lang.pick("냉각 유체:", "Fluid:"));
                                for (fl, lbl) in [
                                    (FluidKind::Air, lang.pick("공기 (Air)", "Air")),
                                    (FluidKind::Water, lang.pick("물 (Water)", "Water")),
                                ] {
                                    if ui
                                        .selectable_value(&mut state.scene_3d.cfd.fluid, fl, lbl)
                                        .changed()
                                    {
                                        need_solve = true;
                                    }
                                }
                            });
                            egui::ComboBox::from_id_salt("cfd_axis_combo")
                                .width(ui.available_width() - 8.0)
                                .selected_text(lang.pick(
                                    state.scene_3d.cfd.axis.label_ko(),
                                    state.scene_3d.cfd.axis.label_en(),
                                ))
                                .show_ui(ui, |ui| {
                                    for ax in CfdFlowAxis::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut state.scene_3d.cfd.axis,
                                                ax,
                                                lang.pick(ax.label_ko(), ax.label_en()),
                                            )
                                            .changed()
                                        {
                                            need_solve = true;
                                        }
                                    }
                                });
                            if ui
                                .add(
                                    Slider::new(&mut state.scene_3d.cfd.inlet_velocity_m_s, 0.2..=15.0)
                                        .text(lang.pick("입구 유속 [m/s]", "Inlet u [m/s]")),
                                )
                                .changed()
                            {
                                need_solve = true;
                            }
                            let mut clr_mm = state.scene_3d.cfd.duct_clearance_m * 1e3;
                            if ui
                                .add(
                                    Slider::new(&mut clr_mm, 1.0..=20.0)
                                        .text(lang.pick("덕트 간극 [mm]", "Shroud Gap [mm]")),
                                )
                                .changed()
                            {
                                state.scene_3d.cfd.duct_clearance_m = clr_mm * 1e-3;
                                need_solve = true;
                            }
                        }
                    });

                    // --- v0.2.0: Contact Thermal Resistance (TIM) & Per-Face BCs ---
                    egui::CollapsingHeader::new(
                        RichText::new(lang.pick(
                            "⚙ 접촉열저항(TIM) & 면별 경계조건",
                            "⚙ Contact Resistance & Face BCs",
                        ))
                        .strong(),
                    )
                    .default_open(state.ux_level == UxLevel::Expert)
                    .show(ui, |ui| {
                        let mut rc_mm2 = state.scene_3d.default_contact_resistance_m2_k_w * 1e6;
                        if ui
                            .add(
                                Slider::new(&mut rc_mm2, 0.0..=500.0)
                                    .text(lang.pick("계면 R''_c [mm²·K/W]", "Contact R''_c")),
                            )
                            .changed()
                        {
                            state.scene_3d.default_contact_resistance_m2_k_w = rc_mm2 * 1e-6;
                            need_solve = true;
                        }
                        ui.horizontal_wrapped(|ui| {
                            for (lbl, val) in [
                                (lang.pick("이상접촉(0)", "Ideal(0)"), 0.0),
                                (lang.pick("TIM(25)", "TIM(25)"), 25e-6),
                                (lang.pick("건조금속(200)", "Dry(200)"), 200e-6),
                            ] {
                                if ui.small_button(lbl).clicked() {
                                    state.scene_3d.default_contact_resistance_m2_k_w = val;
                                    need_solve = true;
                                }
                            }
                        });

                        ui.separator();
                        ui.label(
                            RichText::new(lang.pick(
                                "면별 경계조건 추가 (열유속 / 고정온도 / 대류 / 단열)",
                                "Add Per-Face BC (Flux / Fixed T / Conv / Adiabatic)",
                            ))
                            .size(11.5)
                            .color(Color32::from_rgb(165, 185, 215)),
                        );
                        ui.horizontal_wrapped(|ui| {
                            egui::ComboBox::from_id_salt("bc_side_combo")
                                .width(108.0)
                                .selected_text(lang.pick(
                                    state.new_bc_side.label_ko(),
                                    state.new_bc_side.label_en(),
                                ))
                                .show_ui(ui, |ui| {
                                    for side in FaceSide::ALL {
                                        ui.selectable_value(
                                            &mut state.new_bc_side,
                                            side,
                                            lang.pick(side.label_ko(), side.label_en()),
                                        );
                                    }
                                });
                            let kind_labels = [
                                lang.pick("열유속 [W/m²]", "Heat Flux [W/m²]"),
                                lang.pick("고정온도 [°C]", "Fixed T [°C]"),
                                lang.pick("대류 h [W/m²K]", "Conv h [W/m²K]"),
                                lang.pick("단열 (q''=0)", "Adiabatic"),
                            ];
                            egui::ComboBox::from_id_salt("bc_kind_combo")
                                .width(118.0)
                                .selected_text(kind_labels[state.new_bc_kind_idx.min(3)])
                                .show_ui(ui, |ui| {
                                    for (idx, lbl) in kind_labels.iter().enumerate() {
                                        if ui
                                            .selectable_value(&mut state.new_bc_kind_idx, idx, *lbl)
                                            .changed()
                                        {
                                            state.new_bc_value = match idx {
                                                0 => 5_000.0,
                                                1 => 22.0,
                                                2 => 65.0,
                                                _ => 0.0,
                                            };
                                        }
                                    }
                                });
                        });
                        if state.new_bc_kind_idx != 3 {
                            let range = match state.new_bc_kind_idx {
                                0 => -20_000.0..=50_000.0,
                                1 => -20.0..=300.0,
                                _ => 1.0..=1_000.0,
                            };
                            ui.add(Slider::new(&mut state.new_bc_value, range).text(lang.pick("값", "Val")));
                        }
                        if ui
                            .button(lang.pick("+ 면 경계조건 적용", "+ Apply Face BC"))
                            .clicked()
                        {
                            let kind = match state.new_bc_kind_idx {
                                0 => FaceBoundaryKind::HeatFlux {
                                    q_w_m2: state.new_bc_value,
                                },
                                1 => FaceBoundaryKind::FixedTemp {
                                    t_k: state.new_bc_value + 273.15,
                                },
                                2 => FaceBoundaryKind::Convection {
                                    h_w_m2_k: state.new_bc_value.max(0.5),
                                    t_amb_k: state.scene_3d.t_ambient_k,
                                },
                                _ => FaceBoundaryKind::Adiabatic,
                            };
                            state.scene_3d.face_bcs.push(FaceBoundaryPatch {
                                body_name: None,
                                side: state.new_bc_side,
                                kind,
                            });
                            need_solve = true;
                        }
                        let mut remove_idx = None;
                        for (idx, bc) in state.scene_3d.face_bcs.iter().enumerate() {
                            ui.horizontal(|ui| {
                                let desc = match bc.kind {
                                    FaceBoundaryKind::HeatFlux { q_w_m2 } => {
                                        format!("q''={q_w_m2:.0} W/m²")
                                    }
                                    FaceBoundaryKind::FixedTemp { t_k } => {
                                        format!("T={:.1}°C", t_k - 273.15)
                                    }
                                    FaceBoundaryKind::Convection { h_w_m2_k, .. } => {
                                        format!("h={h_w_m2_k:.0}")
                                    }
                                    FaceBoundaryKind::Adiabatic => "단열".into(),
                                };
                                ui.monospace(format!(
                                    "{} · {}",
                                    lang.pick(bc.side.label_ko(), bc.side.label_en()),
                                    desc
                                ));
                                if ui.small_button("✕").clicked() {
                                    remove_idx = Some(idx);
                                }
                            });
                        }
                        if let Some(ri) = remove_idx {
                            state.scene_3d.face_bcs.remove(ri);
                            need_solve = true;
                        }
                    });
                    } // end Sidebar3DTab::Boundary

                    if need_solve {
                        state.request_solve_debounced();
                    }

                    // Step 3: Results & Diagnostics Card (Tabs 3 & 4: Analysis / Verify)
                    if matches!(
                        state.sidebar_3d_tab,
                        Sidebar3DTab::Analysis | Sidebar3DTab::Verify
                    ) {
                    if let Some(ref sol) = state.solution_3d.clone() {
                        if state.sidebar_3d_tab == Sidebar3DTab::Analysis {
                        ui.heading(lang.pick("3. 해석 요약 및 진단", "3. Results & Audit"));

                        // v0.5.0 Automated Design Criteria Verdict Banner (PASS / MARGINAL / FAIL)
                        let (verdict_bg, verdict_border, verdict_fg, verdict_icon) =
                            match sol.spec_audit.overall {
                                AuditVerdict::Pass => (
                                    Color32::from_rgb(16, 48, 32),
                                    Color32::from_rgb(34, 197, 94),
                                    Color32::from_rgb(134, 239, 172),
                                    "✅",
                                ),
                                AuditVerdict::Marginal => (
                                    Color32::from_rgb(56, 40, 14),
                                    Color32::from_rgb(245, 158, 11),
                                    Color32::from_rgb(253, 224, 71),
                                    "⚠",
                                ),
                                AuditVerdict::Fail => (
                                    Color32::from_rgb(58, 18, 22),
                                    Color32::from_rgb(239, 68, 68),
                                    Color32::from_rgb(252, 165, 165),
                                    "❌",
                                ),
                            };
                        egui::Frame::NONE
                            .fill(verdict_bg)
                            .stroke(Stroke::new(1.2, verdict_border))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{verdict_icon} {}",
                                            lang.pick(
                                                sol.spec_audit.overall.label_ko(),
                                                sol.spec_audit.overall.label_en(),
                                            )
                                        ))
                                        .strong()
                                        .size(12.5)
                                        .color(verdict_fg),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "마진 {:+.1}°C | 응력 FoS {:.2}",
                                            sol.spec_audit.min_temp_margin_c,
                                            sol.spec_audit.min_stress_fos.min(99.9)
                                        ))
                                        .size(11.0)
                                        .color(Color32::from_rgb(220, 232, 245)),
                                    );
                                });
                                for chk in &sol.spec_audit.checks {
                                    let icon = match chk.verdict {
                                        AuditVerdict::Pass => "✅",
                                        AuditVerdict::Marginal => "⚠",
                                        AuditVerdict::Fail => "❌",
                                    };
                                    ui.label(
                                        RichText::new(format!(
                                            "{icon} {}: {} ({})",
                                            lang.pick(&chk.name_ko, &chk.name_en),
                                            chk.measured,
                                            chk.requirement
                                        ))
                                        .size(10.8)
                                        .color(Color32::from_rgb(205, 218, 235)),
                                    );
                                }
                            });
                        ui.add_space(4.0);

                        ui.columns(3, |cols| {
                            metric_box(
                                &mut cols[0],
                                lang.pick("최고 온도", "Peak T"),
                                &format!("{:.1} °C", sol.t_max_k - 273.15),
                                Color32::from_rgb(252, 125, 82),
                            );
                            metric_box(
                                &mut cols[1],
                                lang.pick("최저 온도", "Min T"),
                                &format!("{:.1} °C", sol.t_min_k - 273.15),
                                Color32::from_rgb(96, 185, 255),
                            );
                            metric_box(
                                &mut cols[2],
                                lang.pick("열저항 R_ja", "R_theta"),
                                &sol.r_theta_ja_k_w
                                    .map(|r| format!("{r:.3} K/W"))
                                    .unwrap_or_else(|| "-".into()),
                                Color32::from_rgb(110, 231, 183),
                            );
                        });

                        if let Some(ref cfd) = sol.cfd_result {
                            ui.add_space(4.0);
                            ui.columns(3, |cols| {
                                metric_box(
                                    &mut cols[0],
                                    lang.pick("압력강하 ΔP", "CFD ΔP"),
                                    &format!("{:.1} Pa", cfd.pressure_drop_pa),
                                    theme::ACCENT_BRIGHT,
                                );
                                metric_box(
                                    &mut cols[1],
                                    lang.pick("출구 유체온도", "T_fluid,out"),
                                    &format!("{:.1} °C", cfd.t_outlet_k - 273.15),
                                    Color32::from_rgb(251, 146, 60),
                                );
                                metric_box(
                                    &mut cols[2],
                                    lang.pick("평균 h / 팬동력", "h_avg / W"),
                                    &format!("{:.0} / {:.3}W", cfd.mean_h_w_m2_k, cfd.pumping_power_w),
                                    Color32::from_rgb(167, 139, 250),
                                );
                            });
                            ui.label(
                                RichText::new(lang.pick(&cfd.regime_ko, &cfd.regime_en))
                                    .size(11.5)
                                    .color(theme::INFO),
                            );
                        }

                        if sol.transient_frames.len() >= 2 {
                            ui.add_space(4.0);
                            draw_playback_controls(ui, state, lang, true);
                            let probe = state
                                .picked_point
                                .as_ref()
                                .and_then(|p| probe_temperature_series(sol, p));
                            if let Some(t) = draw_transient_curve(
                                ui,
                                &sol.transient_frames,
                                lang,
                                Some(state.transient_time_s),
                                probe.as_deref(),
                            ) {
                                state.transient_playing = false;
                                state.set_transient_time(t);
                            }
                            if probe.is_none() {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "표면을 클릭해 프로브를 고정하면 해당 지점의 T(t) 곡선이 함께 표시됩니다.",
                                        "Click the surface to pin a probe and overlay its T(t) curve.",
                                    ))
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                                );
                            }
                        }

                        // v0.5.0 Virtual Thermocouple Probes & 1D Spatial Line Profile T(x/y/z)
                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(lang.pick(
                            "◎ 가상 열전대 프로브 & 1D 온도 분포 T(x/y/z)",
                            "◎ Virtual Thermocouples & 1D Line Profile",
                        ))
                        .default_open(false)
                        .show(ui, |ui| {
                            if !sol.probe_readings.is_empty() {
                                egui::Grid::new("probe_readings_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("TC");
                                        ui.strong("Pos [mm]");
                                        ui.strong("T [°C]");
                                        ui.end_row();
                                        for pr in &sol.probe_readings {
                                            ui.monospace(&pr.name);
                                            ui.monospace(format!(
                                                "({:.1},{:.1},{:.1})",
                                                pr.pos_m[0] * 1e3,
                                                pr.pos_m[1] * 1e3,
                                                pr.pos_m[2] * 1e3
                                            ));
                                            ui.label(
                                                RichText::new(format!("{:.2}°C", pr.t_c))
                                                    .strong()
                                                    .color(Color32::from_rgb(252, 165, 110)),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            }
                            ui.horizontal_wrapped(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut state.new_probe_name)
                                        .desired_width(68.0),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut state.new_probe_mm[0])
                                        .speed(1.0)
                                        .prefix("X="),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut state.new_probe_mm[1])
                                        .speed(1.0)
                                        .prefix("Y="),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut state.new_probe_mm[2])
                                        .speed(1.0)
                                        .prefix("Z="),
                                );
                                if ui.small_button(lang.pick("+ 프로브 추가", "+ Add")).clicked() {
                                    let name = if state.new_probe_name.trim().is_empty() {
                                        format!("TC{}", state.scene_3d.probes.len() + 1)
                                    } else {
                                        state.new_probe_name.trim().to_string()
                                    };
                                    state.push_undo_snapshot();
                                    state.scene_3d.probes.push(ThermalProbe {
                                        name,
                                        pos_m: [
                                            state.new_probe_mm[0] * 1e-3,
                                            state.new_probe_mm[1] * 1e-3,
                                            state.new_probe_mm[2] * 1e-3,
                                        ],
                                    });
                                    state.start_3d_solver_async();
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(lang.pick("1D 축:", "Line Axis:"));
                                for (ax, lbl) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                                    ui.selectable_value(&mut state.line_profile_axis, ax, lbl);
                                }
                            });
                            let axis_lbl = match state.line_profile_axis {
                                1 => "Y",
                                2 => "Z",
                                _ => "X",
                            };
                            let pts = sample_line_profile(sol, state.line_profile_axis, 0.5, 0.5, 36);
                            draw_line_profile_chart(ui, &pts, axis_lbl, lang);
                        });

                        // v0.5.0 ASME V&V 20 Multi-Grid Mesh Convergence Verification (GCI)
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .button(lang.pick(
                                    "📐 격자 수렴성 검증 (GCI)",
                                    "📐 Mesh Convergence (GCI)",
                                ))
                                .on_hover_text(lang.pick(
                                    "ASME V&V 20 기준 Coarse→Medium→Fine 3단계 격자 독립성 검증 및 Richardson 외삽을 수행합니다",
                                    "Runs ASME V&V 20 Coarse->Medium->Fine mesh independence study & Richardson extrapolation",
                                ))
                                .clicked()
                            {
                                state.start_mesh_convergence_async();
                            }
                        });
                        if let Some(ref gci) = state.convergence_study {
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                let col = if gci.converged {
                                    Color32::from_rgb(110, 231, 183)
                                } else {
                                    Color32::from_rgb(253, 224, 71)
                                };
                                ui.label(
                                    RichText::new(lang.pick(&gci.summary_ko, &gci.summary_en))
                                        .size(11.2)
                                        .strong()
                                        .color(col),
                                );
                                egui::Grid::new("gci_conv_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("Res");
                                        ui.strong("DOFs");
                                        ui.strong("T_max");
                                        ui.strong("R_θ");
                                        ui.strong("ms");
                                        ui.end_row();
                                        for pt in &gci.points {
                                            ui.monospace(format!("{}", pt.grid_resolution));
                                            ui.monospace(format!("{}", pt.active_dofs));
                                            ui.monospace(format!("{:.2}°C", pt.t_max_c));
                                            ui.monospace(
                                                pt.r_theta_ja_k_w
                                                    .map(|r| format!("{r:.3}"))
                                                    .unwrap_or_else(|| "-".into()),
                                            );
                                            ui.monospace(format!("{:.0}", pt.solve_time_ms));
                                            ui.end_row();
                                        }
                                    });
                            });
                        }
                        } // end Analysis part 1

                        if state.sidebar_3d_tab == Sidebar3DTab::Verify {
                        // v0.6.0 IEC 60747-15 / JEDEC JESD51 Thermal Resistance & Psi_JT Report Card
                        if let Some(ref jm) = sol.jedec_metrics {
                            ui.add_space(4.0);
                            egui::CollapsingHeader::new(lang.pick(
                                "◈ IEC/JEDEC JESD51 열저항 규격 (θ_JA · θ_JC · Ψ_JT)",
                                "◈ IEC/JEDEC JESD51 Thermal Metrics (θ_JA · Ψ_JT)",
                            ))
                            .default_open(true)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} | {}",
                                        jm.environment_std, jm.qualified_grade
                                    ))
                                    .size(10.8)
                                    .color(Color32::from_rgb(147, 197, 253)),
                                );
                                egui::Grid::new("jedec_metrics_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("θ_JA");
                                        ui.monospace(format!("{:.3} K/W", jm.theta_ja_k_w));
                                        ui.strong("Ψ_JT");
                                        ui.label(
                                            RichText::new(format!("{:.3} K/W", jm.psi_jt_k_w))
                                                .strong()
                                                .color(Color32::from_rgb(252, 165, 110)),
                                        );
                                        ui.end_row();
                                        ui.strong("θ_JC,top");
                                        ui.monospace(format!("{:.3} K/W", jm.theta_jc_top_k_w));
                                        ui.strong("Ψ_JB");
                                        ui.monospace(format!("{:.3} K/W", jm.psi_jb_k_w));
                                        ui.end_row();
                                        ui.strong("θ_JB");
                                        ui.monospace(format!("{:.3} K/W", jm.theta_jb_k_w));
                                        ui.strong("P_max");
                                        ui.label(
                                            RichText::new(format!(
                                                "{:.1} W ({:+.0}%)",
                                                jm.p_max_at_ambient_w, jm.power_headroom_pct
                                            ))
                                            .strong()
                                            .color(if jm.power_headroom_pct >= 0.0 {
                                                Color32::from_rgb(110, 231, 183)
                                            } else {
                                                theme::DANGER
                                            }),
                                        );
                                        ui.end_row();
                                    });
                                ui.monospace(format!(
                                    "T_J={:.1}°C | T_C,top={:.1}°C | T_B={:.1}°C",
                                    jm.t_junction_c, jm.t_case_top_c, jm.t_board_c
                                ));
                                draw_jedec_derating_chart(ui, jm, lang);
                                #[cfg(not(target_os = "android"))]
                                if ui
                                    .small_button(lang.pick(
                                        "💾 JEDEC JESD51 CSV 저장",
                                        "💾 Export JEDEC CSV",
                                    ))
                                    .clicked()
                                {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_file_name("kthermo_jedec_jesd51.csv")
                                        .add_filter("CSV", &["csv"])
                                        .save_file()
                                    {
                                        match export_jedec_csv(&path, &state.scene_3d, jm) {
                                            Ok(_) => {
                                                state.status_toast = format!(
                                                    "JEDEC JESD51 CSV 저장 완료: {}",
                                                    path.display()
                                                );
                                            }
                                            Err(e) => state.status_toast = format!("{e}"),
                                        }
                                    }
                                }
                            });
                        }
                        } // end Verify part 1

                        if state.sidebar_3d_tab == Sidebar3DTab::Analysis {
                        // v0.6.0 Multi-Scenario DOE Comparison Matrix (Parallel Rayon Solver)
                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(lang.pick(
                            "▤ 다중 시나리오 DOE 비교 매트릭스 (파레토 분석)",
                            "▤ Multi-Scenario DOE Matrix (Pareto Trade-Off)",
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                egui::ComboBox::from_id_salt("doe_template_combo")
                                    .width(185.0)
                                    .selected_text(lang.pick(
                                        state.doe_template.label_ko(),
                                        state.doe_template.label_en(),
                                    ))
                                    .show_ui(ui, |ui| {
                                        for t in DoeTemplate::ALL {
                                            ui.selectable_value(
                                                &mut state.doe_template,
                                                t,
                                                lang.pick(t.label_ko(), t.label_en()),
                                            );
                                        }
                                    });
                                if ui
                                    .button(lang.pick("▶ DOE 실행", "▶ Run DOE"))
                                    .clicked()
                                {
                                    state.start_doe_matrix_async();
                                }
                            });
                            if let Some(ref doe) = state.doe_result.clone() {
                                ui.label(
                                    RichText::new(lang.pick(&doe.summary_ko, &doe.summary_en))
                                        .size(10.8)
                                        .strong()
                                        .color(Color32::from_rgb(147, 197, 253)),
                                );
                                draw_doe_comparison_chart(ui, doe, lang);
                                egui::Grid::new("doe_matrix_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong(lang.pick("시나리오", "Case"));
                                        ui.strong("T_max");
                                        ui.strong("θ_JA");
                                        ui.strong(lang.pick("판정", "Audit"));
                                        ui.end_row();
                                        for r in &doe.rows {
                                            ui.monospace(format!(
                                                "{}{}",
                                                r.name,
                                                if r.is_pareto_optimal { " ★" } else { "" }
                                            ));
                                            ui.monospace(format!("{:.1}°C", r.t_max_c));
                                            ui.monospace(
                                                r.r_theta_ja_k_w
                                                    .map(|v| format!("{v:.2}"))
                                                    .unwrap_or_else(|| "-".into()),
                                            );
                                            let v_col = match r.verdict {
                                                AuditVerdict::Pass => {
                                                    theme::SUCCESS
                                                }
                                                AuditVerdict::Marginal => {
                                                    Color32::from_rgb(250, 204, 21)
                                                }
                                                AuditVerdict::Fail => {
                                                    theme::DANGER
                                                }
                                            };
                                            ui.label(
                                                RichText::new(r.verdict.label_en())
                                                    .strong()
                                                    .color(v_col),
                                            );
                                            ui.end_row();
                                        }
                                    });
                                #[cfg(not(target_os = "android"))]
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .small_button(lang.pick("💾 DOE HTML 보고서", "💾 DOE HTML"))
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_file_name("kthermo_doe_report.html")
                                            .add_filter("HTML", &["html"])
                                            .save_file()
                                        {
                                            match export_doe_html(&path, doe) {
                                                Ok(_) => {
                                                    state.status_toast = format!(
                                                        "DOE HTML 보고서 저장: {}",
                                                        path.display()
                                                    );
                                                }
                                                Err(e) => state.status_toast = format!("{e}"),
                                            }
                                        }
                                    }
                                    if ui
                                        .small_button(lang.pick("💾 DOE CSV 저장", "💾 DOE CSV"))
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_file_name("kthermo_doe_matrix.csv")
                                            .add_filter("CSV", &["csv"])
                                            .save_file()
                                        {
                                            match export_doe_csv(&path, doe) {
                                                Ok(_) => {
                                                    state.status_toast = format!(
                                                        "DOE CSV 저장: {}",
                                                        path.display()
                                                    );
                                                }
                                                Err(e) => state.status_toast = format!("{e}"),
                                            }
                                        }
                                    }
                                });
                            }
                        });
                        } // end Analysis part 2

                        if state.sidebar_3d_tab == Sidebar3DTab::Verify {
                        // v0.7.0 Reliability (Foster/Cauer RC + SPICE), Fan P-Q & Parallel Flow Network
                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(lang.pick(
                            "⚡ RC 열회로망(SPICE) · 팬 P-Q · 병렬 유로",
                            "⚡ RC Network (SPICE) · Fan P-Q · Flow Net",
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(lang.pick("⚡ Foster/Cauer RC 추출", "⚡ Extract RC"))
                                    .clicked()
                                {
                                    state.start_rc_network_async();
                                }
                                #[cfg(not(target_os = "android"))]
                                if let Some(ref rc) = state.rc_network.clone() {
                                    if ui
                                        .small_button(lang.pick("💾 SPICE .cir 저장", "💾 Save SPICE"))
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_file_name("kthermo_rc_network.cir")
                                            .add_filter("SPICE Netlist", &["cir", "sp", "lib"])
                                            .save_file()
                                        {
                                            match export_spice_netlist(&path, rc) {
                                                Ok(_) => {
                                                    state.status_toast = format!(
                                                        "SPICE 넷리스트 저장: {}",
                                                        path.display()
                                                    );
                                                }
                                                Err(e) => state.status_toast = format!("{e}"),
                                            }
                                        }
                                    }
                                }
                            });
                            if let Some(ref rc) = state.rc_network {
                                ui.label(
                                    RichText::new(lang.pick(&rc.summary_ko, &rc.summary_en))
                                        .size(10.6)
                                        .color(Color32::from_rgb(134, 239, 172)),
                                );
                                egui::Grid::new("rc_foster_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("Stage");
                                        ui.strong("R [K/W]");
                                        ui.strong("C [J/K]");
                                        ui.strong("τ [s]");
                                        ui.end_row();
                                        for st in &rc.foster_stages {
                                            ui.monospace(format!("F{}", st.stage));
                                            ui.monospace(format!("{:.4}", st.r_k_w));
                                            ui.monospace(format!("{:.2}", st.c_j_k));
                                            ui.monospace(format!("{:.2}", st.tau_s));
                                            ui.end_row();
                                        }
                                    });
                            }

                            ui.separator();
                            ui.horizontal_wrapped(|ui| {
                                egui::ComboBox::from_id_salt("fan_pq_combo")
                                    .width(170.0)
                                    .selected_text(lang.pick(
                                        state.fan_preset.label_ko(),
                                        state.fan_preset.label_en(),
                                    ))
                                    .show_ui(ui, |ui| {
                                        for fp in FanCurvePreset::ALL {
                                            ui.selectable_value(
                                                &mut state.fan_preset,
                                                fp,
                                                lang.pick(fp.label_ko(), fp.label_en()),
                                            );
                                        }
                                    });
                                if ui
                                    .small_button(lang.pick("⟳ 팬 운전점", "⟳ Match Fan"))
                                    .clicked()
                                {
                                    let op =
                                        solve_fan_operating_point(&state.scene_3d, state.fan_preset);
                                    state.status_toast =
                                        lang.pick(&op.summary_ko, &op.summary_en).to_string();
                                    state.fan_op = Some(op);
                                }
                                if let Some(ref op) = state.fan_op.clone() {
                                    if ui
                                        .small_button(lang.pick("CFD 유속 적용", "Apply to CFD"))
                                        .clicked()
                                    {
                                        state.push_undo_snapshot();
                                        state.scene_3d.cfd.enabled = true;
                                        state.scene_3d.cfd.inlet_velocity_m_s =
                                            op.operating_velocity_m_s;
                                        state.start_3d_solver_async();
                                    }
                                }
                            });
                            if let Some(ref op) = state.fan_op {
                                ui.monospace(format!(
                                    "Q={:.1} CFM | v={:.2} m/s | ΔP={:.1} Pa | W_elec={:.1}W",
                                    op.operating_flow_cfm,
                                    op.operating_velocity_m_s,
                                    op.operating_dp_pa,
                                    op.fan_electric_power_w
                                ));
                            }

                            ui.separator();
                            if ui
                                .small_button(lang.pick(
                                    "🌊 병렬 냉각수 매니폴드 유로 해석 (4분기)",
                                    "🌊 Solve Parallel Manifold Network (4-Br)",
                                ))
                                .clicked()
                            {
                                let branches = default_ev_manifold_branches();
                                match solve_parallel_flow_network(
                                    FluidKind::Water,
                                    295.15,
                                    0.08,
                                    &branches,
                                ) {
                                    Ok(net) => {
                                        state.status_toast =
                                            lang.pick(&net.summary_ko, &net.summary_en).to_string();
                                        state.flow_network = Some(net);
                                    }
                                    Err(e) => state.status_toast = format!("{e}"),
                                }
                            }
                            if let Some(ref net) = state.flow_network {
                                ui.label(
                                    RichText::new(lang.pick(&net.summary_ko, &net.summary_en))
                                        .size(10.6)
                                        .color(theme::INFO),
                                );
                                egui::Grid::new("flow_net_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("Branch");
                                        ui.strong("LPM");
                                        ui.strong("Re");
                                        ui.strong("T_out");
                                        ui.end_row();
                                        for b in &net.branches {
                                            ui.monospace(&b.name);
                                            ui.monospace(format!("{:.2}", b.volume_flow_lpm));
                                            ui.monospace(format!("{:.0}", b.reynolds));
                                            ui.monospace(format!("{:.1}°C", b.t_outlet_c));
                                            ui.end_row();
                                        }
                                    });
                            }
                        });

                        // v0.7.0 NAFEMS / Closed-Form Analytical V&V Verification Suite
                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(lang.pick(
                            "✓ NAFEMS / 해석해 V&V 솔버 검증 인증",
                            "✓ NAFEMS / Analytical V&V Benchmarks",
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(lang.pick("▶ 4종 V&V 검증 실행", "▶ Run 4 V&V Cases"))
                                    .clicked()
                                {
                                    state.start_vv_benchmarks_async();
                                }
                                #[cfg(not(target_os = "android"))]
                                if let Some(ref vv) = state.vv_benchmarks.clone() {
                                    if ui
                                        .small_button(lang.pick(
                                            "💾 HTML 인증서 저장",
                                            "💾 Export QA HTML",
                                        ))
                                        .clicked()
                                    {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .set_file_name("kthermo_vv_certificate.html")
                                            .add_filter("HTML", &["html"])
                                            .save_file()
                                        {
                                            match export_vv_certificate_html(&path, vv) {
                                                Ok(_) => {
                                                    state.status_toast = format!(
                                                        "V&V 검증 인증서 저장: {}",
                                                        path.display()
                                                    );
                                                }
                                                Err(e) => state.status_toast = format!("{e}"),
                                            }
                                        }
                                    }
                                }
                            });
                            if let Some(ref vv) = state.vv_benchmarks {
                                ui.label(
                                    RichText::new(lang.pick(&vv.summary_ko, &vv.summary_en))
                                        .size(10.8)
                                        .strong()
                                        .color(if vv.all_passed {
                                            theme::SUCCESS
                                        } else {
                                            theme::DANGER
                                        }),
                                );
                                egui::Grid::new("vv_bench_grid")
                                    .striped(true)
                                    .show(ui, |ui| {
                                        ui.strong("ID");
                                        ui.strong("Exact");
                                        ui.strong("FVM");
                                        ui.strong("Err%");
                                        ui.end_row();
                                        for c in &vv.cases {
                                            ui.monospace(&c.id);
                                            ui.monospace(format!("{:.2}", c.analytical_value));
                                            ui.monospace(format!("{:.2}", c.numerical_value));
                                            ui.label(
                                                RichText::new(format!("{:.2}%", c.rel_error_pct))
                                                    .color(if c.passed {
                                                        Color32::from_rgb(110, 231, 183)
                                                    } else {
                                                        theme::DANGER
                                                    }),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            }
                        });

                        ui.add_space(6.0);
                        ui.separator();
                        ui.monospace(format!(
                            "Grid: {}×{}×{} | PCG: {} iters (NR {})",
                            sol.dims[0],
                            sol.dims[1],
                            sol.dims[2],
                            sol.linear_iterations,
                            sol.nonlinear_iterations
                        ));
                        ui.monospace(format!(
                            "||r||/||b|| = {:.2e} | E-bal err = {:.2}%",
                            sol.final_residual,
                            sol.energy_balance_rel_err * 100.0
                        ));
                        ui.monospace(format!(
                            "Max Thermal Stress = {:.1} MPa",
                            sol.max_thermal_stress_mpa
                        ));
                        } // end Verify part 2
                    }
                    } // end Step 3 (Analysis | Verify)
                });
    };

    if !is_mobile {
        if state.show_inspector {
            let max_w = (ctx.content_rect().width() * 0.45).max(300.0);
            egui::Panel::left("thermal_3d_inspector")
                .default_size(375.0)
                .size_range(290.0..=max_w)
                .resizable(true)
                .frame(
                    egui::Frame::NONE
                        .fill(crate::theme::BG_PANEL)
                        .stroke(Stroke::new(1.0, crate::theme::BORDER))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(root_ui, |ui| {
                    draw_inspector_body(ui, state);
                });
        }
    } else if state.mobile_sheet_snap != MobileSheetSnap::Collapsed {
        let screen_h = ctx.content_rect().height();
        if is_portrait {
            let sheet_h = match state.mobile_sheet_snap {
                MobileSheetSnap::Collapsed => 0.0,
                MobileSheetSnap::Half => (screen_h * 0.44).clamp(240.0, 460.0),
                MobileSheetSnap::Expanded => (screen_h * 0.74).clamp(360.0, 740.0),
            };
            egui::Panel::bottom("mobile_3d_sheet")
                .exact_size(sheet_h)
                .frame(
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(17, 22, 33))
                        .stroke(Stroke::new(1.2, theme::ACCENT_BRIGHT))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(root_ui, |ui| {
                    // Bottom Sheet Handle & Snap Header Bar
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(lang.pick("● 3D 해석 설정 패널", "● 3D Setup Sheet"))
                                .size(12.5)
                                .strong()
                                .color(theme::ACCENT_SOFT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("× 접기", "× Hide"))
                                            .size(11.0)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(51, 65, 85)),
                                )
                                .clicked()
                            {
                                state.mobile_sheet_snap = MobileSheetSnap::Collapsed;
                            }
                            let is_exp = state.mobile_sheet_snap == MobileSheetSnap::Expanded;
                            if ui
                                .button(
                                    RichText::new(if is_exp {
                                        lang.pick("반열림", "Half")
                                    } else {
                                        lang.pick("전체", "Full")
                                    })
                                    .size(11.0),
                                )
                                .clicked()
                            {
                                state.mobile_sheet_snap = if is_exp {
                                    MobileSheetSnap::Half
                                } else {
                                    MobileSheetSnap::Expanded
                                };
                            }
                        });
                    });
                    ui.separator();
                    draw_inspector_body(ui, state);
                });
        } else {
            egui::Panel::left("thermal_3d_inspector_mobile")
                .exact_size(320.0)
                .show(root_ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(lang.pick("● 3D 해석 설정", "● 3D Setup"))
                                .size(12.5)
                                .strong()
                                .color(theme::ACCENT_SOFT),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button(lang.pick("× 접기", "× Hide")).clicked() {
                                state.mobile_sheet_snap = MobileSheetSnap::Collapsed;
                            }
                        });
                    });
                    ui.separator();
                    draw_inspector_body(ui, state);
                });
        }
    }

    // --- Center 3D Hardware Viewport ---
    let mut vp_size_px = None;
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_rgb(12, 15, 22)))
        .show(root_ui, |ui| {
            // Desktop 2-row Viewport Toolbar (Mobile uses floating HUD overlays below!)
            if !is_mobile {
            egui::Frame::NONE
                .fill(crate::theme::BG_SURFACE)
                .stroke(Stroke::new(1.0, crate::theme::BORDER))
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add(
                                egui::Button::new(if state.show_inspector { "◀" } else { "▶" })
                                    .small()
                                    .selected(!state.show_inspector),
                            )
                            .on_hover_text(lang.pick(
                                "좌측 설정 패널 숨기기/보이기 (Ctrl+B) — 3D 뷰포트를 넓게 사용",
                                "Hide / show the inspector panel (Ctrl+B) to enlarge the 3D viewport",
                            ))
                            .clicked()
                        {
                            state.show_inspector = !state.show_inspector;
                        }
                        ui.separator();
                        for (fm, lbl) in [
                            (
                                FieldMode3D::Temperature,
                                lang.pick("온도 [°C]", "Temp [°C]"),
                            ),
                            (
                                FieldMode3D::HeatFlux,
                                lang.pick("열유속 [W/m²]", "Flux [W/m²]"),
                            ),
                            (
                                FieldMode3D::ThermalStress,
                                lang.pick("열응력 [MPa]", "Stress [MPa]"),
                            ),
                        ] {
                            if ui
                                .selectable_value(&mut state.field_mode, fm, lbl)
                                .changed()
                            {
                                state.color_dirty_gpu = true;
                            }
                        }
                        ui.separator();
                        egui::ComboBox::from_id_salt("cmap_combo")
                            .width(130.0)
                            .selected_text(state.colormap.label())
                            .show_ui(ui, |ui| {
                                for cm in ColormapKind::ALL {
                                    if ui
                                        .selectable_value(&mut state.colormap, cm, cm.label())
                                        .changed()
                                    {
                                        state.color_dirty_gpu = true;
                                    }
                                }
                            });
                        ui.checkbox(&mut state.show_isotherms, lang.pick("등온", "Iso"))
                            .on_hover_text(lang.pick(
                                "표면·단면 등온선 표시 (I)",
                                "Isotherm contours on surfaces & cut faces (I)",
                            ));
                        if state.show_isotherms {
                            ui.add(
                                egui::DragValue::new(&mut state.isotherm_bands)
                                    .range(6..=40)
                                    .speed(0.25)
                                    .suffix(lang.pick("단", " lv")),
                            )
                            .on_hover_text(lang.pick(
                                "등온선 개수 (색 범위를 몇 단계로 나눌지)",
                                "Number of isotherm bands across the color range",
                            ));
                        }
                        ui.checkbox(&mut state.show_wireframe, lang.pick("와이어", "Wire"))
                            .on_hover_text(lang.pick(
                                "메쉬 삼각형 엣지 와이어프레임 오버레이 표시",
                                "Toggle triangle wireframe edge overlay",
                            ));
                        ui.checkbox(&mut state.xray_mode, "X-Ray")
                            .on_hover_text(lang.pick(
                                "반투명 프레넬 X-Ray 모드로 내부 발열 다이/TIM 분포 투시",
                                "Semi-transparent Fresnel X-Ray mode to inspect internal hot components",
                            ));
                        ui.checkbox(
                            &mut state.show_flux_arrows,
                            lang.pick("열흐름", "Heat"),
                        )
                        .on_hover_text(lang.pick(
                            "고온 발열원에서 방열면까지의 3D 열유속 유선(Streamtube) 및 이동 펄스 시각화",
                            "3D shaded heat-flux streamtubes with traveling thermal-energy pulses",
                        ));
                        ui.checkbox(
                            &mut state.glyph_slice.enabled,
                            lang.pick("벡터 단면", "Vector slice"),
                        )
                        .on_hover_text(lang.pick(
                            "이동 가능한 단면 위에 열유속(-k∇T) 또는 3D CFD 속도 화살표를 크기별 색으로 표시",
                            "Movable slice plane of heat-flux (-k∇T) or 3D CFD velocity arrows colored by magnitude",
                        ));
                        if state.scene_3d.cfd.enabled {
                            ui.checkbox(
                                &mut state.show_cfd_arrows,
                                lang.pick("유선", "CFD"),
                            )
                            .on_hover_text(lang.pick(
                                "핀 채널을 감싸 흐르는 3D CFD 냉각유체 곡선 유선 및 입자 트레일 시각화",
                                "3D curved CFD coolant streamtubes & luminous particle trails",
                            ));
                        }
                    });

                    // Row 2: Camera View Snaps, Slice Plane, Exploded View, Warpage, Manual Colorbar Scale Lock
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(lang.pick("뷰:", "View:"))
                                .size(11.0)
                                .color(theme::TEXT_MUTED),
                        );
                        for (preset, lbl) in [
                            (CameraViewPreset::Iso, "Iso"),
                            (CameraViewPreset::Top, "Top"),
                            (CameraViewPreset::Front, "Front"),
                            (CameraViewPreset::Right, "Right"),
                        ] {
                            if ui.small_button(lbl).clicked() {
                                state.camera.set_preset(preset);
                            }
                        }
                        if ui
                            .small_button(lang.pick("맞춤(R)", "Fit(R)"))
                            .clicked()
                        {
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                            state.camera.set_preset(CameraViewPreset::Iso);
                        }

                        ui.separator();
                        ui.label(lang.pick("단면:", "Slice:"));
                        for (ax, lbl) in [
                            (SliceAxis::None, lang.pick("전체", "Off")),
                            (SliceAxis::X, "X"),
                            (SliceAxis::Y, "Y"),
                            (SliceAxis::Z, "Z"),
                        ] {
                            ui.selectable_value(&mut state.slice_axis, ax, lbl);
                        }
                        if state.slice_axis != SliceAxis::None {
                            ui.add(
                                Slider::new(&mut state.slice_frac, 0.05..=0.98).show_value(false),
                            );
                        }

                        ui.separator();
                        ui.label(lang.pick("분해도:", "Explode:"));
                        let mut exp_pct = state.explode_factor * 100.0;
                        if ui
                            .add(
                                egui::DragValue::new(&mut exp_pct)
                                    .range(0.0..=100.0)
                                    .speed(1.5)
                                    .suffix("%"),
                            )
                            .on_hover_text(lang.pick(
                                "다중 부품 어셈블리를 방사/Z 방향으로 분해해 내부 부품(Die/TIM) 확인",
                                "Explode multi-body assembly radially/Z to inspect internal parts",
                            ))
                            .changed()
                        {
                            state.explode_factor = (exp_pct / 100.0).clamp(0.0, 1.0);
                            state.mesh_dirty_gpu = true;
                        }

                        ui.separator();
                        ui.label(lang.pick("열변형:", "Warp:"));
                        if ui
                            .add(
                                egui::DragValue::new(&mut state.warpage_scale)
                                    .range(0.0..=200.0)
                                    .speed(2.0)
                                    .suffix("×"),
                            )
                            .on_hover_text(lang.pick(
                                "온도 분포와 열팽창계수(CTE)에 따른 3D 열변형 과장 배율 (0× = 원본 형상)",
                                "Exaggerated 3D thermo-elastic warpage scale (0x = undeformed)",
                            ))
                            .changed()
                        {
                            state.mesh_dirty_gpu = true;
                        }
                        if state.warpage_scale > 0.5 {
                            ui.label(
                                RichText::new(format!("δ={:.1}µm", state.last_warpage_um))
                                    .size(11.0)
                                    .color(Color32::from_rgb(253, 224, 71)),
                            );
                            if ui
                                .small_button(lang.pick("변형→Kreate", "Warp→Kreate"))
                                .clicked()
                            {
                                if let Some(ref sol) = state.solution_3d.clone() {
                                    if let Some(ep) = discover_kreate() {
                                        match push_warped_glb_to_kreate(
                                            &ep,
                                            &state.scene_3d,
                                            sol,
                                            state.colormap,
                                            state.warpage_scale,
                                        ) {
                                            Ok((_, um, _)) => {
                                                state.status_toast = format!(
                                                    "열변형 GLB(최대변위 {um:.1} µm, ×{:.0})를 Kreate에 전송했습니다!",
                                                    state.warpage_scale
                                                );
                                            }
                                            Err(e) => state.status_toast = e,
                                        }
                                    } else {
                                        state.status_toast =
                                            "실행 중인 Kreate를 찾을 수 없습니다.".into();
                                    }
                                }
                            }
                        }

                        ui.separator();
                        if ui
                            .checkbox(
                                &mut state.lock_color_range,
                                lang.pick("범위 잠금", "Lock Scale"),
                            )
                            .on_hover_text(lang.pick(
                                "컬러바 최소/최대 범위를 고정하여 설계안 간 동일 척도로 비교",
                                "Lock colorbar min/max range for apples-to-apples visual comparison",
                            ))
                            .changed()
                        {
                            if state.lock_color_range {
                                state.manual_color_min = scalar_range.0;
                                state.manual_color_max = scalar_range.1;
                            }
                            state.color_dirty_gpu = true;
                        }
                        if state.lock_color_range {
                            if ui
                                .add(
                                    egui::DragValue::new(&mut state.manual_color_min)
                                        .speed(0.5)
                                        .prefix("Min "),
                                )
                                .changed()
                            {
                                if state.manual_color_max <= state.manual_color_min + 0.5 {
                                    state.manual_color_max = state.manual_color_min + 1.0;
                                }
                                state.color_dirty_gpu = true;
                            }
                            if ui
                                .add(
                                    egui::DragValue::new(&mut state.manual_color_max)
                                        .speed(0.5)
                                        .prefix("Max "),
                                )
                                .changed()
                            {
                                if state.manual_color_min >= state.manual_color_max - 0.5 {
                                    state.manual_color_min = state.manual_color_max - 1.0;
                                }
                                state.color_dirty_gpu = true;
                            }
                        }

                        draw_3d_commercial_toolbar_extras(ui, state, lang);
                    });

                    // Row 3 (Contextual): Flow Visualization Controls (Particle Advection, Density, Width, Speed)
                    let cfd_flow_on = (state.scene_3d.cfd.enabled || state.cae.cfd3d_result.is_some())
                        && state.show_cfd_arrows;
                    if state.show_flux_arrows || cfd_flow_on || state.glyph_slice.enabled {
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(lang.pick("흐름:", "Flow:"))
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                            ui.checkbox(
                                &mut state.flow_style.show_particles,
                                lang.pick("입자 트레일", "Particles"),
                            )
                            .on_hover_text(lang.pick(
                                "유선을 따라 비행하는 실시간 3D 발광 입자 및 곡선 혜성 꼬리 표시",
                                "Show real-time advected 3D luminous optical particles & curved comet trails",
                            ));
                            ui.checkbox(
                                &mut state.flow_style.show_pulses,
                                lang.pick("펄스", "Pulse"),
                            )
                            .on_hover_text(lang.pick(
                                "유선관 표면을 따라 흐르는 발광 혜성 펄스 켜기/끄기",
                                "Toggle traveling luminous comet pulses along streamtubes",
                            ));
                            if ui
                                .checkbox(
                                    &mut state.flow_style.color_by_magnitude,
                                    lang.pick("크기별 색", "Color by |v|"),
                                )
                                .on_hover_text(lang.pick(
                                    "유선·입자를 국부 속도(CFD) / 열유속 크기로 색칠하고 범례 표시 (끄면 온도 톤 팔레트)",
                                    "Color streamlines & particles by local speed / heat-flux magnitude with a legend",
                                ))
                                .changed()
                            {
                                state.flow_dirty_gpu = true;
                            }
                            let anim_lbl = if state.animate_flow { "⏸" } else { "▶" };
                            if ui
                                .small_button(anim_lbl)
                                .on_hover_text(lang.pick(
                                    "흐름 애니메이션 재생 / 일시정지",
                                    "Play / pause live flow animation",
                                ))
                                .clicked()
                            {
                                state.animate_flow = !state.animate_flow;
                            }

                            ui.separator();
                            ui.label(
                                RichText::new(lang.pick("밀도", "Density"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(165, 180, 200)),
                            );
                            let mut dens_pct = (state.flow_style.density * 100.0).round();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut dens_pct)
                                        .range(35.0..=FLOW_DENSITY_MAX * 100.0)
                                        .speed(2.0)
                                        .suffix("%"),
                                )
                                .on_hover_text(lang.pick(
                                    "3D 유선·입자 밀도 실시간 조절 (35% ~ 300%, 재해석 불필요 · 노드 예산 LOD 자동 적용)",
                                    "Streamline & particle density live (35% - 300%, instant GPU rebuild with LOD budget)",
                                ))
                                .changed()
                            {
                                state.flow_style.density =
                                    (dens_pct / 100.0).clamp(0.35, FLOW_DENSITY_MAX);
                                state.flow_dirty_gpu = true;
                            }

                            ui.label(
                                RichText::new(lang.pick("두께", "Width"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(165, 180, 200)),
                            );
                            let mut thick_pct = (state.flow_style.thickness * 100.0).round();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut thick_pct)
                                        .range(45.0..=220.0)
                                        .speed(2.5)
                                        .suffix("%"),
                                )
                                .on_hover_text(lang.pick(
                                    "유선관·화살촉·입자 크기 실시간 조절 (45% ~ 220%)",
                                    "Adjust streamtube, dart & particle thickness live (45% - 220%)",
                                ))
                                .changed()
                            {
                                state.flow_style.thickness = (thick_pct / 100.0).clamp(0.45, 2.20);
                                state.flow_dirty_gpu = true;
                            }

                            ui.label(
                                RichText::new(lang.pick("입자 속도", "Particle rate"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(165, 180, 200)),
                            );
                            ui.add(
                                egui::DragValue::new(&mut state.flow_style.speed)
                                    .range(0.25..=2.50)
                                    .speed(0.04)
                                    .fixed_decimals(2)
                                    .suffix("×"),
                            )
                            .on_hover_text(lang.pick(
                                "입자·펄스 상대 속도 배율 (전체 재생 속도와 곱해짐, 0.25× ~ 2.50×)",
                                "Relative particle & pulse rate (multiplied by the global playback speed)",
                            ));

                            if !state.flow_style.is_default()
                                && ui
                                    .small_button(lang.pick("초기화", "Reset"))
                                    .clicked()
                            {
                                state.flow_style = FlowVizSettings::default();
                                state.flow_dirty_gpu = true;
                            }

                            if state.glyph_slice.enabled {
                                ui.separator();
                                draw_glyph_slice_controls(ui, state, lang);
                            }
                            ui.separator();
                            if state.show_flux_arrows && !state.flow_style.color_by_magnitude {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "● 열유속: 백금→산호",
                                        "● Heat: Gold→Coral",
                                    ))
                                    .size(10.8)
                                    .color(Color32::from_rgb(252, 204, 112)),
                                );
                            }
                            if cfd_flow_on && !state.flow_style.color_by_magnitude {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "● CFD: 청록→호박",
                                        "● CFD: Cyan→Amber",
                                    ))
                                    .size(10.8)
                                    .color(Color32::from_rgb(96, 224, 245)),
                                );
                            }
                        });
                    }
                });
            } // end if !is_mobile desktop toolbar

            draw_picked_face_bc_bar(ui, state, lang);

            // Viewport playback strip: transient timeline / flow animation controls + CFD telemetry
            draw_playback_strip(ui, state, lang);

            let avail = ui.available_size();
            let ppp = ctx.pixels_per_point();
            let pw = ((avail.x.max(64.0)) * ppp).round() as u32;
            let ph = ((avail.y.max(64.0)) * ppp).round() as u32;
            vp_size_px = Some((pw, ph));

            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());

            // Double-tap / double-click on viewport fits camera smoothly
            if resp.double_clicked() {
                let (mn, mx) = state.scene_3d.bounds();
                state.camera.fit_bounds(mn, mx);
                state.camera.set_preset(CameraViewPreset::Iso);
            }

            // Multi-touch & mouse camera interaction (when in Mobile Probe mode, 1-finger drag picks instead of orbiting)
            let probe_drag_mode = is_mobile && state.mobile_touch_tool == MobileTouchTool::Probe;
            handle_viewport_camera_input(&ctx, &resp, rect, state, probe_drag_mode);

            // v0.8.0 Clip-Plane & Display-Mesh Aware 3D Surface Ray-Picking (Click / Mobile Probe + Live Hover Tooltip)
            let do_pick = resp.clicked() || (probe_drag_mode && resp.dragged_by(egui::PointerButton::Primary));
            if do_pick {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                    let aspect = rect.width().max(1.0) / rect.height().max(1.0);
                    if state.cae.face_pick_mode && resp.clicked() {
                        state.cae.picked_face =
                            pick_body_face(&state.camera, aspect, nx, ny, &state.scene_3d);
                        if let Some(ref pf) = state.cae.picked_face {
                            state.status_toast = format!(
                                "면 선택 완료: {} ({:?})",
                                pf.body_name, pf.face_side
                            );
                        }
                    }
                    if let Some(ref sol) = state.solution_3d {
                        state.picked_point = pick_surface_point_ex(
                            &state.camera,
                            aspect,
                            nx,
                            ny,
                            sol,
                            state.cached_display_mesh.as_ref(),
                            state.transient_frame_idx,
                            state.slice_axis,
                            state.slice_frac,
                        );
                    }
                }
            } else if !is_mobile && resp.hovered() && !resp.dragged() {
                if let (Some(pos), Some(ref sol)) = (resp.hover_pos(), &state.solution_3d) {
                    let mesh_tris = state
                        .cached_display_mesh
                        .as_ref()
                        .map(|m| m.indices.len())
                        .unwrap_or(sol.combined_mesh.indices.len());
                    // Only re-run the CPU ray-cast when pointer / camera / frame / slice actually changed
                    // (flow animation repaints at 60 FPS must not re-pick every frame).
                    let key = [
                        pos.x,
                        pos.y,
                        state.camera.yaw,
                        state.camera.pitch,
                        state.camera.distance,
                        state.camera.target.x,
                        state.camera.target.y,
                        state.camera.target.z,
                        state.transient_frame_idx.map_or(-1.0, |i| i as f32),
                        state.slice_frac + state.slice_axis as u8 as f32 * 10.0,
                        mesh_tris as f32 + if state.mesh_dirty_gpu { 0.5 } else { 0.0 },
                    ];
                    let unchanged = state.hover_pick_key == Some(key);
                    if unchanged {
                        // keep cached hover_point
                    } else if mesh_tris <= 25_000 {
                        state.hover_pick_key = Some(key);
                        let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                        let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                        let aspect = rect.width().max(1.0) / rect.height().max(1.0);
                        state.hover_point = pick_surface_point_ex(
                            &state.camera,
                            aspect,
                            nx,
                            ny,
                            sol,
                            state.cached_display_mesh.as_ref(),
                            state.transient_frame_idx,
                            state.slice_axis,
                            state.slice_frac,
                        );
                    } else {
                        state.hover_point = None;
                    }
                } else {
                    state.hover_point = None;
                    state.hover_pick_key = None;
                }
            } else {
                state.hover_point = None;
                state.hover_pick_key = None;
            }

            if let Some(tex_id) = viewport_tex {
                ui.painter().image(
                    tex_id,
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

            let unit = match state.field_mode {
                FieldMode3D::Temperature => "°C",
                FieldMode3D::HeatFlux => "W/m²",
                FieldMode3D::ThermalStress => "MPa",
                FieldMode3D::DeltaT => "ΔT °C",
            };
            draw_colorbar_overlay(
                ui.painter(),
                rect,
                state.colormap,
                scalar_range.0,
                scalar_range.1,
                unit,
            );

            // Magnitude legends for the flow overlays (bottom-left, stacked)
            {
                let FlowLegendInfo {
                    flux_max,
                    cfd_range: cfd_max,
                    glyph,
                } = state.flow_legend;
                let mut slot = 0usize;
                // Keep clear of the ray-pick HUD in the bottom-left corner
                let pad = match (&state.picked_point, is_mobile) {
                    (Some(_), true) => 84.0,
                    (Some(_), false) => 58.0,
                    (None, _) => 0.0,
                };
                if let Some((field, gmax)) = glyph.filter(|_| state.glyph_slice.enabled) {
                    type ColorFn = fn(f32) -> [f32; 3];
                    let (title, unit, cfn): (&str, &str, ColorFn) = match field {
                        GlyphField::HeatFlux => (
                            lang.pick("벡터 단면 |q″|", "Slice |q″|"),
                            "W/m²",
                            crate::renderer3d::flux_mag_legend_color,
                        ),
                        GlyphField::Velocity => (
                            lang.pick("벡터 단면 |u|", "Slice |u|"),
                            "m/s",
                            crate::renderer3d::flow_speed_color,
                        ),
                    };
                    draw_flow_legend(ui.painter(), rect, pad, slot, title, (0.0, gmax), unit, cfn);
                    slot += 1;
                }
                if state.flow_style.color_by_magnitude {
                    if let Some(m) = cfd_max.filter(|_| state.show_cfd_arrows) {
                        draw_flow_legend(
                            ui.painter(),
                            rect,
                            pad,
                            slot,
                            lang.pick("유속 |u|", "Flow speed |u|"),
                            m,
                            "m/s",
                            crate::renderer3d::flow_speed_color,
                        );
                        slot += 1;
                    }
                    if let Some(m) = flux_max.filter(|_| state.show_flux_arrows) {
                        draw_flow_legend(
                            ui.painter(),
                            rect,
                            pad,
                            slot,
                            lang.pick("열유속 |q″|", "Heat flux |q″|"),
                            (0.0, m),
                            "W/m²",
                            crate::renderer3d::flux_mag_legend_color,
                        );
                    }
                }
            }

            // Live Hover Cursor Temperature Tooltip (Desktop)
            if let (Some(hp), Some(ptr)) = (&state.hover_point, resp.hover_pos()) {
                let tip_pos = egui::pos2(
                    (ptr.x + 14.0).min(rect.right() - 180.0),
                    (ptr.y - 26.0).max(rect.top() + 8.0),
                );
                egui::Area::new(egui::Id::new("hover_temp_tip"))
                    .fixed_pos(tip_pos)
                    .interactable(false)
                    .show(&ctx, |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(12, 18, 30, 224))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(251, 146, 60)))
                            .corner_radius(5.0)
                            .inner_margin(egui::Margin::symmetric(7, 3))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "T = {:.1} °C · |q''| = {:.0} W/m²",
                                        hp.temp_c, hp.flux_w_m2
                                    ))
                                    .size(11.0)
                                    .monospace()
                                    .color(Color32::from_rgb(254, 240, 138)),
                                );
                            });
                    });
            }

            // Floating Mobile 3D Touch HUD (Verdict Pill, Quick View Controls, Thumb FABs)
            if is_mobile {
                draw_mobile_viewport_hud(&ctx, rect, state);
            }

            // Floating Live 3D Ray-Pick Readout & 1-Click Probe Pinning HUD
            if let Some(pk) = state.picked_point.clone() {
                let hud_pos = if is_mobile {
                    egui::pos2(rect.left() + 8.0, (rect.bottom() - 82.0).max(rect.top() + 48.0))
                } else {
                    egui::pos2(rect.left() + 12.0, rect.bottom() - 62.0)
                };
                egui::Area::new(egui::Id::new("ray_pick_hud"))
                    .fixed_pos(hud_pos)
                    .order(egui::Order::Foreground)
                    .fade_in(false)
                    .show(&ctx, |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(14, 19, 30, 236))
                            .stroke(Stroke::new(1.0, theme::ACCENT_BRIGHT))
                            .corner_radius(8.0)
                            .inner_margin(egui::Margin::symmetric(9, 6))
                            .show(ui, |ui| {
                                if is_mobile {
                                    ui.set_max_width((rect.width() - 108.0).max(190.0));
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "◎ T = {:.1}°C · σ = {:.1} MPa",
                                                pk.temp_c, pk.stress_mpa
                                            ))
                                            .size(12.0)
                                            .strong()
                                            .color(Color32::from_rgb(254, 240, 138)),
                                        );
                                        if ui.small_button("×").clicked() {
                                            state.picked_point = None;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "({:.1},{:.1},{:.1})mm | {:.0}W/m²",
                                                pk.pos_m[0] * 1e3,
                                                pk.pos_m[1] * 1e3,
                                                pk.pos_m[2] * 1e3,
                                                pk.flux_w_m2
                                            ))
                                            .size(10.2)
                                            .color(theme::ACCENT_SOFT),
                                        );
                                        if ui
                                            .small_button(lang.pick("+ 고정", "+ Pin"))
                                            .clicked()
                                        {
                                            let idx = state.scene_3d.probes.len() + 1;
                                            state.push_undo_snapshot();
                                            state.scene_3d.probes.push(ThermalProbe {
                                                name: format!("TC_Pick_{idx}"),
                                                pos_m: pk.pos_m,
                                            });
                                            state.start_3d_solver_async();
                                        }
                                    });
                                } else {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "◎ ({:.1}, {:.1}, {:.1}) mm | T = {:.2} °C | |q''| = {:.0} W/m² | σ = {:.1} MPa",
                                                pk.pos_m[0] * 1e3,
                                                pk.pos_m[1] * 1e3,
                                                pk.pos_m[2] * 1e3,
                                                pk.temp_c,
                                                pk.flux_w_m2,
                                                pk.stress_mpa
                                            ))
                                            .size(11.5)
                                            .strong()
                                            .color(Color32::from_rgb(224, 242, 254)),
                                        );
                                        if ui
                                            .small_button(lang.pick("+ 프로브 고정", "+ Pin Probe"))
                                            .clicked()
                                        {
                                            let idx = state.scene_3d.probes.len() + 1;
                                            state.push_undo_snapshot();
                                            state.scene_3d.probes.push(ThermalProbe {
                                                name: format!("TC_Pick_{idx}"),
                                                pos_m: pk.pos_m,
                                            });
                                            state.start_3d_solver_async();
                                        }
                                        if ui.small_button("×").clicked() {
                                            state.picked_point = None;
                                        }
                                    });
                                }
                            });
                    });
            }
        });

    vp_size_px
}

fn draw_mobile_viewport_hud(ctx: &egui::Context, rect: egui::Rect, state: &mut AppState) {
    let lang = state.lang;

    // 1. Top-Left Floating Live Thermal Verdict or Async Progress Pill
    egui::Area::new(egui::Id::new("mobile_vp_verdict"))
        .fixed_pos(egui::pos2(rect.left() + 8.0, rect.top() + 8.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            if let Some(ref job) = state.active_job {
                let pct = job.progress_pct.load(Ordering::Relaxed);
                let mut cancel = false;
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(15, 28, 48, 232))
                    .stroke(Stroke::new(1.0, theme::ACCENT_BRIGHT))
                    .corner_radius(16.0)
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "● {} {pct}%",
                                    lang.pick("해석중", "Solving")
                                ))
                                .size(11.5)
                                .strong()
                                .color(theme::INFO),
                            );
                            if ui.small_button("×").clicked() {
                                cancel = true;
                            }
                        });
                    });
                if cancel {
                    state.cancel_active_job();
                }
            } else if let Some(ref sol) = state.solution_3d {
                let (v_lbl, v_col, v_bg) = match sol.spec_audit.overall {
                    AuditVerdict::Pass => (
                        "● PASS",
                        theme::SUCCESS,
                        Color32::from_rgba_unmultiplied(12, 34, 24, 224),
                    ),
                    AuditVerdict::Marginal => (
                        "▲ MARGINAL",
                        theme::WARNING,
                        Color32::from_rgba_unmultiplied(44, 30, 12, 224),
                    ),
                    AuditVerdict::Fail => (
                        "▲ FAIL",
                        theme::DANGER,
                        Color32::from_rgba_unmultiplied(48, 16, 18, 224),
                    ),
                };
                egui::Frame::NONE
                    .fill(v_bg)
                    .stroke(Stroke::new(1.0, v_col))
                    .corner_radius(16.0)
                    .inner_margin(egui::Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(v_lbl).size(11.5).strong().color(v_col));
                            ui.label(
                                RichText::new(format!("{:.1}°C", sol.t_max_k - 273.15))
                                    .size(12.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                        });
                    });
            }
        });

    // 2. Top-Right Floating Quick View & Field Pill Strip (leaves space for colorbar on far right)
    egui::Area::new(egui::Id::new("mobile_vp_quickbar"))
        .fixed_pos(egui::pos2(rect.left() + 8.0, rect.top() + 44.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width((rect.width() - 78.0).max(180.0));
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 22, 35, 208))
                .stroke(Stroke::new(1.0, Color32::from_rgb(44, 56, 78)))
                .corner_radius(8.0)
                .inner_margin(egui::Margin::symmetric(6, 4))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        // Cycle Field Mode (Temp -> Flux -> Stress -> ΔT)
                        let field_lbl = match state.field_mode {
                            FieldMode3D::Temperature => lang.pick("온도", "Temp"),
                            FieldMode3D::HeatFlux => lang.pick("열유속", "Flux"),
                            FieldMode3D::ThermalStress => lang.pick("응력", "Stress"),
                            FieldMode3D::DeltaT => "ΔT",
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(field_lbl)
                                        .size(11.0)
                                        .strong()
                                        .color(theme::ACCENT_SOFT),
                                )
                                .fill(Color32::from_rgb(28, 52, 82))
                                .small(),
                            )
                            .clicked()
                        {
                            state.field_mode = match state.field_mode {
                                FieldMode3D::Temperature => FieldMode3D::HeatFlux,
                                FieldMode3D::HeatFlux => FieldMode3D::ThermalStress,
                                FieldMode3D::ThermalStress => {
                                    if state.cae.baseline_solution.is_some() {
                                        FieldMode3D::DeltaT
                                    } else {
                                        FieldMode3D::Temperature
                                    }
                                }
                                FieldMode3D::DeltaT => FieldMode3D::Temperature,
                            };
                            state.mesh_dirty_gpu = true;
                        }

                        // Camera Fit / Iso
                        if ui.small_button(lang.pick("맞춤", "Fit")).clicked() {
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                            state.camera.set_preset(CameraViewPreset::Iso);
                        }
                        if ui.small_button("Top").clicked() {
                            state.camera.set_preset(CameraViewPreset::Top);
                        }

                        // X-Ray Toggle
                        let xr = state.xray_mode;
                        if ui
                            .add(
                                egui::Button::new(RichText::new("X-Ray").size(10.8).color(if xr {
                                    Color32::WHITE
                                } else {
                                    Color32::from_rgb(160, 174, 196)
                                }))
                                .fill(if xr {
                                    theme::ACCENT
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            state.xray_mode = !state.xray_mode;
                        }

                        // Heat-Flux Streamtube Toggle
                        let fl = state.show_flux_arrows;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(lang.pick("열흐름", "Flow")).size(10.8).color(
                                        if fl {
                                            Color32::WHITE
                                        } else {
                                            Color32::from_rgb(160, 174, 196)
                                        },
                                    ),
                                )
                                .fill(if fl {
                                    Color32::from_rgb(202, 102, 22)
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            state.show_flux_arrows = !state.show_flux_arrows;
                        }

                        // Slice Axis Cycle (Off -> X -> Y -> Z)
                        let sl_lbl = match state.slice_axis {
                            SliceAxis::None => lang.pick("단면", "Slice"),
                            SliceAxis::X => "단면 X",
                            SliceAxis::Y => "단면 Y",
                            SliceAxis::Z => "단면 Z",
                        };
                        let sl_on = state.slice_axis != SliceAxis::None;
                        if ui
                            .add(
                                egui::Button::new(RichText::new(sl_lbl).size(10.8).color(
                                    if sl_on {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_rgb(160, 174, 196)
                                    },
                                ))
                                .fill(if sl_on {
                                    Color32::from_rgb(14, 116, 144)
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .small(),
                            )
                            .clicked()
                        {
                            state.slice_axis = match state.slice_axis {
                                SliceAxis::None => SliceAxis::X,
                                SliceAxis::X => SliceAxis::Y,
                                SliceAxis::Y => SliceAxis::Z,
                                SliceAxis::Z => SliceAxis::None,
                            };
                        }
                    });
                    if state.slice_axis != SliceAxis::None {
                        ui.add(
                            Slider::new(&mut state.slice_frac, 0.05..=0.98)
                                .text(lang.pick("위치", "Pos")),
                        );
                    }
                    let mob_flow_on = state.show_flux_arrows
                        || (state.scene_3d.cfd.enabled && state.show_cfd_arrows);
                    if mob_flow_on {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let pts = state.flow_style.show_particles;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("입자", "Pts")).size(10.5).color(
                                            if pts {
                                                Color32::WHITE
                                            } else {
                                                Color32::from_rgb(160, 174, 196)
                                            },
                                        ),
                                    )
                                    .fill(if pts {
                                        Color32::from_rgb(202, 102, 22)
                                    } else {
                                        Color32::from_rgb(28, 36, 52)
                                    })
                                    .small(),
                                )
                                .clicked()
                            {
                                state.flow_style.show_particles = !state.flow_style.show_particles;
                            }

                            ui.label(
                                RichText::new(lang.pick("밀도", "Den"))
                                    .size(10.2)
                                    .color(Color32::from_rgb(160, 174, 196)),
                            );
                            let mut d_pct = (state.flow_style.density * 100.0).round();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut d_pct)
                                        .range(35.0..=150.0)
                                        .speed(3.0)
                                        .suffix("%"),
                                )
                                .changed()
                            {
                                state.flow_style.density = (d_pct / 100.0).clamp(0.35, 1.50);
                                state.flow_dirty_gpu = true;
                            }

                            ui.label(
                                RichText::new(lang.pick("두께", "W"))
                                    .size(10.2)
                                    .color(Color32::from_rgb(160, 174, 196)),
                            );
                            let mut w_pct = (state.flow_style.thickness * 100.0).round();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut w_pct)
                                        .range(45.0..=220.0)
                                        .speed(3.0)
                                        .suffix("%"),
                                )
                                .changed()
                            {
                                state.flow_style.thickness = (w_pct / 100.0).clamp(0.45, 2.20);
                                state.flow_dirty_gpu = true;
                            }

                            let spd_lbl = format!("{:.1}×", state.flow_style.speed);
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(spd_lbl).size(10.5).color(theme::ACCENT_SOFT),
                                    )
                                    .fill(Color32::from_rgb(28, 36, 52))
                                    .small(),
                                )
                                .clicked()
                            {
                                state.flow_style.speed = if state.flow_style.speed < 0.8 {
                                    1.0
                                } else if state.flow_style.speed < 1.5 {
                                    1.8
                                } else {
                                    0.5
                                };
                            }
                        });
                    }
                });
        });

    // 3. Bottom-Right Thumb-Zone FAB Stack (Solve, Orbit/Probe Toggle, Inspector Sheet Toggle)
    let fab_x = (rect.right() - 88.0).max(rect.left() + 10.0);
    let fab_y = (rect.bottom() - 134.0).max(rect.top() + 86.0);
    egui::Area::new(egui::Id::new("mobile_vp_fabs"))
        .fixed_pos(egui::pos2(fab_x, fab_y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;

                // FAB 1: Run 3D Solve
                let solving = state.active_job.is_some();
                if ui
                    .add_enabled(
                        !solving,
                        egui::Button::new(
                            RichText::new(lang.pick("▶ 해석", "▶ Solve"))
                                .size(12.5)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(230, 108, 34))
                        .corner_radius(18.0)
                        .min_size(Vec2::new(78.0, 36.0)),
                    )
                    .clicked()
                {
                    state.start_3d_solver_async();
                }

                // FAB 2: Touch Tool Toggle (Orbit vs Temperature Probe)
                let is_probe = state.mobile_touch_tool == MobileTouchTool::Probe;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(if is_probe {
                                lang.pick("◎ 찍기", "◎ Probe")
                            } else {
                                lang.pick("● 회전", "● Orbit")
                            })
                            .size(11.5)
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(if is_probe {
                            Color32::from_rgb(16, 128, 92)
                        } else {
                            Color32::from_rgb(30, 41, 59)
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if is_probe {
                                Color32::from_rgb(52, 211, 153)
                            } else {
                                Color32::from_rgb(71, 85, 105)
                            },
                        ))
                        .corner_radius(18.0)
                        .min_size(Vec2::new(78.0, 34.0)),
                    )
                    .clicked()
                {
                    state.mobile_touch_tool = if is_probe {
                        MobileTouchTool::Orbit
                    } else {
                        MobileTouchTool::Probe
                    };
                }

                // FAB 3: Toggle / Cycle Inspector Bottom Sheet
                let sheet_open = state.mobile_sheet_snap != MobileSheetSnap::Collapsed;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(if sheet_open {
                                lang.pick("▼ 접기", "▼ Hide")
                            } else {
                                lang.pick("▲ 설정", "▲ Setup")
                            })
                            .size(12.0)
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(if sheet_open {
                            Color32::from_rgb(51, 65, 85)
                        } else {
                            theme::ACCENT
                        })
                        .stroke(Stroke::new(1.0, Color32::from_rgb(96, 185, 255)))
                        .corner_radius(18.0)
                        .min_size(Vec2::new(78.0, 36.0)),
                    )
                    .clicked()
                {
                    state.mobile_sheet_snap = match state.mobile_sheet_snap {
                        MobileSheetSnap::Collapsed => MobileSheetSnap::Half,
                        MobileSheetSnap::Half => MobileSheetSnap::Collapsed,
                        MobileSheetSnap::Expanded => MobileSheetSnap::Collapsed,
                    };
                }
            });
        });
}

fn handle_viewport_camera_input(
    ctx: &egui::Context,
    resp: &egui::Response,
    rect: egui::Rect,
    state: &mut AppState,
    probe_drag_mode: bool,
) {
    // Check multi-touch events first (for Android pinch-zoom + 2-finger pan + 1-finger orbit!)
    let mut touch_count = 0usize;
    ctx.input(|i| {
        for ev in &i.events {
            if let egui::Event::Touch { id, phase, pos, .. } = ev {
                match phase {
                    egui::TouchPhase::Start | egui::TouchPhase::Move => {
                        if rect.contains(*pos) || state.active_touches.contains_key(&id.0) {
                            state.active_touches.insert(id.0, *pos);
                        }
                    }
                    egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                        state.active_touches.remove(&id.0);
                    }
                }
            }
        }
        touch_count = state.active_touches.len();
    });

    if touch_count >= 2 {
        // Use the two lowest touch ids so the pinch pair stays stable between frames
        let mut ids: Vec<(u64, egui::Pos2)> =
            state.active_touches.iter().map(|(k, v)| (*k, *v)).collect();
        ids.sort_unstable_by_key(|(k, _)| *k);
        let pts = [ids[0].1, ids[1].1];
        let dist = pts[0].distance(pts[1]).max(5.0);
        let center = egui::pos2(0.5 * (pts[0].x + pts[1].x), 0.5 * (pts[0].y + pts[1].y));
        if let (Some(prev_d), Some(prev_c)) = (state.prev_pinch_dist, state.prev_pinch_center) {
            let ratio = prev_d / dist;
            state.camera.distance = (state.camera.distance * ratio).clamp(0.002, 200.0);
            let delta = center - prev_c;
            pan_camera(&mut state.camera, delta);
        }
        state.prev_pinch_dist = Some(dist);
        state.prev_pinch_center = Some(center);
        return;
    } else {
        state.prev_pinch_dist = None;
        state.prev_pinch_center = None;
    }

    if !probe_drag_mode && resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        state.camera.yaw += d.x * 0.0085;
        state.camera.pitch = (state.camera.pitch + d.y * 0.0085).clamp(-1.48, 1.48);
    } else if resp.dragged_by(egui::PointerButton::Secondary)
        || resp.dragged_by(egui::PointerButton::Middle)
    {
        pan_camera(&mut state.camera, resp.drag_delta());
    }

    if resp.hovered() {
        // Mouse wheel + trackpad pinch (zoom_delta) both dolly the orbit camera
        let (scroll, pinch) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let mut factor = 1.0_f32;
        if scroll.abs() > 0.1 {
            factor *= (-scroll * 0.0022).exp();
        }
        if (pinch - 1.0).abs() > 1e-4 && pinch.is_finite() && pinch > 0.0 {
            factor /= pinch;
        }
        if (factor - 1.0).abs() > 1e-6 {
            state.camera.distance = (state.camera.distance * factor).clamp(0.002, 200.0);
        }
    }
}

fn pan_camera(cam: &mut OrbitCamera, delta_pts: Vec2) {
    let forward = (cam.target - cam.eye()).normalize_or_zero();
    let right = forward.cross(Vec3::Z).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let scale = cam.distance * 0.0018;
    cam.target += (-delta_pts.x * scale) * right + (delta_pts.y * scale) * up;
}

fn draw_cycles_tab(ui: &mut Ui, state: &mut AppState, is_compact: bool) {
    let lang = state.lang;
    ScrollArea::vertical().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.heading(lang.pick(
                "열역학 발전 · 냉동 · 엔진 사이클 솔버",
                "Thermodynamic Power & Refrigeration Cycle Solver",
            ));
            ui.separator();
            for dk in DiagramKind::ALL {
                ui.selectable_value(&mut state.diagram_kind, dk, dk.label(lang));
            }
        });
        ui.add_space(4.0);

        let mut changed = false;
        let render_controls = |ui: &mut Ui, state: &mut AppState, changed: &mut bool| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new(lang.pick("사이클 종류 & 작동유체", "Cycle & Fluid")).strong());
                egui::ComboBox::from_id_salt("cycle_kind_cb")
                    .width(ui.available_width() - 8.0)
                    .selected_text(lang.pick(
                        state.cycle_cfg.kind.label_ko(),
                        state.cycle_cfg.kind.label_en(),
                    ))
                    .show_ui(ui, |ui| {
                        for k in CycleKind::ALL {
                            if ui
                                .selectable_value(
                                    &mut state.cycle_cfg.kind,
                                    k,
                                    lang.pick(k.label_ko(), k.label_en()),
                                )
                                .changed()
                            {
                                state.cycle_cfg = CycleConfig::preset(k);
                                *changed = true;
                            }
                        }
                    });

                egui::ComboBox::from_id_salt("cycle_fluid_cb")
                    .width(ui.available_width() - 8.0)
                    .selected_text(lang.pick(
                        state.cycle_cfg.fluid.label_ko(),
                        state.cycle_cfg.fluid.label_en(),
                    ))
                    .show_ui(ui, |ui| {
                        for f in FluidKind::ALL {
                            *changed |= ui
                                .selectable_value(
                                    &mut state.cycle_cfg.fluid,
                                    f,
                                    lang.pick(f.label_ko(), f.label_en()),
                                )
                                .changed();
                        }
                    });

                *changed |= ui
                    .add(
                        Slider::new(&mut state.cycle_cfg.mass_flow_kg_s, 0.01..=200.0)
                            .logarithmic(true)
                            .text(lang.pick("질량유량 [kg/s]", "Mass Flow [kg/s]")),
                    )
                    .changed();

                match state.cycle_cfg.kind {
                    CycleKind::Otto | CycleKind::Diesel | CycleKind::Stirling => {
                        *changed |= ui
                            .add(
                                Slider::new(&mut state.cycle_cfg.compression_ratio, 2.0..=24.0)
                                    .text(lang.pick("압축비 r_v", "Compression Ratio")),
                            )
                            .changed();
                        if state.cycle_cfg.kind == CycleKind::Diesel {
                            *changed |= ui
                                .add(
                                    Slider::new(&mut state.cycle_cfg.cutoff_ratio, 1.2..=3.5)
                                        .text(lang.pick("단절비 r_c", "Cutoff Ratio")),
                                )
                                .changed();
                        }
                    }
                    _ => {
                        let mut p_hi_bar = state.cycle_cfg.p_high_pa * 1e-5;
                        if ui
                            .add(
                                Slider::new(&mut p_hi_bar, 2.0..=280.0)
                                    .logarithmic(true)
                                    .text(lang.pick("고압측 압력 [bar]", "High Pressure [bar]")),
                            )
                            .changed()
                        {
                            state.cycle_cfg.p_high_pa = p_hi_bar * 1e5;
                            *changed = true;
                        }
                        let mut p_lo_kpa = state.cycle_cfg.p_low_pa * 1e-3;
                        if ui
                            .add(
                                Slider::new(&mut p_lo_kpa, 4.0..=2000.0)
                                    .logarithmic(true)
                                    .text(lang.pick("저압측 압력 [kPa]", "Low Pressure [kPa]")),
                            )
                            .changed()
                        {
                            state.cycle_cfg.p_low_pa = p_lo_kpa * 1e3;
                            *changed = true;
                        }
                        // Guard: the low-side pressure must stay below the high side (pressure ratio > 1),
                        // otherwise the solver fails and stale results stay on screen.
                        if state.cycle_cfg.p_low_pa >= state.cycle_cfg.p_high_pa * 0.95 {
                            state.cycle_cfg.p_low_pa = (state.cycle_cfg.p_high_pa * 0.5).max(4.0e3);
                            if state.cycle_cfg.p_low_pa >= state.cycle_cfg.p_high_pa {
                                state.cycle_cfg.p_high_pa = state.cycle_cfg.p_low_pa * 2.0;
                            }
                            *changed = true;
                        }
                    }
                }

                let mut t_hi_c = state.cycle_cfg.t_high_k - 273.15;
                if ui
                    .add(
                        Slider::new(&mut t_hi_c, 25.0..=2200.0)
                            .text(lang.pick("최고/입구 온도 [°C]", "Peak Temp [°C]")),
                    )
                    .changed()
                {
                    state.cycle_cfg.t_high_k = t_hi_c + 273.15;
                    *changed = true;
                }

                if state.cycle_cfg.kind == CycleKind::Turbojet {
                    *changed |= ui
                        .add(
                            Slider::new(&mut state.cycle_cfg.flight_mach, 0.0..=2.2)
                                .text(lang.pick("비행 마하수 M₀", "Flight Mach M₀")),
                        )
                        .changed();
                }

                if state.ux_level == UxLevel::Expert {
                    *changed |= ui
                        .add(
                            Slider::new(&mut state.cycle_cfg.eta_turbine, 0.50..=1.0)
                                .text(lang.pick("터빈 등엔트로피 효율", "Turbine Eta_s")),
                        )
                        .changed();
                    *changed |= ui
                        .add(
                            Slider::new(&mut state.cycle_cfg.eta_compressor, 0.50..=1.0)
                                .text(lang.pick("압축기/펌프 효율", "Comp/Pump Eta_s")),
                        )
                        .changed();
                    if matches!(
                        state.cycle_cfg.kind,
                        CycleKind::Brayton
                            | CycleKind::Stirling
                            | CycleKind::SupercriticalCo2
                            | CycleKind::OrganicRankine
                    ) {
                        *changed |= ui
                            .add(
                                Slider::new(
                                    &mut state.cycle_cfg.regenerator_effectiveness,
                                    0.0..=0.95,
                                )
                                .text(lang.pick("재생기 유용도 ε", "Recuperator ε")),
                            )
                            .changed();
                    }
                    if state.cycle_cfg.kind == CycleKind::Rankine {
                        *changed |= ui
                            .checkbox(
                                &mut state.cycle_cfg.enable_reheat,
                                lang.pick("1단 재열기(Reheat) 적용", "Enable Single Reheat"),
                            )
                            .changed();
                    }
                    if state.cycle_cfg.kind == CycleKind::VaporCompression {
                        *changed |= ui
                            .add(
                                Slider::new(&mut state.cycle_cfg.superheat_k, 0.0..=20.0)
                                    .text(lang.pick("증발기 과열도 [K]", "Superheat [K]")),
                            )
                            .changed();
                        *changed |= ui
                            .add(
                                Slider::new(&mut state.cycle_cfg.subcooling_k, 0.0..=15.0)
                                    .text(lang.pick("응축기 과냉도 [K]", "Subcooling [K]")),
                            )
                            .changed();
                    }
                }

                ui.add_space(4.0);
                if ui
                    .button(lang.pick(
                        "🔗 사이클 열조건을 3D 부품 경계조건으로 적용",
                        "🔗 Apply Cycle Boundary Condition to 3D FEA",
                    ))
                    .on_hover_text(lang.pick(
                        "사이클의 작동 온도와 열부하를 3D 열전달 시뮬레이터의 경계조건으로 바로 전달합니다 (제트엔진 선택 시 고압 터빈 블레이드 3D 모델로 자동 연동)",
                        "Couples cycle fluid temperature to 3D FEA (Turbojet auto-loads the 3D HPT Turbine Blade model)",
                    ))
                    .clicked()
                {
                    if let Some(ref cyc) = state.cycle_result.clone() {
                        state.push_undo_snapshot();
                        if state.cycle_cfg.kind == CycleKind::Turbojet {
                            state.active_preset_3d = ThermalPreset3D::JetEngineTurbineBlade;
                            let mut blade =
                                ThermalScene3D::from_preset(ThermalPreset3D::JetEngineTurbineBlade);
                            // Couple combustor TIT (state 3) with ~100K film-cooling recovery to 3D blade gas temp
                            if let Some(tit) = cyc.states.get(3) {
                                blade.t_ambient_k = (tit.state.t_k - 100.0).clamp(900.0, 1700.0);
                            }
                            // Couple compressor exit bleed air (state 2) to internal blade cooling channels
                            if let Some(comp_out) = cyc.states.get(2) {
                                let t_bleed = comp_out.state.t_k.clamp(450.0, 950.0);
                                for b in &mut blade.bodies {
                                    if b.name.starts_with("Cooling_Channel") {
                                        b.fixed_temperature_k = Some(t_bleed);
                                    }
                                }
                            }
                            state.scene_3d = blade;
                            state.sync_hidden_bodies_len();
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                        } else if let Some(first_st) = cyc.states.first() {
                            state.scene_3d.t_ambient_k = first_st.state.t_k.clamp(240.0, 600.0);
                        }
                        state.start_3d_solver_async();
                        state.tab = WorkspaceTab::Thermal3D;
                    }
                }
            });
        };

        let render_sweep = |ui: &mut Ui, state: &mut AppState| {
            ui.add_space(6.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "📈 파라미터 민감도 스윕 (Parametric Sweep)",
                            "📈 Parametric Sensitivity Sweep",
                        ))
                        .strong(),
                    );
                    let mut sweep_changed = false;
                    egui::ComboBox::from_id_salt("cycle_sweep_param_cb")
                        .width(200.0)
                        .selected_text(lang.pick(
                            state.sweep_param.label_ko(),
                            state.sweep_param.label_en(),
                        ))
                        .show_ui(ui, |ui| {
                            for sp in CycleSweepParam::ALL {
                                sweep_changed |= ui
                                    .selectable_value(
                                        &mut state.sweep_param,
                                        sp,
                                        lang.pick(sp.label_ko(), sp.label_en()),
                                    )
                                    .changed();
                            }
                        });
                    if sweep_changed {
                        state.sweep_result =
                            sweep_cycle_parameter(&state.cycle_cfg, state.sweep_param, 11);
                    }
                });
                draw_parametric_sweep_chart(ui, &state.sweep_result, lang);
            });
        };

        if is_compact {
            if let Some(ref cyc) = state.cycle_result {
                draw_cycle_summary_and_tables(ui, cyc, lang, true);
                ui.add_space(6.0);
                draw_cycle_diagram(ui, cyc, state.diagram_kind, lang);
            }
            ui.add_space(6.0);
            render_controls(ui, state, &mut changed);
            if changed {
                state.run_cycle_solver();
            }
            if let Some(ref cyc) = state.cycle_result {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(lang.pick(
                        "제2법칙 기기별 엑서지 파괴량 (Exergy Destruction)",
                        "2nd-Law Component Exergy Destruction",
                    ))
                    .strong(),
                );
                draw_exergy_bars(ui, cyc, lang);
            }
            render_sweep(ui, state);
        } else {
            ui.columns(2, |cols| {
                render_controls(&mut cols[0], state, &mut changed);
                if changed {
                    state.run_cycle_solver();
                }
                render_sweep(&mut cols[0], state);
                if let Some(ref cyc) = state.cycle_result {
                    cols[0].add_space(6.0);
                    cols[0].label(
                        RichText::new(lang.pick(
                            "제2법칙 기기별 엑서지 파괴량 (Exergy Destruction)",
                            "2nd-Law Component Exergy Destruction",
                        ))
                        .strong(),
                    );
                    draw_exergy_bars(&mut cols[0], cyc, lang);
                }

                if let Some(ref cyc) = state.cycle_result {
                    draw_cycle_diagram(&mut cols[1], cyc, state.diagram_kind, lang);
                    cols[1].add_space(6.0);
                    draw_cycle_summary_and_tables(&mut cols[1], cyc, lang, false);
                }
            });
        }
    });
}

fn draw_cycle_summary_and_tables(ui: &mut Ui, cyc: &CycleResult, lang: Lang, is_compact: bool) {
    let kpis: [(&str, String, Color32); 4] = if let Some(cop_c) = cyc.cop_cooling {
        [
            (
                lang.pick("냉방 COP", "COP_cool"),
                format!("{cop_c:.2}"),
                Color32::from_rgb(96, 185, 255),
            ),
            (
                lang.pick("난방 COP", "COP_heat"),
                format!("{:.2}", cyc.cop_heating.unwrap_or(cop_c + 1.0)),
                Color32::from_rgb(252, 146, 76),
            ),
            (
                lang.pick("제2법칙 효율", "2nd-Law Eff"),
                format!("{:.1} %", cyc.second_law_efficiency * 100.0),
                Color32::from_rgb(110, 231, 183),
            ),
            (
                lang.pick("엑서지 손실", "Exergy Loss"),
                format!("{:.1} kW", cyc.total_exergy_destruction_w * 1e-3),
                theme::DANGER,
            ),
        ]
    } else {
        [
            (
                lang.pick("제1법칙 열효율", "1st-Law Eff"),
                format!("{:.2} %", cyc.thermal_efficiency * 100.0),
                Color32::from_rgb(252, 186, 68),
            ),
            (
                lang.pick("순 출력", "Net Power"),
                format!("{:.1} kW", cyc.net_power_w * 1e-3),
                Color32::from_rgb(96, 185, 255),
            ),
            (
                lang.pick("제2법칙 효율", "2nd-Law Eff"),
                format!("{:.1} %", cyc.second_law_efficiency * 100.0),
                Color32::from_rgb(110, 231, 183),
            ),
            (
                lang.pick("엑서지 손실", "Exergy Loss"),
                format!("{:.1} kW", cyc.total_exergy_destruction_w * 1e-3),
                theme::DANGER,
            ),
        ]
    };

    if is_compact {
        ui.columns(2, |cols| {
            metric_box(&mut cols[0], kpis[0].0, &kpis[0].1, kpis[0].2);
            metric_box(&mut cols[1], kpis[1].0, &kpis[1].1, kpis[1].2);
        });
        ui.add_space(4.0);
        ui.columns(2, |cols| {
            metric_box(&mut cols[0], kpis[2].0, &kpis[2].1, kpis[2].2);
            metric_box(&mut cols[1], kpis[3].0, &kpis[3].1, kpis[3].2);
        });
    } else {
        ui.columns(4, |cols| {
            for (i, (title, val, col)) in kpis.iter().enumerate() {
                metric_box(&mut cols[i], title, val, *col);
            }
        });
    }

    if let Some(ref p) = cyc.propulsion {
        ui.add_space(6.0);
        let pkpis: [(&str, String, Color32); 4] = [
            (
                lang.pick("순 추력 (비추력)", "Thrust (Spec.)"),
                format!("{:.1} kN ({:.0})", p.thrust_kn, p.specific_thrust_n_s_kg),
                Color32::from_rgb(251, 146, 60),
            ),
            (
                lang.pick("배기 / 비행 속도", "Jet / Flight Vel"),
                format!(
                    "{:.0} / {:.0} m/s",
                    p.exhaust_velocity_m_s, p.flight_velocity_m_s
                ),
                theme::ACCENT_BRIGHT,
            ),
            (
                lang.pick("연료소비율 TSFC", "TSFC"),
                format!("{:.1} g/(kN·s)", p.tsfc_g_kn_s),
                Color32::from_rgb(253, 224, 71),
            ),
            (
                lang.pick("추진 / 종합 효율", "η_p / η_overall"),
                format!(
                    "{:.1}% / {:.1}%",
                    p.propulsive_efficiency * 100.0,
                    p.overall_efficiency * 100.0
                ),
                Color32::from_rgb(134, 239, 172),
            ),
        ];
        if is_compact {
            ui.columns(2, |cols| {
                metric_box(&mut cols[0], pkpis[0].0, &pkpis[0].1, pkpis[0].2);
                metric_box(&mut cols[1], pkpis[1].0, &pkpis[1].1, pkpis[1].2);
            });
            ui.add_space(4.0);
            ui.columns(2, |cols| {
                metric_box(&mut cols[0], pkpis[2].0, &pkpis[2].1, pkpis[2].2);
                metric_box(&mut cols[1], pkpis[3].0, &pkpis[3].1, pkpis[3].2);
            });
        } else {
            ui.columns(4, |cols| {
                for (i, (title, val, col)) in pkpis.iter().enumerate() {
                    metric_box(&mut cols[i], title, val, *col);
                }
            });
        }
    }

    ui.add_space(6.0);
    ScrollArea::horizontal()
        .id_salt("cycle_states_hscroll")
        .show(ui, |ui| {
            egui::Grid::new("cycle_states_grid")
                .striped(true)
                .min_col_width(54.0)
                .show(ui, |ui| {
                    ui.strong(lang.pick("상태점", "State"));
                    ui.strong("T [°C]");
                    ui.strong("P [kPa]");
                    ui.strong("h [kJ/kg]");
                    ui.strong("s [kJ/kg·K]");
                    ui.strong(lang.pick("건도/상", "Phase"));
                    ui.end_row();
                    for sp in &cyc.states {
                        let s = &sp.state;
                        ui.label(lang.pick(&sp.name_ko, &sp.name_en));
                        ui.monospace(format!("{:.1}", s.t_celsius()));
                        ui.monospace(format!("{:.1}", s.p_kpa()));
                        ui.monospace(format!("{:.1}", s.h_j_kg * 1e-3));
                        ui.monospace(format!("{:.4}", s.s_j_kg_k * 1e-3));
                        ui.label(s.quality.map(|q| format!("x={q:.3}")).unwrap_or_else(|| {
                            lang.pick(s.phase.label_ko(), s.phase.label_en()).into()
                        }));
                        ui.end_row();
                    }
                });
        });
}

fn draw_props_and_hx_tab(ui: &mut Ui, state: &mut AppState, is_compact: bool) {
    let lang = state.lang;
    ScrollArea::vertical().show(ui, |ui| {
        let render_eos = |ui: &mut Ui, state: &mut AppState| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.heading(lang.pick(
                    "🌊 실제유체 상태방정식(EOS) 계산기",
                    "🌊 Real-Fluid EOS Flash Calculator",
                ));
                let mut ch = false;
                egui::ComboBox::from_id_salt("eos_fluid_sel")
                    .selected_text(
                        lang.pick(state.eos_fluid.label_ko(), state.eos_fluid.label_en()),
                    )
                    .show_ui(ui, |ui| {
                        for f in FluidKind::ALL {
                            ch |= ui
                                .selectable_value(
                                    &mut state.eos_fluid,
                                    f,
                                    lang.pick(f.label_ko(), f.label_en()),
                                )
                                .changed();
                        }
                    });
                ui.horizontal(|ui| {
                    for (p, lbl) in [
                        (FlashPairUi::PT, "(P, T)"),
                        (FlashPairUi::PH, "(P, h)"),
                        (FlashPairUi::PS, "(P, s)"),
                        (FlashPairUi::PX, "(P, x)"),
                        (FlashPairUi::TX, "(T, x)"),
                    ] {
                        ch |= ui.selectable_value(&mut state.eos_pair, p, lbl).changed();
                    }
                });

                if state.eos_pair != FlashPairUi::TX {
                    ch |= ui
                        .add(
                            Slider::new(&mut state.eos_p_bar, 0.05..=300.0)
                                .logarithmic(true)
                                .text("P [bar]"),
                        )
                        .changed();
                }
                if matches!(state.eos_pair, FlashPairUi::PT | FlashPairUi::TX) {
                    ch |= ui
                        .add(Slider::new(&mut state.eos_t_c, -180.0..=1500.0).text("T [°C]"))
                        .changed();
                }
                if state.eos_pair == FlashPairUi::PH {
                    ch |= ui
                        .add(Slider::new(&mut state.eos_h_kj, -200.0..=4200.0).text("h [kJ/kg]"))
                        .changed();
                }
                if state.eos_pair == FlashPairUi::PS {
                    ch |= ui
                        .add(Slider::new(&mut state.eos_s_kj, 0.0..=10.5).text("s [kJ/(kg·K)]"))
                        .changed();
                }
                if matches!(state.eos_pair, FlashPairUi::PX | FlashPairUi::TX) {
                    ch |= ui
                        .add(Slider::new(&mut state.eos_quality, 0.0..=1.0).text("Quality x"))
                        .changed();
                }
                if ch {
                    state.update_eos();
                }

                if state.eos_state.is_none() {
                    ui.colored_label(
                        crate::theme::WARNING,
                        lang.pick(
                            "⚠ 입력 조건에서 상태량을 계산할 수 없습니다 (예: 포화 범위 밖의 건도 x, 임계점 초과 T). 값을 조정해 주세요.",
                            "⚠ No valid state for these inputs (e.g. quality outside the saturation range or T above critical). Adjust the inputs.",
                        ),
                    );
                }

                if let Some(ref st) = state.eos_state {
                    ui.separator();
                    egui::Grid::new("eos_out_grid")
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label(lang.pick("상 영역 (Phase)", "Phase"));
                            ui.strong(lang.pick(st.phase.label_ko(), st.phase.label_en()));
                            ui.end_row();
                            ui.label("T / P");
                            ui.monospace(format!(
                                "{:.2} °C ({:.2} K) / {:.3} bar",
                                st.t_celsius(),
                                st.t_k,
                                st.p_bar()
                            ));
                            ui.end_row();
                            ui.label(lang.pick("밀도 ρ / 비체적 v", "Density / Spec Vol"));
                            ui.monospace(format!(
                                "{:.3} kg/m³ / {:.5} m³/kg",
                                st.rho_kg_m3, st.v_m3_kg
                            ));
                            ui.end_row();
                            ui.label(
                                lang.pick("엔탈피 h / 내부에너지 u", "Enthalpy h / Internal u"),
                            );
                            ui.monospace(format!(
                                "{:.2} kJ/kg / {:.2} kJ/kg",
                                st.h_j_kg * 1e-3,
                                st.u_j_kg * 1e-3
                            ));
                            ui.end_row();
                            ui.label(
                                lang.pick("엔트로피 s / 유동엑서지 ψ", "Entropy s / Exergy ψ"),
                            );
                            ui.monospace(format!(
                                "{:.4} kJ/(kg·K) / {:.2} kJ/kg",
                                st.s_j_kg_k * 1e-3,
                                st.exergy_j_kg * 1e-3
                            ));
                            ui.end_row();
                            ui.label("cp / Z / 음속 a");
                            ui.monospace(format!(
                                "{:.1} J/kg·K / Z={:.3} / {:.1} m/s",
                                st.cp_j_kg_k, st.z_factor, st.sound_speed_m_s
                            ));
                            ui.end_row();
                            ui.label("점성계수 μ / 열전도도 k / Pr");
                            ui.monospace(format!(
                                "{:.2e} Pa·s / {:.4} W/m·K / Pr={:.2}",
                                st.mu_pa_s, st.k_w_m_k, st.prandtl
                            ));
                            ui.end_row();
                        });

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(lang.pick(
                            "대류 열전달계수(Nusselt 상관식) 자동 계산",
                            "Nusselt Convection Calculator",
                        ))
                        .strong(),
                    );
                    ui.horizontal(|ui| {
                        ui.add(Slider::new(&mut state.conv_vel_m_s, 0.0..=30.0).text("V [m/s]"));
                        ui.checkbox(&mut state.conv_pipe, lang.pick("관내 유동", "Pipe"));
                    });
                    let est = estimate_convection_h(
                        state.eos_fluid,
                        st.p_pa,
                        st.t_k,
                        st.t_k + 25.0,
                        state.conv_vel_m_s,
                        state.conv_len_m,
                        state.conv_pipe,
                    );
                    ui.monospace(format!(
                        "h = {:.1} W/(m²·K) | Nu = {:.1} | Re = {:.0} ({})",
                        est.h_w_m2_k, est.nusselt, est.reynolds, est.correlation_name
                    ));
                }
            });
        };

        let render_hx = |ui: &mut Ui, state: &mut AppState| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.heading(lang.pick(
                    "🔄 열교환기 설계기 (ε-NTU & LMTD)",
                    "🔄 Heat Exchanger Designer (ε-NTU & LMTD)",
                ));
                let mut ch = false;
                egui::ComboBox::from_id_salt("hx_arr_cb")
                    .selected_text(lang.pick(
                        state.hx_spec.arrangement.label_ko(),
                        state.hx_spec.arrangement.label_en(),
                    ))
                    .show_ui(ui, |ui| {
                        for a in HxFlowArrangement::ALL {
                            ch |= ui
                                .selectable_value(
                                    &mut state.hx_spec.arrangement,
                                    a,
                                    lang.pick(a.label_ko(), a.label_en()),
                                )
                                .changed();
                        }
                    });
                let mut thi = state.hx_spec.t_hot_in_k - 273.15;
                if ui
                    .add(Slider::new(&mut thi, 20.0..=600.0).text("T_hot,in [°C]"))
                    .changed()
                {
                    state.hx_spec.t_hot_in_k = thi + 273.15;
                    ch = true;
                }
                let mut tci = state.hx_spec.t_cold_in_k - 273.15;
                if ui
                    .add(Slider::new(&mut tci, -30.0..=300.0).text("T_cold,in [°C]"))
                    .changed()
                {
                    state.hx_spec.t_cold_in_k = tci + 273.15;
                    ch = true;
                }
                ch |= ui
                    .add(
                        Slider::new(&mut state.hx_spec.m_dot_hot_kg_s, 0.05..=50.0)
                            .text("m_hot [kg/s]"),
                    )
                    .changed();
                ch |= ui
                    .add(
                        Slider::new(&mut state.hx_spec.m_dot_cold_kg_s, 0.05..=50.0)
                            .text("m_cold [kg/s]"),
                    )
                    .changed();
                ch |= ui
                    .add(
                        Slider::new(&mut state.hx_spec.u_overall_w_m2_k, 15.0..=6000.0)
                            .logarithmic(true)
                            .text("U [W/(m²·K)]"),
                    )
                    .changed();
                ch |= ui
                    .add(Slider::new(&mut state.hx_spec.area_m2, 0.2..=200.0).text("Area A [m²]"))
                    .changed();

                if ch {
                    state.hx_result = solve_heat_exchanger(&state.hx_spec);
                }
                if state.hx_spec.t_cold_in_k >= state.hx_spec.t_hot_in_k {
                    ui.colored_label(
                        theme::WARNING,
                        lang.pick(
                            "⚠ 저온측 입구 온도가 고온측 이상입니다 — 열이 반대로 흐릅니다(Q<0). 입구 온도를 확인하세요.",
                            "⚠ Cold inlet is not colder than the hot inlet — heat flows backwards (Q<0). Check the inlet temperatures.",
                        ),
                    );
                }

                ui.separator();
                let r = &state.hx_result;
                ui.columns(3, |cols| {
                    metric_box(
                        &mut cols[0],
                        lang.pick("교환 열량 Q", "Heat Duty Q"),
                        &format!("{:.1} kW", r.q_dot_w * 1e-3),
                        Color32::from_rgb(252, 165, 76),
                    );
                    metric_box(
                        &mut cols[1],
                        lang.pick("유용도 ε", "Effectiveness"),
                        &format!("{:.1} %", r.effectiveness * 100.0),
                        Color32::from_rgb(110, 231, 183),
                    );
                    metric_box(
                        &mut cols[2],
                        "LMTD / NTU",
                        &format!("{:.1}K / {:.2}", r.lmtd_k, r.ntu),
                        Color32::from_rgb(96, 185, 255),
                    );
                });
                ui.add_space(4.0);
                ui.monospace(format!(
                    "Hot Outlet: {:.1} °C | Cold Outlet: {:.1} °C | Pinch ΔT: {:.1} K",
                    r.t_hot_out_k - 273.15,
                    r.t_cold_out_k - 273.15,
                    r.pinch_dt_k
                ));
            });
        };

        let render_psychro = |ui: &mut Ui, state: &mut AppState| {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.heading(lang.pick(
                        "💧 ASHRAE 습공기선도 & 공조(HVAC) 냉각·제습 코일",
                        "💧 ASHRAE Psychrometrics & HVAC Cooling/Dehumidification Coil",
                    ));
                    let c = &state.psychro_coil;
                    let comfort_badge = if c.outlet.in_ashrae55_comfort {
                        RichText::new(lang.pick(
                            "● 급기: ASHRAE 55 쾌적영역 만족",
                            "● Supply: Within ASHRAE 55 Comfort Zone",
                        ))
                        .color(theme::SUCCESS)
                        .strong()
                    } else {
                        RichText::new(lang.pick(
                            "● 급기: ASHRAE 55 쾌적영역 외",
                            "● Supply: Outside ASHRAE 55 Comfort Zone",
                        ))
                        .color(theme::WARNING)
                    };
                    ui.label(comfort_badge);
                });

                let mut ch = false;
                let render_p_inputs = |ui: &mut Ui, state: &mut AppState, ch: &mut bool| {
                    *ch |= ui
                        .add(
                            Slider::new(&mut state.psychro_tdb_c, 0.0..=45.0)
                                .text(lang.pick("입구 건구온도 T_db [°C]", "Inlet T_db [°C]")),
                        )
                        .changed();
                    *ch |= ui
                        .add(
                            Slider::new(&mut state.psychro_rh_pct, 10.0..=100.0)
                                .text(lang.pick("입구 상대습도 RH [%]", "Inlet RH [%]")),
                        )
                        .changed();
                    *ch |= ui
                        .add(
                            Slider::new(&mut state.psychro_t_coil_c, 4.0..=40.0)
                                .text(lang.pick("코일 표면온도 ADP [°C]", "Coil ADP [°C]")),
                        )
                        .changed();
                    *ch |= ui
                        .add(
                            Slider::new(&mut state.psychro_bf, 0.05..=0.60)
                                .text(lang.pick("바이패스 계수 (BF)", "Bypass Factor")),
                        )
                        .changed();
                    *ch |= ui
                        .add(
                            Slider::new(&mut state.psychro_flow_m3_s, 0.1..=10.0)
                                .logarithmic(true)
                                .text(lang.pick("급기 풍량 [m³/s]", "Air Flow [m³/s]")),
                        )
                        .changed();

                    if *ch {
                        state.recompute_psychrometrics();
                    }

                    let c = &state.psychro_coil;
                    ui.add_space(4.0);
                    ui.columns(3, |cols| {
                        metric_box(
                            &mut cols[0],
                            lang.pick("총 냉방/가열 Q_tot", "Total Load Q"),
                            &format!("{:.2} kW", c.q_total_w * 1e-3),
                            Color32::from_rgb(252, 165, 76),
                        );
                        metric_box(
                            &mut cols[1],
                            lang.pick("현열 / 잠열 (SHR)", "Sens / Lat (SHR)"),
                            &format!(
                                "{:.1} / {:.1} kW ({:.2})",
                                c.q_sensible_w * 1e-3,
                                c.q_latent_w * 1e-3,
                                c.sensible_heat_ratio
                            ),
                            Color32::from_rgb(96, 185, 255),
                        );
                        metric_box(
                            &mut cols[2],
                            lang.pick("제습 응축수량", "Condensate"),
                            &format!("{:.2} kg/h", c.condensate_kg_h),
                            Color32::from_rgb(110, 231, 183),
                        );
                    });
                    ui.add_space(4.0);
                    ui.monospace(format!(
                        "Inlet : T_db={:.1}°C | RH={:.0}% | T_wb={:.1}°C | T_dp={:.1}°C | W={:.2} g/kg | h={:.1} kJ/kg",
                        c.inlet.t_db_c(),
                        c.inlet.rh * 100.0,
                        c.inlet.t_wb_c(),
                        c.inlet.t_dp_c(),
                        c.inlet.w_g_per_kg(),
                        c.inlet.h_kj_per_kg(),
                    ));
                    ui.monospace(format!(
                        "Supply: T_db={:.1}°C | RH={:.0}% | T_wb={:.1}°C | T_dp={:.1}°C | W={:.2} g/kg | h={:.1} kJ/kg",
                        c.outlet.t_db_c(),
                        c.outlet.rh * 100.0,
                        c.outlet.t_wb_c(),
                        c.outlet.t_dp_c(),
                        c.outlet.w_g_per_kg(),
                        c.outlet.h_kj_per_kg(),
                    ));
                };

                if is_compact {
                    render_p_inputs(ui, state, &mut ch);
                    ui.add_space(6.0);
                    draw_psychrometric_chart(ui, &state.psychro_coil, lang);
                } else {
                    ui.columns(2, |cols| {
                        render_p_inputs(&mut cols[0], state, &mut ch);
                        draw_psychrometric_chart(&mut cols[1], &state.psychro_coil, lang);
                    });
                }
            });
        };

        render_psychro(ui, state);
        ui.add_space(8.0);
        if is_compact {
            render_eos(ui, state);
            ui.add_space(8.0);
            render_hx(ui, state);
        } else {
            ui.columns(2, |cols| {
                render_eos(&mut cols[0], state);
                render_hx(&mut cols[1], state);
            });
        }
    });
}

fn draw_kreate_mcp_tab(ui: &mut Ui, state: &mut AppState) {
    let lang = state.lang;
    ScrollArea::vertical().show(ui, |ui| {
        ui.heading(lang.pick(
            "🔗 Kreate 3D CAD 실시간 양방향 코디자인 스튜디오 & AI MCP 허브",
            "🔗 Kreate Live 3D CAD Co-Design Studio & AI MCP Hub",
        ));
        ui.add_space(6.0);

        // Card 1: Kreate Live Bridge, Auto-Sync Watch, Contact Detection & Per-Part Thermal Table
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.subheading_or_strong(lang.pick(
                    "1. Kreate 실시간 브리지 & 자동 동기화 (bridge.json)",
                    "1. Kreate Live Socket Bridge & Auto-Sync",
                ));
                if ui.button(lang.pick("🔄 다시 검색", "🔄 Rescan Kreate")).clicked() {
                    state.refresh_kreate();
                }
                ui.checkbox(
                    &mut state.kreate_auto_watch,
                    lang.pick("👁 실시간 자동 동기화 (1.5s)", "👁 Live Watch (1.5s)"),
                )
                .on_hover_text(lang.pick(
                    "Kreate에서 부품 크기·위치를 수정하면 자동으로 메쉬를 다시 가져와 3D 열해석을 갱신합니다",
                    "Automatically re-pulls and re-solves whenever CAD geometry changes inside Kreate",
                ));
                ui.checkbox(
                    &mut state.kreate_auto_push_colors,
                    lang.pick("🎨 해석 후 자동 색상 반영", "🎨 Auto-Colorize Kreate"),
                );
                if let Some(ep) = state.kreate_endpoint.clone() {
                    if ui
                        .button(lang.pick("↩ Kreate 실행취소", "↩ Kreate Undo"))
                        .clicked()
                    {
                        match kreate_undo(&ep) {
                            Ok(_) => state.status_toast = "Kreate 실행취소(Undo) 완료".into(),
                            Err(e) => state.status_toast = format!("Kreate Undo 실패: {e}"),
                        }
                    }
                    if ui
                        .button(lang.pick("↪ 다시실행", "↪ Redo"))
                        .clicked()
                    {
                        match kreate_redo(&ep) {
                            Ok(_) => state.status_toast = "Kreate 다시실행(Redo) 완료".into(),
                            Err(e) => state.status_toast = format!("Kreate Redo 실패: {e}"),
                        }
                    }
                }
            });

            if let Some(ep) = state.kreate_endpoint.clone() {
                ui.colored_label(
                    theme::SUCCESS,
                    format!(
                        "● Kreate 실행 중 — 127.0.0.1:{} (PID: {:?}, {})",
                        ep.port,
                        ep.pid,
                        ep.source_file.display()
                    ),
                );
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(lang.pick(
                            "📥 선택 메쉬 + 접촉 자동감지 열해석",
                            "📥 Pull Selected + Contacts & Solve",
                        ))
                        .clicked()
                    {
                        state.pull_from_kreate_and_solve(true);
                    }
                    if ui
                        .button(lang.pick(
                            "📥 전체 씬 + 접촉 자동감지 열해석",
                            "📥 Pull Entire Scene + Contacts & Solve",
                        ))
                        .clicked()
                    {
                        state.pull_from_kreate_and_solve(false);
                    }
                    if ui
                        .button(lang.pick(
                            "🔍 접촉면(TIM)·간섭 자동감지",
                            "🔍 Auto-Detect Contacts / Overlaps",
                        ))
                        .clicked()
                    {
                        state.detect_kreate_contacts_now(false);
                    }
                    ui.add(
                        egui::DragValue::new(&mut state.kreate_contact_tim_r_mm2)
                            .range(0.0..=500.0)
                            .prefix("TIM R''_c=")
                            .suffix(" mm²K/W"),
                    );
                });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(lang.pick(
                            "🌡 고해상도 열화상 GLB Kreate에 임포트",
                            "🌡 Import Per-Vertex Thermal GLB to Kreate",
                        ))
                        .on_hover_text(lang.pick(
                            "연속 정점 컬러맵(COLOR_0)이 입혀진 3D 열화상 메쉬를 Kreate 뷰포트에 직접 임포트합니다 (Undo 1단계)",
                            "Imports continuous per-vertex FLIR thermal heatmap .glb straight into Kreate",
                        ))
                        .clicked()
                    {
                        if let Some(ref sol) = state.solution_3d {
                            match push_thermal_glb_to_kreate(&ep, sol, state.colormap) {
                                Ok((p, _)) => {
                                    state.status_toast = format!(
                                        "Kreate에 고해상도 열화상 GLB를 임포트했습니다! ({})",
                                        p.display()
                                    );
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                    if ui
                        .button(lang.pick(
                            "📍 핫스팟 3D 마커 핀 Kreate에 표시",
                            "📍 Drop 3D Hotspot Marker Pin in Kreate",
                        ))
                        .on_hover_text(lang.pick(
                            "최고온도(T_max) 3D 좌표에 발광 구 + 포인터 콘 마커를 Kreate에 배치합니다",
                            "Places a 3D sphere + pointer cone pin at exact simulated T_max hotspot inside Kreate",
                        ))
                        .clicked()
                    {
                        if let Some(ref sol) = state.solution_3d {
                            match push_hotspot_markers_to_kreate(&ep, sol) {
                                Ok(_) => {
                                    state.status_toast = format!(
                                        "Kreate에 핫스팟({:.1}°C) 3D 마커 핀을 생성했습니다!",
                                        sol.t_max_k - 273.15
                                    );
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                    if ui
                        .button(lang.pick(
                            "🎨 부품별 온도 색상 Kreate 재질에 반영",
                            "🎨 Colorize Objects in Kreate by Temp",
                        ))
                        .clicked()
                    {
                        if let Some(ref sol) = state.solution_3d {
                            let pairs: Vec<(String, f64)> = sol
                                .body_summaries
                                .iter()
                                .map(|b| (b.name.clone(), b.t_max_k))
                                .collect();
                            match push_thermal_colors_to_kreate(
                                &ep,
                                &pairs,
                                sol.t_min_k,
                                sol.t_max_k,
                                state.colormap,
                            ) {
                                Ok(_) => {
                                    state.status_toast =
                                        "Kreate 오브젝트 재질에 열분포 색상을 적용했습니다!".into();
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                });

                if !state.kreate_objects.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(lang.pick(
                            "부품별 열물성 · 발열량 매핑 (Kreate 실시간 수정 시에도 설정 자동 유지)",
                            "Per-Object Thermal Assignments (Preserved across Kreate Live Re-Syncs)",
                        ))
                        .strong(),
                    );
                    egui::Grid::new("kreate_obj_grid").striped(true).show(ui, |ui| {
                        ui.strong(lang.pick("Kreate 오브젝트", "Object"));
                        ui.strong(lang.pick("선택", "Sel"));
                        ui.strong(lang.pick("크기 (m)", "Size (m)"));
                        ui.strong(lang.pick("할당 재질", "Material"));
                        ui.strong(lang.pick("발열 Q [W]", "Heat Q [W]"));
                        ui.strong(lang.pick("고정온도", "Fixed T"));
                        ui.end_row();
                        let objs_clone = state.kreate_objects.clone();
                        for (idx, o) in objs_clone.iter().enumerate() {
                            let entry = state
                                .kreate_assignments
                                .entry(o.name.clone())
                                .or_insert_with(|| KreateThermalAssignment {
                                    material: infer_material_from_name(&o.name)
                                        .unwrap_or(SolidMaterialId::Aluminum6063),
                                    heat_power_w: 0.0,
                                    fixed_temperature_c: None,
                                });
                            ui.label(&o.name);
                            ui.label(if o.selected { "✔" } else { "-" });
                            ui.monospace(format!(
                                "{:.3}×{:.3}×{:.3}",
                                o.dimensions_m[0], o.dimensions_m[1], o.dimensions_m[2]
                            ));
                            egui::ComboBox::from_id_salt(("kreate_mat", idx))
                                .width(135.0)
                                .selected_text(format!("{:?}", entry.material))
                                .show_ui(ui, |ui| {
                                    for &m in &SolidMaterialId::PRESETS {
                                        ui.selectable_value(
                                            &mut entry.material,
                                            m,
                                            format!("{m:?}"),
                                        );
                                    }
                                });
                            ui.add(
                                egui::DragValue::new(&mut entry.heat_power_w)
                                    .range(0.0..=500.0)
                                    .speed(0.5)
                                    .suffix(" W"),
                            );
                            let mut has_fixed = entry.fixed_temperature_c.is_some();
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut has_fixed, "").changed() {
                                    entry.fixed_temperature_c =
                                        if has_fixed { Some(22.0) } else { None };
                                }
                                if let Some(ref mut tc) = entry.fixed_temperature_c {
                                    ui.add(
                                        egui::DragValue::new(tc)
                                            .range(-40.0..=400.0)
                                            .suffix(" °C"),
                                    );
                                }
                            });
                            ui.end_row();
                        }
                    });
                }

                if !state.kreate_contacts.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(lang.pick(
                            "감지된 Kreate 어셈블리 접촉면(TIM) 및 간섭",
                            "Detected Kreate Assembly Contacts (TIM) & Interferences",
                        ))
                        .strong(),
                    );
                    egui::Grid::new("kreate_contacts_grid").striped(true).show(ui, |ui| {
                        ui.strong("Part A");
                        ui.strong("Part B");
                        ui.strong(lang.pick("상태", "Status"));
                        ui.strong(lang.pick("겹침 깊이 [mm]", "Overlap [mm]"));
                        ui.end_row();
                        for c in &state.kreate_contacts {
                            ui.label(&c.body_a);
                            ui.label(&c.body_b);
                            let col = if c.contact_kind == "touching" {
                                theme::SUCCESS
                            } else {
                                Color32::from_rgb(251, 146, 60)
                            };
                            ui.colored_label(col, &c.contact_kind);
                            ui.monospace(format!("{:.3}", c.overlap_depth_m * 1e3));
                            ui.end_row();
                        }
                    });
                }
            } else {
                ui.label(lang.pick(
                    "현재 이 PC에서 실행 중인 Kreate 소켓(bridge.json)이 감지되지 않았습니다. Kreate 앱을 켜면 실시간 자동 동기화·접촉 감지·고해상도 열화상 GLB 임포트·핫스팟 마커 핀이 활성화되며, 오프라인에서도 .stl / .obj / .glb 및 아래 3D 열설계 생성기를 즉시 시뮬레이션할 수 있습니다.",
                    "Kreate is not currently running on this machine. Launch Kreate for live auto-watch, contact auto-detection, thermal GLB import, and 3D hotspot pins — or simulate the parametric assemblies below offline.",
                ));
            }
        });

        ui.add_space(8.0);

        // Card 2: Parametric Thermal CAD Assembly Generators -> Kreate Live Push & KThermo Solve
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.subheading_or_strong(lang.pick(
                "2. 파라메트릭 열설계 3D CAD 어셈블리 생성기 (KThermo 해석 ↔ Kreate 즉시 생성)",
                "2. Parametric Thermal CAD Assembly Generators (Simulate in KThermo ↔ Push to Kreate)",
            ));
            ui.add_space(4.0);
            ui.columns(3, |cols| {
                // Generator A: CPU Finned Heatsink
                egui::Frame::group(cols[0].style()).show(&mut cols[0], |ui| {
                    ui.strong(lang.pick("🔥 CPU 핀 방열판", "🔥 CPU Finned Heatsink"));
                    ui.monospace(format!(
                        "{} fins | H={:.0}mm | {:.0}W | {:?}",
                        state.heatsink_params.fin_count,
                        state.heatsink_params.fin_height_m * 1e3,
                        state.heatsink_params.heat_load_w,
                        state.heatsink_params.material
                    ));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(lang.pick("▶ 3D 해석", "▶ Solve 3D")).clicked() {
                            state.push_undo_snapshot();
                            state.scene_3d = ThermalScene3D::from_heatsink(&state.heatsink_params);
                            state.sync_hidden_bodies_len();
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                            state.start_3d_solver_async();
                            state.tab = WorkspaceTab::Thermal3D;
                        }
                        if ui
                            .button(lang.pick("🚀 Kreate에 생성", "🚀 Push to Kreate"))
                            .clicked()
                        {
                            if let Some(ep) = discover_kreate() {
                                state.kreate_endpoint = Some(ep.clone());
                                match push_heatsink_to_kreate(&ep, &state.heatsink_params) {
                                    Ok(_) => {
                                        state.status_toast =
                                            "Kreate에 파라메트릭 방열판을 생성했습니다!".into();
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    "실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.".into();
                            }
                        }
                    });
                });

                // Generator B: EV Battery Module + Liquid Cold-Plate
                egui::Frame::group(cols[1].style()).show(&mut cols[1], |ui| {
                    ui.strong(lang.pick(
                        "⚡ EV 배터리 + 수냉 콜드플레이트",
                        "⚡ EV Battery + Liquid Cold-Plate",
                    ));
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.rows)
                                .range(1..=6)
                                .prefix("행="),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.cols)
                                .range(1..=6)
                                .prefix("열="),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.heat_per_cell_w)
                                .range(1.0..=50.0)
                                .suffix("W/셀"),
                        );
                    });
                    let mut cool_c = state.battery_spec.coolant_temp_k - 273.15;
                    if ui
                        .add(Slider::new(&mut cool_c, 5.0..=45.0).text(lang.pick("냉각수 °C", "Coolant °C")))
                        .changed()
                    {
                        state.battery_spec.coolant_temp_k = cool_c + 273.15;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(lang.pick("▶ 3D 해석", "▶ Solve 3D")).clicked() {
                            state.push_undo_snapshot();
                            state.scene_3d =
                                ThermalScene3D::from_battery_coldplate(&state.battery_spec);
                            state.sync_hidden_bodies_len();
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                            state.start_3d_solver_async();
                            state.tab = WorkspaceTab::Thermal3D;
                        }
                        if ui
                            .button(lang.pick("🚀 Kreate에 생성", "🚀 Push to Kreate"))
                            .clicked()
                        {
                            if let Some(ep) = discover_kreate() {
                                state.kreate_endpoint = Some(ep.clone());
                                match push_battery_coldplate_to_kreate(&ep, &state.battery_spec) {
                                    Ok(_) => {
                                        state.status_toast = format!(
                                            "Kreate에 {}×{} 배터리 팩 + 수냉 콜드플레이트·매니폴드를 생성했습니다!",
                                            state.battery_spec.rows, state.battery_spec.cols
                                        );
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    "실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.".into();
                            }
                        }
                    });
                });

                // Generator C: Shell-and-Tube Heat Exchanger
                egui::Frame::group(cols[2].style()).show(&mut cols[2], |ui| {
                    ui.strong(lang.pick(
                        "🔄 다관식 열교환기 (Shell & Tube)",
                        "🔄 Shell-and-Tube Heat Exchanger",
                    ));
                    ui.monospace(format!(
                        "Q={:.1} kW | A={:.1} m² | ε={:.0}%",
                        state.hx_result.q_dot_w * 1e-3,
                        state.hx_spec.area_m2,
                        state.hx_result.effectiveness * 100.0
                    ));
                    ui.monospace(format!(
                        "LMTD={:.1}K | Hot {:.0}°C→{:.0}°C",
                        state.hx_result.lmtd_k,
                        state.hx_spec.t_hot_in_k - 273.15,
                        state.hx_result.t_hot_out_k - 273.15
                    ));
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .button(lang.pick("📐 설계 탭 열기", "📐 Edit HX Spec"))
                            .clicked()
                        {
                            state.tab = WorkspaceTab::PropsAndHx;
                        }
                        if ui
                            .button(lang.pick("🚀 Kreate에 생성", "🚀 Push to Kreate"))
                            .clicked()
                        {
                            if let Some(ep) = discover_kreate() {
                                state.kreate_endpoint = Some(ep.clone());
                                match push_heat_exchanger_to_kreate(
                                    &ep,
                                    &state.hx_spec,
                                    &state.hx_result,
                                ) {
                                    Ok(_) => {
                                        state.status_toast = format!(
                                            "Kreate에 {:.1} kW 다관식 열교환기(쉘+7튜브+4노즐)를 생성했습니다!",
                                            state.hx_result.q_dot_w * 1e-3
                                        );
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    "실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.".into();
                            }
                        }
                    });
                });
            });
        });

        ui.add_space(8.0);

        // Card 3: 1-Click AI Assistant MCP Registration
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.subheading_or_strong(lang.pick(
                "3. AI 코딩·설계 어시스턴트 MCP 서버 원클릭 등록 (kreate-mcp와 동시 사용 가능)",
                "3. 1-Click MCP Server Registration (Works side-by-side with kreate-mcp)",
            ));
            let mcp_path = locate_sibling_mcp_binary()
                .unwrap_or_else(|| PathBuf::from("kthermo-mcp"));
            ui.monospace(format!("MCP Binary: {}", mcp_path.display()));

            egui::Grid::new("mcp_apps_grid").striped(true).show(ui, |ui| {
                for app in AiClientApp::ALL {
                    ui.strong(app.name());
                    let st = app.status(&mcp_path);
                    let badge = match st {
                        ConnectStatus::Connected => RichText::new(lang.pick("연결됨", "Connected"))
                            .color(theme::SUCCESS),
                        ConnectStatus::Ready => RichText::new(lang.pick("설치 감지됨", "Installed"))
                            .color(Color32::from_rgb(250, 204, 21)),
                        ConnectStatus::Absent => RichText::new(lang.pick("미설치/수동", "Not Found"))
                            .color(Color32::GRAY),
                    };
                    ui.label(badge);
                    if ui
                        .button(lang.pick("kthermo-mcp 등록", "Register MCP"))
                        .clicked()
                    {
                        match app.register(&mcp_path) {
                            Ok(msg) => state.status_toast = msg,
                            Err(e) => state.status_toast = e,
                        }
                    }
                    ui.end_row();
                }
            });

            ui.add_space(6.0);
            ui.label(lang.pick(
                "제공되는 29개 MCP 도구: fluid_state, estimate_convection, solve_cycle (9종), parametric_cycle_sweep, psychrometric_state, design_heat_exchanger, optimize_heatsink, optimize_3d_heatsink_loop, solve_3d_thermal, mesh_convergence_study, sample_thermal_probes, audit_thermal_design, import_cad_inspect (STEP/IGES/STL/OBJ), run_doe_matrix, jedec_thermal_report (JESD51), extract_rc_thermal_network (SPICE), calibrate_thermal_model, solve_fan_and_flow_network, run_vv_benchmarks (NAFEMS), pull_kreate_and_solve, detect_kreate_thermal_contacts, push_heatsink_to_kreate, push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate, push_thermal_overlay_to_kreate, capture_kreate_viewport, export_thermal_mesh, export_thermal_report, capture_thermal_viewport",
                "29 MCP Tools: fluid_state, estimate_convection, solve_cycle (9 cycles), parametric_cycle_sweep, psychrometric_state, design_heat_exchanger, optimize_heatsink, optimize_3d_heatsink_loop, solve_3d_thermal, mesh_convergence_study, sample_thermal_probes, audit_thermal_design, import_cad_inspect (STEP/IGES/STL/OBJ), run_doe_matrix, jedec_thermal_report (JESD51), extract_rc_thermal_network (SPICE), calibrate_thermal_model, solve_fan_and_flow_network, run_vv_benchmarks (NAFEMS), pull_kreate_and_solve, detect_kreate_thermal_contacts, push_heatsink_to_kreate, push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate, push_thermal_overlay_to_kreate, capture_kreate_viewport, export_thermal_mesh, export_thermal_report, capture_thermal_viewport",
            ));
        });
    });
}

trait UiExt {
    fn subheading_or_strong(&mut self, text: &str);
}

impl UiExt for Ui {
    fn subheading_or_strong(&mut self, text: &str) {
        self.label(RichText::new(text).size(14.5).strong());
    }
}

fn metric_box(ui: &mut Ui, title: &str, value: &str, accent: Color32) {
    egui::Frame::NONE
        .fill(Color32::from_rgb(24, 30, 44))
        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 56, 78)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.label(
                RichText::new(title)
                    .size(11.0)
                    .color(Color32::from_rgb(165, 178, 200)),
            );
            ui.label(RichText::new(value).size(15.0).strong().color(accent));
        });
}

#[cfg(test)]
mod playback_tests {
    use super::*;

    #[test]
    fn transient_playback_interpolates_between_frames_and_loops() {
        let mut st = AppState::default();
        st.scene_3d.grid_resolution = 14;
        st.scene_3d.transient_duration_s = 30.0;
        st.scene_3d.transient_dt_s = 3.0;
        st.run_3d_solver();
        let (t0, t1) = st.transient_span().expect("transient frames");
        assert!(t1 > t0);
        // Mid-way between two solver frames -> fractional blend, frame index before it
        let frames: Vec<f64> = st
            .solution_3d
            .as_ref()
            .unwrap()
            .transient_frames
            .iter()
            .map(|f| f.time_s)
            .collect();
        let mid = 0.5 * (frames[1] + frames[2]);
        st.set_transient_time(mid);
        assert_eq!(st.transient_frame_idx, Some(1));
        assert!((st.transient_alpha - 0.5).abs() < 1e-3);
        // Stepping snaps to solver frames
        st.step_playback(1);
        assert_eq!(st.transient_frame_idx, Some(2));
        assert_eq!(st.transient_alpha, 0.0);
        st.step_playback(-1);
        assert_eq!(st.transient_frame_idx, Some(1));
        // End of timeline = last frame, no blend; out-of-range is clamped
        st.set_transient_time(t1 + 100.0);
        assert_eq!(st.transient_frame_idx, Some(frames.len() - 1));
        assert_eq!(st.transient_alpha, 0.0);
        // Speed presets cycle and clamp at both ends
        st.playback_speed = 0.5;
        st.cycle_playback_speed(1);
        assert_eq!(st.playback_speed, 1.0);
        for _ in 0..10 {
            st.cycle_playback_speed(-1);
        }
        assert_eq!(st.playback_speed, PLAYBACK_PRESETS[0]);
        // Play from the end restarts at the beginning
        st.toggle_transient_play();
        assert!(st.transient_playing);
        assert!((st.transient_time_s - t0).abs() < 1e-9);
    }
}
